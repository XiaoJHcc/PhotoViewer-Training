"""提取保持原生宽高比的 DINOv3-L/16 分块特征与 CLS，供 300M 骨干单变量升级检验消费。

在 `native-foundation-v1-train-20261125` 已完成的 DINOv3-S 底座之上，仅替换骨干：
1. 逐张校验 preview1024 缓存哈希，并强校验 12894 张指纹顺序与参考底座逐元素 100% 一致；
2. 按长边 576（16 整数倍、不压方）的原生网格 fp32 前向，只取最后 1024 维 patch 与 CLS；
3. patch 先在 fp32 上逐 token L2 单位化再转 fp16 落盘：ViT-L 大模长 token 直接压 fp16 会溢出
   `65504` 上限，先单位化既根除溢出，又让逐 token 余弦保真度稳定在 `1e-7` 量级；
4. 水平翻转像素只提 CLS，与正视图 CLS 各自单位化后取均值再单位化，得镜像对称 CLS；
5. 分块以标准 `.npy` v2 头部 + 普通二进制顺序写入：先写头部并 `truncate` 到目标大小，再以
   `r+b` 句柄按图定位写入；落盘后用 `NpyRowReader` 抽检首尾照片逐元素核验；
6. 首批次在纯 fp32（关闭 TF32）下完成 fp16 量化余弦闸，通过后才开启 TF32 加速剩余批次。

资源纪律：默认 `--workers 0` 单进程、`pin_memory=False`，内存占用只随 batch 波动。
高分辨率直线几何与传感器姿态不重跑（OpenCV LSD 与 ViT-S 底座完全相同），直接复用参考底座的
`geom_attitude.f32.npy`；本脚本启动时校验网格形状与偏移逐元素一致，保证分块行索引与参考底座同构。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "audit"))
sys.path.insert(0, str(ROOT))
from photodb_paths import AUDIT_PIPELINE_ROOT, CACHE_ROOT, TEMP_ROOT  # noqa: E402
from evaluation_protocol import digest, write_json
from extract_native_foundation import MEAN, STD, sha256_bytes, target_dino_size

DEFAULT_MODEL_DIR = Path.home() / ".cache/modelscope/hub/models/facebook/dinov3-vitl16-pretrain-lvd1689m"
DEFAULT_OUT = TEMP_ROOT / "native-vitl16-v1-train"
HIDDEN_SIZE = 1024
PATCH_SIZE = 16
NUM_REGISTER_TOKENS = 4
MIN_F16_COS = 0.9998
WRITE_CHUNK_ROWS = 64


class NpyRowReader:
    """普通文件句柄 + 头部偏移的按行读取器：只落地当前读取的小块，不映射整个数组。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._handle = open(self.path, "rb")
        version = np.lib.format.read_magic(self._handle)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(self._handle)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(self._handle)
        else:
            raise ValueError(f"{self.path.name} 的 npy 头部版本 {version} 不受支持")
        if fortran:
            raise ValueError(f"{self.path.name} 为 Fortran 顺序，无法按行直读")
        self.data_offset = self._handle.tell()
        self.shape = tuple(int(size) for size in shape)
        self.dtype = np.dtype(dtype)
        if len(self.shape) != 2:
            raise ValueError(f"{self.path.name} 不是二维数组: {self.shape}")
        self.row_shape = self.shape[1:]
        self.row_bytes = int(np.prod(self.row_shape)) * self.dtype.itemsize
        if self.row_bytes <= 0:
            raise ValueError(f"{self.path.name} 行字节数为零")

    def __len__(self) -> int:
        return self.shape[0]

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __getitem__(self, key) -> np.ndarray:
        if isinstance(key, slice):
            start, stop, step = key.indices(self.shape[0])
            if step != 1:
                raise ValueError("仅支持步长为 1 的行切片")
            return self._read_range(start, max(start, stop))
        if isinstance(key, (int, np.integer)):
            return self._read_range(int(key), int(key) + 1)[0]
        raise TypeError(f"不支持的行索引类型: {type(key)}")

    def _read_range(self, start: int, stop: int) -> np.ndarray:
        count = stop - start
        out = np.empty((count,) + self.row_shape, dtype=self.dtype)
        if count <= 0:
            return out
        self._handle.seek(self.data_offset + start * self.row_bytes)
        read = self._handle.readinto(memoryview(out).cast("B"))
        if read != count * self.row_bytes:
            raise IOError(f"{self.path.name} 行 {start}..{stop - 1} 读取不完整: {read}")
        return out


class PreviewUnitTokenDataset(Dataset):
    """核验预览 PNG 哈希并缩放为固定原生网格像素，供 DINOv3-L 批推理。"""

    def __init__(self, entries: list[tuple[int, str, dict]], previews: Path, long_edge: int):
        self.entries = entries
        self.previews = previews
        self.long_edge = long_edge

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, slot: int):
        row_idx, fp, record, grid = self.entries[slot]
        png_path = self.previews / f"{fp}.preview.png"
        png_bytes = png_path.read_bytes()
        if sha256_bytes(png_bytes) != record["preview_sha256"]:
            raise ValueError(f"预览 PNG 哈希不匹配: {fp}")
        arr = np.frombuffer(png_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"预览 PNG 解码失败: {fp}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        tw, th = target_dino_size(rgb.shape[1], rgb.shape[0], self.long_edge)
        if (th // PATCH_SIZE, tw // PATCH_SIZE) != grid:
            raise ValueError(f"预览宽高比与源尺寸分桶不一致: {fp}")
        with Image.fromarray(rgb) as pil_img:
            resized = np.asarray(pil_img.resize((tw, th), Image.BICUBIC), dtype=np.uint8)
        return row_idx, torch.from_numpy(resized.copy())


def unit_rows(values: torch.Tensor) -> torch.Tensor:
    """按最后一维做 L2 单位化，零向量以极小范数兜底避免除零。"""
    return F.normalize(values, dim=-1)


def main() -> int:
    """按原生网格桶批量前向 DINOv3-L/16，落盘单位化 patch 与正/镜像 CLS。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=AUDIT_PIPELINE_ROOT / "zero_shot_20261111/train_sources.json")
    parser.add_argument("--previews", type=Path, default=CACHE_ROOT / "preview1024-display-plane-v3-train-20261111")
    parser.add_argument("--ref-vits", type=Path, default=CACHE_ROOT / "native-foundation-v1-train-20261125")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--long-edge", type=int, default=576)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--workers", type=int, default=0, help="必须为 0：单进程顺序读取，避免多进程复制特征")
    parser.add_argument("--limit", type=int, default=0, help="仅用于小样本冒烟核验；0 表示全量")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if args.long_edge % PATCH_SIZE != 0 or args.long_edge < 256:
        raise ValueError("--long-edge 必须为不小于 256 的 16 整数倍")
    if args.workers != 0:
        raise ValueError("--workers 必须为 0：本提取固定单进程、pin_memory=False")

    prev_identity = json.loads((args.previews / "identity.json").read_text(encoding="utf-8"))
    prev_complete = json.loads((args.previews / "complete.json").read_text(encoding="utf-8"))
    if prev_identity["decode_version"] != "display-plane-v3" or prev_complete["completed"] != prev_complete["requested"]:
        raise ValueError("preview1024 缓存版本或完成闸不合法")

    ref_fingerprints = json.loads((args.ref_vits / "fingerprints.json").read_text(encoding="utf-8"))
    ref_shapes = np.load(args.ref_vits / "grid_shapes.i16.npy")
    ref_offsets = np.load(args.ref_vits / "grid_offsets.i64.npy")
    ref_identity = json.loads((args.ref_vits / "identity.json").read_text(encoding="utf-8"))
    if ref_identity["long_edge"] != args.long_edge or ref_identity["patch_size"] != PATCH_SIZE:
        raise ValueError("参考底座的长边或分块尺寸与本次不一致")
    if not (args.ref_vits / "geom_attitude.f32.npy").exists():
        raise FileNotFoundError("参考底座缺少 geom_attitude.f32.npy，无法复用几何姿态")

    sources = json.loads(args.sources.read_text(encoding="utf-8"))
    if args.limit > 0:
        sources = sources[: args.limit]
    total = len(sources)

    print(f"Scanning {total} preview records & grouping by native aspect grid...", flush=True)
    buckets: dict[tuple[int, int], list[tuple[int, str, dict, tuple[int, int]]]] = defaultdict(list)
    fingerprints: list[str] = []
    grid_shapes = np.zeros((total, 2), dtype=np.int16)

    for idx, item in enumerate(sources):
        fp = item["Fingerprint"]
        fingerprints.append(fp)
        rec = json.loads((args.previews / f"{fp}.json").read_text(encoding="utf-8"))
        orig_w, orig_h = int(rec["width"]), int(rec["height"])
        tw, th = target_dino_size(orig_w, orig_h, args.long_edge)
        grid = (th // PATCH_SIZE, tw // PATCH_SIZE)
        grid_shapes[idx] = grid
        buckets[grid].append((idx, fp, rec, grid))

    if args.limit > 0:
        if len(fingerprints) != len(set(fingerprints)):
            raise ValueError("指纹重复")
    else:
        if fingerprints != ref_fingerprints:
            raise ValueError("指纹顺序与参考底座不一致")
        if not np.array_equal(grid_shapes, ref_shapes):
            raise ValueError("原生网格形状与参考底座不一致")

    offsets = np.zeros(total + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(grid_shapes[:, 0].astype(np.int64) * grid_shapes[:, 1].astype(np.int64))
    total_tokens = int(offsets[-1])
    if args.limit == 0:
        if not np.array_equal(offsets, ref_offsets):
            raise ValueError("分块行偏移与参考底座不一致")
        if total_tokens != int(ref_identity["total_tokens"]):
            raise ValueError("分块总数与参考底座不一致")
    print(
        f"Grouped into {len(buckets)} native grid shapes; total photos={total}, total tokens={total_tokens} "
        f"(~{total_tokens * HIDDEN_SIZE * 2 / 1e9:.2f} GB fp16)",
        flush=True,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    patches_path = args.out / "patches_unit.f16.npy"
    # 标准 .npy v2 头部 + 预分配文件长度；随后用普通 r+b 句柄按图定位写，不做任何整表映射。
    with open(patches_path, "wb") as f_init:
        np.lib.format.write_array_header_2_0(
            f_init,
            {
                "descr": np.lib.format.dtype_to_descr(np.dtype(np.float16)),
                "fortran_order": False,
                "shape": (total_tokens, HIDDEN_SIZE),
            },
        )
        data_offset = f_init.tell()
        f_init.truncate(data_offset + total_tokens * HIDDEN_SIZE * 2)
    expected_bytes = data_offset + total_tokens * HIDDEN_SIZE * 2
    if patches_path.stat().st_size != expected_bytes:
        raise IOError(f"分块文件长度异常: {patches_path.stat().st_size} != {expected_bytes}")

    native_cls = np.full((total, HIDDEN_SIZE), np.nan, dtype=np.float32)
    native_cls_sym = np.full((total, HIDDEN_SIZE), np.nan, dtype=np.float32)
    probe_set = {row for row in (0, 1, total - 2, total - 1) if 0 <= row < total}
    probe_expected: dict[int, np.ndarray] = {}

    from transformers import AutoModel

    model = AutoModel.from_pretrained(args.model_dir, local_files_only=True).cuda().eval()
    if int(model.config.hidden_size) != HIDDEN_SIZE:
        raise ValueError(f"骨干 hidden_size={model.config.hidden_size}，期望 {HIDDEN_SIZE}")
    if int(getattr(model.config, "num_register_tokens", 0)) != NUM_REGISTER_TOKENS:
        raise ValueError("骨干 register token 数不为 4")
    if int(model.config.patch_size) != PATCH_SIZE:
        raise ValueError("骨干分块尺寸不为 16")
    mean = torch.tensor(MEAN, device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(STD, device="cuda", dtype=torch.float32).view(1, 3, 1, 1)

    # 首批次纯 fp32 完成量化余弦闸，通过后再开 TF32 提速。
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    started = time.monotonic()
    processed = 0
    max_f16_cos_drop = 0.0
    checked_f16 = False

    f_out = open(patches_path, "r+b", buffering=0)
    try:
        with torch.no_grad():
            for (hp, wp), group_entries in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
                ntok = hp * wp
                loader = DataLoader(
                    PreviewUnitTokenDataset(group_entries, args.previews, args.long_edge),
                    batch_size=args.batch,
                    num_workers=0,
                    pin_memory=False,
                )
                for row_indices, pixels_u8 in loader:
                    x = (pixels_u8.cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
                    hidden = model(pixel_values=x).last_hidden_state.float()
                    if hidden.shape[1] != ntok + 1 + NUM_REGISTER_TOKENS:
                        raise ValueError(f"前向 token 数异常: {tuple(hidden.shape)}，期望 patch={ntok}")
                    cls_batch = unit_rows(hidden[:, 0, :])
                    patch_batch = unit_rows(hidden[:, -ntok:, :])
                    patch_f16 = patch_batch.half()

                    cls_mir = unit_rows(model(pixel_values=torch.flip(x, dims=[3])).last_hidden_state.float()[:, 0, :])
                    cls_sym_batch = unit_rows(0.5 * (cls_batch + cls_mir))

                    # 首批次抽检：fp32 单位化向量与 fp16 落盘向量的逐 token 余弦保真度
                    if not checked_f16:
                        back = patch_f16[0].float()
                        min_cos = float((patch_batch[0] * back).sum(dim=-1).min().item())
                        max_f16_cos_drop = 1.0 - min_cos
                        if min_cos < MIN_F16_COS:
                            raise ValueError(f"fp16 量化余弦损失过大: min_cos={min_cos}")
                        if not torch.isfinite(patch_f16).all() or float(patch_f16.abs().max().item()) > 1.0:
                            raise ValueError("fp16 单位分块出现非有限值或超单位范数")
                        checked_f16 = True
                        torch.backends.cuda.matmul.allow_tf32 = True
                        torch.backends.cudnn.allow_tf32 = True
                        print(
                            f"  fp32 quant gate passed: min_cos={min_cos:.9f}; TF32 enabled for remaining batches",
                            flush=True,
                        )

                    cls_np = cls_batch.cpu().numpy()
                    sym_np = cls_sym_batch.cpu().numpy()
                    patch_np = patch_f16.cpu().numpy()

                    for b_slot, r_idx in enumerate(row_indices.tolist()):
                        s, e = int(offsets[r_idx]), int(offsets[r_idx + 1])
                        if e - s != ntok:
                            raise ValueError(f"行 {r_idx} 分块数 {e - s} 与网格 {ntok} 不一致")
                        block = np.ascontiguousarray(patch_np[b_slot])
                        f_out.seek(data_offset + s * HIDDEN_SIZE * 2)
                        f_out.write(block.tobytes())
                        if r_idx in probe_set:
                            probe_expected[r_idx] = block.copy()
                        native_cls[r_idx] = cls_np[b_slot]
                        native_cls_sym[r_idx] = sym_np[b_slot]

                    processed += len(row_indices)
                    if processed % 1000 < len(row_indices) or processed == total:
                        print(
                            f"  [{processed}/{total}] grid=({hp}x{wp}) elapsed={time.monotonic() - started:.1f}s",
                            flush=True,
                        )
    finally:
        f_out.close()

    if len(probe_expected) != len(probe_set):
        raise ValueError(f"抽检行未全部捕获: {sorted(probe_expected)} vs {sorted(probe_set)}")
    reader = NpyRowReader(patches_path)
    try:
        for r_idx in sorted(probe_set):
            s, e = int(offsets[r_idx]), int(offsets[r_idx + 1])
            got = reader[s:e]
            if got.dtype != np.dtype(np.float16) or got.shape != (e - s, HIDDEN_SIZE):
                raise ValueError(f"抽检行 {r_idx} 读回形状/类型异常: {got.shape} {got.dtype}")
            if not np.array_equal(got, probe_expected[r_idx]):
                raise ValueError(f"抽检行 {r_idx} 读回数值与内存不一致")
    finally:
        reader.close()

    if not np.isfinite(native_cls).all() or not np.isfinite(native_cls_sym).all():
        raise ValueError("输出 CLS 包含非有限值")

    np.save(args.out / "native_cls.f32.npy", native_cls)
    np.save(args.out / "native_cls_sym.f32.npy", native_cls_sym)
    np.save(args.out / "grid_shapes.i16.npy", grid_shapes)
    np.save(args.out / "grid_offsets.i64.npy", offsets)
    (args.out / "fingerprints.json").write_text(json.dumps(fingerprints, indent=2) + "\n", encoding="utf-8", newline="\n")

    identity = {
        "format": "native-vitl16-foundation-v1",
        "backbone": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "hidden_size": HIDDEN_SIZE,
        "patch_size": PATCH_SIZE,
        "num_register_tokens": NUM_REGISTER_TOKENS,
        "decode_version": "display-plane-v3",
        "long_edge": args.long_edge,
        "photos": total,
        "total_tokens": total_tokens,
        "unique_grid_shapes": {f"{hp}x{wp}": len(items) for (hp, wp), items in sorted(buckets.items())},
        "patch_storage": "unit_l2_fp16",
        "patch_write": "plain_npy_v2_stream_rw",
        "native_cls_storage": "raw_fp32",
        "native_cls_sym_storage": "unit_l2_fp32",
        "max_f16_cos_drop_sample": max_f16_cos_drop,
        "tf32_after_quant_gate": True,
        "ref_foundation": str(args.ref_vits),
        "ref_fingerprints_sha256": digest(args.ref_vits / "fingerprints.json"),
        "ref_identity_sha256": digest(args.ref_vits / "identity.json"),
        "sources_sha256": digest(args.sources),
        "previews_identity_sha256": digest(args.previews / "identity.json"),
        "model_config_sha256": digest(args.model_dir / "config.json"),
        "script_sha256": digest(Path(__file__)),
        "torch_version": torch.__version__,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    write_json(args.out / "identity.json", identity)
    complete = {
        "requested": total,
        "completed": total,
        "identity_sha256": digest(args.out / "identity.json"),
        "patches_dtype": "float16",
        "patches_shape": [total_tokens, HIDDEN_SIZE],
        "patches_bytes": int(patches_path.stat().st_size),
        "geom_attitude_reused_from": str(args.ref_vits / "geom_attitude.f32.npy"),
        "elapsed_seconds": identity["elapsed_seconds"],
    }
    write_json(args.out / "complete.json", complete)
    print(
        f"NATIVE VITL FOUNDATION DONE: {total} photos, {total_tokens} tokens in {identity['elapsed_seconds']}s "
        f"(max f16 cos drop={max_f16_cos_drop:.3e})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
