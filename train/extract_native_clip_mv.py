"""提取保画幅全覆盖镜像对称 OpenAI CLIP-L/14 多视野缓存（仅 v2 train 12894 张）。

旧 `corrected_features.npz` 的 CLIP 分支来自已被压扁成 518x518 的方形渲染再缩到 224x224，且没有镜像对称提取。
本脚本以 preview1024 缓存（保持原宽高比）为输入，逐张强校验 preview_sha256，并构造 8 个无畸变 224x224 视图：

1. 短边缩放到 224 保持宽高比（3:2 -> 224x336，2:3 -> 336x224），沿长轴取 3 个覆盖 100% 画幅的窗口：
   v0 起点 0、v1 正中心、v2 终点 L-224；
2. 等比补边整图视图 v3：原图置于 max(H,W) 正方形画布正中，四周填 CLIP 均值灰 (122, 116, 104)，BICUBIC 缩到 224；
3. v0..v3 各生成水平像素翻转视图，共 8 视图，纯 fp32 前向，逐单视图先做 L2 归一化。

输出（`CACHE_ROOT/native-clip-vitl14-v1-train-20261127`）：
- `clip_center_sym.f32.npy` [N,768] 中心窗镜像均值；
- `clip_3crop_sym.f32.npy` [N,768] 三视野 0.25/0.50/0.25 镜像对称均值；
- `clip_pad_sym.f32.npy` [N,768] 等比补边整图镜像均值；
- `clip_crop_rel.f32.npy` [N,4] 中心-两侧/两侧对称/单窗镜像/中心-补边的余弦关系；
- `fingerprints.json`、`identity.json`、`complete.json`。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import clip
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "audit"))
sys.path.insert(0, str(ROOT))
from photodb_paths import AUDIT_PIPELINE_ROOT, CACHE_ROOT  # noqa: E402
from evaluation_protocol import digest, write_json

VIEW = 224
PAD_FILL = (122, 116, 104)
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def normalize_rows(values: torch.Tensor) -> torch.Tensor:
    """逐行 L2 归一化，零向量以极小范数兜底避免除零。"""
    return values / values.norm(dim=1, keepdim=True).clamp_min(1e-6)


def build_eight_views(rgb: np.ndarray) -> np.ndarray:
    """由原比例 rgb [H,W,3] 生成 3 窗 + 补边整图 + 各自水平翻转共 8 个 224 视图（uint8）。"""
    h, w = rgb.shape[:2]
    scale = VIEW / float(min(h, w))
    nw = max(VIEW, int(round(w * scale)))
    nh = max(VIEW, int(round(h * scale)))
    with Image.fromarray(rgb) as pil:
        resized = np.asarray(pil.resize((nw, nh), Image.BICUBIC), dtype=np.uint8)

    if nw >= nh:
        long_edge = nw
        starts = (0, (long_edge - VIEW) // 2, long_edge - VIEW)
        crops = [resized[:, start : start + VIEW] for start in starts]
    else:
        long_edge = nh
        starts = (0, (long_edge - VIEW) // 2, long_edge - VIEW)
        crops = [resized[start : start + VIEW, :] for start in starts]

    side = max(h, w)
    canvas = np.full((side, side, 3), PAD_FILL, dtype=np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = rgb
    with Image.fromarray(canvas) as pil:
        padded = np.asarray(pil.resize((VIEW, VIEW), Image.BICUBIC), dtype=np.uint8)

    upright = np.stack([*crops, padded], axis=0)
    mirrored = upright[:, :, ::-1, :]
    return np.concatenate([upright, mirrored], axis=0)


class NativeClipDataset(Dataset):
    """强校验预览 PNG 哈希后生成每图 8 个无畸变 224 视图。"""

    def __init__(self, entries: list[tuple[int, str, dict]], previews: Path):
        self.entries = entries
        self.previews = previews

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, slot: int):
        row_idx, fingerprint, record = self.entries[slot]
        png_bytes = (self.previews / f"{fingerprint}.preview.png").read_bytes()
        if hashlib.sha256(png_bytes).hexdigest() != record["preview_sha256"]:
            raise ValueError(f"预览 PNG 哈希不匹配: {fingerprint}")
        bgr = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"预览 PNG 解码失败: {fingerprint}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        views = build_eight_views(rgb)
        return row_idx, torch.from_numpy(views)


def encode_normalized(model, pixels_u8: torch.Tensor, chunk: int) -> torch.Tensor:
    """把 [K,3,224,224] uint8 分批做 CLIP 标准归一化 + fp32 前向 + 单视图 L2 归一化。"""
    mean = torch.tensor(MEAN, device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(STD, device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    if chunk < 1:
        raise ValueError("视图分块大小必须为正")
    outputs = []
    start = 0
    while start < len(pixels_u8):
        stop = min(len(pixels_u8), start + chunk)
        x = pixels_u8[start:stop].cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        x = (x - mean) / std
        try:
            with torch.no_grad():
                outputs.append(normalize_rows(model.encode_image(x).float()))
        except torch.cuda.OutOfMemoryError:
            # 显存不足时按半缩减分块重试（不改变任何数值口径）
            torch.cuda.empty_cache()
            if chunk <= 16:
                raise
            print(f"  CUDA OOM at {chunk} views; retrying with {chunk // 2}", flush=True)
            return torch.cat(
                [
                    encode_normalized(model, pixels_u8[: chunk // 2], chunk // 2),
                    encode_normalized(model, pixels_u8[chunk // 2 :], chunk // 2),
                ],
                dim=0,
            )
        start = stop
    return torch.cat(outputs, dim=0)


def aggregate_views(views: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """由 [B,8,768] 单视图单位向量算三路镜像对称特征与 4 维视图关系量。"""
    e0, e1, e2, e3, e0m, e1m, e2m, e3m = (views[:, index] for index in range(8))
    sym0 = normalize_rows(0.5 * (e0 + e0m))
    sym1 = normalize_rows(0.5 * (e1 + e1m))
    sym2 = normalize_rows(0.5 * (e2 + e2m))
    sym3 = normalize_rows(0.5 * (e3 + e3m))
    center_sym = sym1
    crop3_sym = normalize_rows(0.25 * sym0 + 0.50 * sym1 + 0.25 * sym2)
    pad_sym = sym3

    inner01 = normalize_rows(0.5 * (e0 + e2))
    inner01m = normalize_rows(0.5 * (e0m + e2m))
    rel = torch.stack(
        [
            0.5 * ((e1 * inner01).sum(dim=1) + (e1m * inner01m).sum(dim=1)),
            0.5 * ((e0 * e2m).sum(dim=1) + (e0m * e2).sum(dim=1)),
            (e1 * e1m).sum(dim=1),
            0.5 * ((e1 * e3).sum(dim=1) + (e1m * e3m).sum(dim=1)),
        ],
        dim=1,
    )
    return center_sym, crop3_sym, pad_sym, rel


def main() -> int:
    """按 8 视图批推理提取镜像对称 CLIP 特征并落盘。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=AUDIT_PIPELINE_ROOT / "zero_shot_20261111/train_sources.json")
    parser.add_argument(
        "--previews", type=Path, default=CACHE_ROOT / "preview1024-display-plane-v3-train-20261111"
    )
    parser.add_argument(
        "--ref-foundation",
        type=Path,
        default=CACHE_ROOT / "native-foundation-v1-train-20261125",
        help="用于逐元素核验指纹顺序的既有原生底座缓存",
    )
    parser.add_argument("--model-file", type=Path, default=Path.home() / ".cache/clip/ViT-L-14.pt")
    parser.add_argument("--batch", type=int, default=32, help="每批图片数（每图 8 视图）")
    parser.add_argument("--views-chunk", type=int, default=64, help="单次前向的视图数（控制显存峰值）")
    parser.add_argument("--workers", type=int, default=0, help="默认 0 单进程顺序读盘，避免 Windows 多进程内存膨胀")
    parser.add_argument("--limit", type=int, default=0, help="仅用于小样本冒烟核验；0 表示全量")
    parser.add_argument(
        "--out", type=Path, default=CACHE_ROOT / "native-clip-vitl14-v1-train-20261127"
    )
    args = parser.parse_args()

    overall_started = time.monotonic()
    prev_identity = json.loads((args.previews / "identity.json").read_text(encoding="utf-8"))
    prev_complete = json.loads((args.previews / "complete.json").read_text(encoding="utf-8"))
    if prev_identity["decode_version"] != "display-plane-v3" or prev_complete["completed"] != prev_complete["requested"]:
        raise ValueError("preview1024 缓存版本或完成闸不合法")

    sources = json.loads(args.sources.read_text(encoding="utf-8"))
    ref_fps = json.loads((args.ref_foundation / "fingerprints.json").read_text(encoding="utf-8"))
    source_fps = [item["Fingerprint"] for item in sources]
    if len(source_fps) != len(ref_fps) or source_fps != ref_fps:
        raise ValueError("train_sources 指纹与 native-foundation fingerprints.json 不是逐元素一致")
    if len(set(source_fps)) != len(source_fps):
        raise ValueError("来源清单存在重复指纹")
    if args.limit > 0:
        sources = sources[: args.limit]
    total = len(sources)
    if not args.model_file.is_file():
        raise FileNotFoundError(f"CLIP-L/14 权重不存在: {args.model_file}")

    fingerprints: list[str] = []
    entries: list[tuple[int, str, dict]] = []
    for idx, item in enumerate(sources):
        fp = item["Fingerprint"]
        record = json.loads((args.previews / f"{fp}.json").read_text(encoding="utf-8"))
        if record["fingerprint"] != fp:
            raise ValueError(f"预览记录指纹不一致: {fp}")
        if int(record["width"]) <= 0 or int(record["height"]) <= 0:
            raise ValueError(f"预览记录宽高非法: {fp}")
        fingerprints.append(fp)
        entries.append((idx, fp, record))

    print(f"Loading OpenAI CLIP-L/14 from {args.model_file} ...", flush=True)
    model, _ = clip.load(str(args.model_file), device="cuda", jit=False)
    model.visual.float().eval()
    for parameter in model.visual.parameters():
        parameter.requires_grad_(False)
        if parameter.dtype != torch.float32:
            raise ValueError("CLIP visual 塔不是纯 fp32 权重")
    print(
        f"CLIP visual ready: input_resolution={model.visual.input_resolution}, "
        f"params={sum(p.numel() for p in model.visual.parameters()) / 1e6:.1f}M",
        flush=True,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    center = np.zeros((total, 768), dtype=np.float32)
    crop3 = np.zeros((total, 768), dtype=np.float32)
    padded = np.zeros((total, 768), dtype=np.float32)
    crop_rel = np.zeros((total, 4), dtype=np.float32)

    progress_path = args.out / "progress.npz"
    sources_sha = digest(args.sources)
    start_index = 0
    if args.limit == 0 and progress_path.is_file():
        with np.load(progress_path, allow_pickle=False) as arc:
            if str(arc["sources_sha256"].item()) == sources_sha and int(arc["requested"]) == total:
                start_index = int(arc["next_index"])
                if not 0 <= start_index <= total:
                    raise ValueError(f"续跑进度非法: {start_index}")
                center[:] = arc["center"]
                crop3[:] = arc["crop3"]
                padded[:] = arc["padded"]
                crop_rel[:] = arc["crop_rel"]
        if start_index:
            print(f"Resuming from completed {start_index}/{total} photos", flush=True)
    entries = entries[start_index:]

    use_workers = args.workers if len(entries) >= args.batch else 0
    loader = DataLoader(
        NativeClipDataset(entries, args.previews),
        batch_size=args.batch,
        num_workers=use_workers,
        pin_memory=bool(use_workers > 0),
    )

    started = time.monotonic()
    processed = start_index
    for row_indices, pixels in loader:
        rows = row_indices.tolist()
        views = encode_normalized(model, pixels.reshape(-1, VIEW, VIEW, 3), chunk=args.views_chunk)
        center_b, crop3_b, pad_b, rel_b = aggregate_views(views.view(len(rows), 8, 768))
        center[rows] = center_b.cpu().numpy()
        crop3[rows] = crop3_b.cpu().numpy()
        padded[rows] = pad_b.cpu().numpy()
        crop_rel[rows] = rel_b.cpu().numpy()
        processed += len(rows)
        if processed % 1000 < len(rows) or processed == total:
            print(f"  [{processed}/{total}] elapsed={time.monotonic() - started:.1f}s", flush=True)
        if args.limit == 0 and processed % 4000 < len(rows):
            np.savez(
                progress_path,
                next_index=np.int64(processed),
                requested=np.int64(total),
                sources_sha256=np.array(sources_sha),
                center=center,
                crop3=crop3,
                padded=padded,
                crop_rel=crop_rel,
            )

    if processed != total:
        raise ValueError(f"处理张数 {processed} 与请求 {total} 不一致")
    for name, array in (("center_sym", center), ("3crop_sym", crop3), ("pad_sym", padded)):
        if not np.isfinite(array).all():
            raise ValueError(f"{name} 含非有限值")
        norms = np.linalg.norm(array, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-4):
            raise ValueError(f"{name} 不是逐张 L2 归一化: min={norms.min():.6f} max={norms.max():.6f}")
    if not np.isfinite(crop_rel).all() or np.abs(crop_rel).max() > 1.0001:
        raise ValueError("clip_crop_rel 非有限或超出余弦值域")

    np.save(args.out / "clip_center_sym.f32.npy", center)
    np.save(args.out / "clip_3crop_sym.f32.npy", crop3)
    np.save(args.out / "clip_pad_sym.f32.npy", padded)
    np.save(args.out / "clip_crop_rel.f32.npy", crop_rel)
    (args.out / "fingerprints.json").write_text(
        json.dumps(fingerprints, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    identity = {
        "format": "native-clip-vitl14-mv-v1",
        "decode_version": "display-plane-v3",
        "photos": total,
        "views_per_photo": 8,
        "view_spec": {
            "crops": "short edge -> 224 keeping aspect, 3 x 224 windows along long axis at 0/center/end",
            "pad": "centered on max(H,W) square canvas, fill RGB (122,116,104), BICUBIC -> 224",
            "mirror": "horizontal flip of each of the four upright views",
        },
        "model": "OpenAI CLIP ViT-L/14",
        "embedding_dim": 768,
        "inference_dtype": "float32",
        "normalization": {"mean": list(MEAN), "std": list(STD), "per_view_l2": True},
        "aggregation": {
            "clip_center_sym": "normalize(0.5*(v1 + v1_mirror))",
            "clip_3crop_sym": "normalize(0.25*sym(v0) + 0.50*sym(v1) + 0.25*sym(v2))",
            "clip_pad_sym": "normalize(0.5*(v3 + v3_mirror))",
            "clip_crop_rel": [
                "cos(v1, 0.5*(v0+v2)) mirrored average",
                "cos(v0, v2_mirror) mirrored average",
                "cos(v1, v1_mirror)",
                "cos(v1, v3) mirrored average",
            ],
        },
        "sources_sha256": digest(args.sources),
        "previews_identity_sha256": digest(args.previews / "identity.json"),
        "ref_foundation_fingerprints_sha256": digest(args.ref_foundation / "fingerprints.json"),
        "clip_model_sha256": digest(args.model_file),
        "script_sha256": digest(Path(__file__)),
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    write_json(args.out / "identity.json", identity)
    write_json(args.out / "complete.json", {"requested": total, "completed": processed})
    progress_path.unlink(missing_ok=True)
    print(
        f"NATIVE CLIP MV DONE: {total} photos x 8 views in {identity['elapsed_seconds']}s; "
        f"total elapsed {time.monotonic() - overall_started:.1f}s -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
