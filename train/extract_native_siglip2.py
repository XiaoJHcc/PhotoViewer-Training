"""提取 SigLIP 2 So400M NaFlex 原生保画幅双分辨率镜像对称特征（仅 v2 train 12894 张）。

输入为 `preview1024-display-plane-v3` 保宽高比预览缓存，逐张强校验 PNG 哈希与来源指纹顺序。
每张原比例 RGB 预览构造正视图与水平像素翻转视图，分别在两档 `max_num_patches` 下做整图单次全局
自注意力前向，取 `pooler_output`（1152 维）：

- 档位 A（`max_num_patches=256`）：与 224x224 CLIP 同等 token 预算的原生宽高比前向；
- 档位 B（`max_num_patches=864`）：3:2/2:3 原图精确对应 24x36/36x24 网格（384x576/576x384），
  无裁切、无缩放畸变的整图前向。

每个视图先做 L2 单位化，再取 `normalize(0.5 * (e_orig + e_mirror))` 消除左右手性；同时保存两档
正反视图自余弦。全程单进程、`workers=0`、`pin_memory=False`，不映射大体量特征文件。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, Siglip2VisionModel
from transformers.utils import logging as transformers_logging

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "audit"))
sys.path.insert(0, str(ROOT))
from photodb_paths import AUDIT_PIPELINE_ROOT, CACHE_ROOT, MODEL_ROOT  # noqa: E402
from evaluation_protocol import digest, write_json

TIERS = (256, 864)
EMBED_DIM = 1152
MAX_RSS_GB = 4.5
PROGRESS_EVERY = 3000


class RssMonitor:
    """后台采样进程工作集峰值（仅监控线程，不参与计算、不 fork 进程）。"""

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.peak = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        try:
            import psutil
        except Exception:
            return
        proc = psutil.Process()
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, float(proc.memory_info().rss))
            except Exception:
                return
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> float:
        self._stop.set()
        self._thread.join(timeout=2.0)
        return self.peak / 1e9


def normalize_rows(values: torch.Tensor) -> torch.Tensor:
    """逐行 L2 归一化，零向量以极小范数兜底避免除零。"""
    return values / values.norm(dim=1, keepdim=True).clamp_min(1e-6)


def resolve_model_dir(root: Path) -> Path:
    """解析本地模型目录，兼容直接落盘目录与 HuggingFace cache 快照布局。"""
    if (root / "config.json").is_file() and (root / "model.safetensors").is_file():
        return root
    for config in sorted(root.glob("models--*/*/snapshots/*/config.json")):
        candidate = config.parent
        if (candidate / "model.safetensors").is_file():
            return candidate
    for config in sorted(root.glob("**/config.json")):
        candidate = config.parent
        if (candidate / "model.safetensors").is_file():
            return candidate
    raise FileNotFoundError(f"模型目录缺少 config.json/model.safetensors: {root}")


def load_image_rgb(previews: Path, fingerprint: str, record: dict) -> np.ndarray:
    """读取预览 PNG、核验 SHA256 并解码为原比例 RGB uint8。"""
    png_bytes = (previews / f"{fingerprint}.preview.png").read_bytes()
    if hashlib.sha256(png_bytes).hexdigest() != record["preview_sha256"]:
        raise ValueError(f"预览 PNG 哈希不匹配: {fingerprint}")
    bgr = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"预览 PNG 解码失败: {fingerprint}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class NativeSiglip2Dataset(Dataset):
    """强校验预览 PNG 哈希后把原比例 RGB 张量交给单进程批循环。"""

    def __init__(self, entries: list[tuple[int, str, dict]], previews: Path):
        self.entries = entries
        self.previews = previews

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, slot: int):
        row_idx, fingerprint, record = self.entries[slot]
        return row_idx, load_image_rgb(self.previews, fingerprint, record)


def collate_items(items):
    """保持每张图原始尺寸的轻量 collate，避免对变长 RGB 做默认堆叠。"""
    return items


def forward_views(
    model,
    processor,
    images: list[Image.Image],
    max_num_patches: int,
    view_chunk: int,
) -> torch.Tensor:
    """按视图分块做 fp32 前向，显存不足时折半分块重试（不改变任何数值口径）。"""
    if view_chunk < 1:
        raise ValueError("视图分块大小必须为正")
    outputs: list[torch.Tensor] = []
    start = 0
    while start < len(images):
        stop = min(len(images), start + view_chunk)
        batch = processor(images=images[start:stop], max_num_patches=max_num_patches, return_tensors="pt")
        device_batch = {name: value.cuda(non_blocking=True) for name, value in batch.items()}
        try:
            with torch.no_grad():
                outputs.append(model(**device_batch).pooler_output.float())
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            count = stop - start
            if count <= 1:
                raise
            half = count // 2
            outputs.append(
                torch.cat(
                    [
                        forward_views(model, processor, images[start : start + half], max_num_patches, half),
                        forward_views(model, processor, images[start + half : stop], max_num_patches, half),
                    ],
                    dim=0,
                )
            )
        start = stop
    return torch.cat(outputs, dim=0)


def encode_batch(
    model,
    processor,
    rgbs: list[np.ndarray],
    max_num_patches: int,
    view_chunk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对一批原比例 RGB 生成正/反视图，返回对称单位特征 [B,1152] 与自余弦 [B]。"""
    upright = [Image.fromarray(rgb) for rgb in rgbs]
    mirrored = [pil.transpose(Image.FLIP_LEFT_RIGHT) for pil in upright]
    try:
        images: list[Image.Image] = []
        for index in range(len(upright)):
            images.extend((upright[index], mirrored[index]))
        pooled = forward_views(model, processor, images, max_num_patches, view_chunk)
        views = normalize_rows(pooled).view(len(upright), 2, EMBED_DIM)
        symmetric = normalize_rows(0.5 * (views[:, 0] + views[:, 1]))
        mirror_cos = (views[:, 0] * views[:, 1]).sum(dim=1)
        return symmetric, mirror_cos
    finally:
        for pil in upright:
            pil.close()
        for pil in mirrored:
            pil.close()


def verify_spatial_shapes(processor, entries: list[tuple[int, str, dict]], previews: Path) -> None:
    """在横竖 3:2 样例上核验 864 档确为 24x36/36x24 且有效掩码比例合理。"""
    landscape = None
    portrait = None
    for _, fingerprint, record in entries:
        width, height = int(record["width"]), int(record["height"])
        if width > height and landscape is None and abs(width / height - 1.5) < 0.01:
            landscape = (fingerprint, record)
        if height > width and portrait is None and abs(height / width - 1.5) < 0.01:
            portrait = (fingerprint, record)
        if landscape is not None and portrait is not None:
            break
    if landscape is None or portrait is None:
        raise ValueError("未找到横竖 3:2 样例，无法核验 864 档原生化网格")
    for tag, (fingerprint, record), expected in (
        ("landscape", landscape, (24, 36)),
        ("portrait", portrait, (36, 24)),
    ):
        rgb = load_image_rgb(previews, fingerprint, record)
        with Image.fromarray(rgb) as pil:
            mirror = pil.transpose(Image.FLIP_LEFT_RIGHT)
            batch = processor(
                images=[pil, mirror], max_num_patches=TIERS[1], return_tensors="pt"
            )
        shapes = [tuple(int(v) for v in row) for row in batch["spatial_shapes"].tolist()]
        valid = [int(v) for v in batch["pixel_attention_mask"].sum(dim=1).tolist()]
        print(
            f"  [864 grid check] {tag} fp={fingerprint[:12]} spatial_shapes={shapes} valid_patches={valid}",
            flush=True,
        )
        if shapes != [expected, expected]:
            raise ValueError(f"{tag} 样例 864 档 spatial_shapes={shapes} 与 {expected} 不符")
        if min(valid) < 0.90 * TIERS[1]:
            raise ValueError(f"{tag} 样例 864 档有效掩码比例过低: {valid}")


def tf32_gate(model, processor, rgbs: list[np.ndarray]) -> float:
    """在首 batch 的 256 档上核验 TF32 开/关 pooler_output 余弦 > 0.9999。"""
    upright = [Image.fromarray(rgb) for rgb in rgbs]
    mirrored = [pil.transpose(Image.FLIP_LEFT_RIGHT) for pil in upright]
    images: list[Image.Image] = []
    for index in range(len(upright)):
        images.extend((upright[index], mirrored[index]))
    try:
        batch = processor(images=images, max_num_patches=TIERS[0], return_tensors="pt")
        device_batch = {name: value.cuda(non_blocking=True) for name, value in batch.items()}
        outputs = {}
        for enabled in (False, True):
            torch.backends.cuda.matmul.allow_tf32 = enabled
            torch.backends.cudnn.allow_tf32 = enabled
            with torch.no_grad():
                outputs[enabled] = model(**device_batch).pooler_output.float()
        cosine = torch.nn.functional.cosine_similarity(outputs[False], outputs[True], dim=1)
        minimum = float(cosine.min())
        print(
            f"  [TF32 gate] views={len(images)} min_cos={minimum:.8f} "
            f"mean_cos={float(cosine.mean()):.8f} max_abs={float((outputs[False] - outputs[True]).abs().max()):.6f}",
            flush=True,
        )
        if not minimum > 0.9999:
            raise AssertionError(f"TF32 开关 pooler_output 余弦过低: {minimum}")
        return minimum
    finally:
        for pil in upright:
            pil.close()
        for pil in mirrored:
            pil.close()


def main() -> int:
    """按两档 NaFlex 原生分辨率提取镜像对称特征并落盘。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        type=Path,
        default=AUDIT_PIPELINE_ROOT / "zero_shot_20261111/train_sources.json",
    )
    parser.add_argument(
        "--previews",
        type=Path,
        default=CACHE_ROOT / "preview1024-display-plane-v3-train-20261111",
    )
    parser.add_argument(
        "--ref-foundation",
        type=Path,
        default=CACHE_ROOT / "native-foundation-v1-train-20261125",
        help="用于逐元素核验指纹顺序的既有原生底座缓存",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=MODEL_ROOT / "siglip2-so400m-patch16-naflex",
    )
    parser.add_argument("--batch", type=int, default=24, help="每批图片数（每图正反 2 视图）")
    parser.add_argument("--view-chunk", type=int, default=48, help="单次前向的视图数（控制显存峰值）")
    parser.add_argument("--workers", type=int, default=0, help="必须为 0：单进程顺序读盘")
    parser.add_argument("--limit", type=int, default=0, help="仅用于小样本冒烟核验；0 表示全量")
    parser.add_argument(
        "--out",
        type=Path,
        default=CACHE_ROOT / "native-siglip2-so400m-v1-train-20261128",
    )
    args = parser.parse_args()

    if args.workers != 0:
        raise ValueError("本脚本要求单进程 workers=0")
    if args.batch < 1 or args.view_chunk < 1:
        raise ValueError("批大小与视图分块必须为正")

    overall_started = time.monotonic()
    monitor = RssMonitor()
    monitor.start()

    prev_identity = json.loads((args.previews / "identity.json").read_text(encoding="utf-8"))
    prev_complete = json.loads((args.previews / "complete.json").read_text(encoding="utf-8"))
    if prev_identity["decode_version"] != "display-plane-v3":
        raise ValueError("preview1024 缓存解码版本不是 display-plane-v3")
    if int(prev_identity["requested"]) != 12894:
        raise ValueError(f"preview1024 请求张数与登记不符: {prev_identity['requested']}")
    if int(prev_complete["requested"]) != 12894 or int(prev_complete["completed"]) != 12894:
        raise ValueError("preview1024 完成闸不是 12894/12894")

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

    model_dir = resolve_model_dir(args.model_dir)
    if not (model_dir / "preprocessor_config.json").is_file():
        raise FileNotFoundError(f"模型目录缺少 preprocessor_config.json: {model_dir}")

    fingerprints: list[str] = []
    entries: list[tuple[int, str, dict]] = []
    for idx, item in enumerate(sources):
        fingerprint = item["Fingerprint"]
        record = json.loads((args.previews / f"{fingerprint}.json").read_text(encoding="utf-8"))
        if record["fingerprint"] != fingerprint:
            raise ValueError(f"预览记录指纹不一致: {fingerprint}")
        if int(record["width"]) <= 0 or int(record["height"]) <= 0:
            raise ValueError(f"预览记录宽高非法: {fingerprint}")
        fingerprints.append(fingerprint)
        entries.append((idx, fingerprint, record))

    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    print(f"Loading SigLIP2 So400M NaFlex from {model_dir} ...", flush=True)
    processor = AutoImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = Siglip2VisionModel.from_pretrained(
        str(model_dir), torch_dtype=torch.float32, device_map={"": "cuda"}, local_files_only=True
    ).eval()
    parameters = list(model.parameters())
    if any(parameter.dtype != torch.float32 for parameter in parameters):
        raise ValueError("SigLIP2 视觉塔不是纯 fp32 权重")
    if not next(model.parameters()).is_cuda:
        raise ValueError("SigLIP2 视觉塔未加载到 CUDA")
    for parameter in parameters:
        parameter.requires_grad_(False)
    print(
        f"SigLIP2 vision ready: params={sum(p.numel() for p in parameters) / 1e6:.1f}M "
        f"hidden={model.config.hidden_size} layers={model.config.num_hidden_layers} "
        f"use_head={model.use_head}",
        flush=True,
    )

    verify_spatial_shapes(processor, entries, args.previews)
    gate_batch = min(args.batch, len(entries))
    gate_rgbs = [load_image_rgb(args.previews, fp, rec) for _, fp, rec in entries[:gate_batch]]
    tf32_min_cos = tf32_gate(model, processor, gate_rgbs)
    del gate_rgbs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    args.out.mkdir(parents=True, exist_ok=True)
    sig256 = np.zeros((total, EMBED_DIM), dtype=np.float32)
    sig864 = np.zeros((total, EMBED_DIM), dtype=np.float32)
    mirror_cos = np.zeros((total, len(TIERS)), dtype=np.float32)

    progress_path = args.out / "progress.npz"
    sources_sha = digest(args.sources)
    start_index = 0
    if args.limit == 0 and progress_path.is_file():
        with np.load(progress_path, allow_pickle=False) as arc:
            if str(arc["sources_sha256"].item()) == sources_sha and int(arc["requested"]) == total:
                start_index = int(arc["next_index"])
                if not 0 <= start_index <= total:
                    raise ValueError(f"续跑进度非法: {start_index}")
                sig256[:] = arc["siglip2_256_sym"]
                sig864[:] = arc["siglip2_864_sym"]
                mirror_cos[:] = arc["siglip2_mirror_cos"]
        if start_index:
            print(f"Resuming from completed {start_index}/{total} photos", flush=True)
    entries = entries[start_index:]

    loader = DataLoader(
        NativeSiglip2Dataset(entries, args.previews),
        batch_size=args.batch,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=collate_items,
    )

    started = time.monotonic()
    processed = start_index
    for items in loader:
        rows = [int(row_idx) for row_idx, _ in items]
        rgbs = [rgb for _, rgb in items]
        sym256, cos256 = encode_batch(model, processor, rgbs, TIERS[0], args.view_chunk)
        sig256[rows] = sym256.cpu().numpy()
        mirror_cos[rows, 0] = cos256.cpu().numpy()
        sym864, cos864 = encode_batch(model, processor, rgbs, TIERS[1], args.view_chunk)
        sig864[rows] = sym864.cpu().numpy()
        mirror_cos[rows, 1] = cos864.cpu().numpy()
        del rgbs, sym256, sym864, cos256, cos864
        previous = processed
        processed += len(rows)
        if processed // 1000 != previous // 1000 or processed == total:
            elapsed = time.monotonic() - started
            rate = (processed - start_index) / max(elapsed, 1e-6)
            print(
                f"  [{processed}/{total}] elapsed={elapsed:.1f}s rate={rate:.2f} img/s "
                f"rss_peak={monitor.peak / 1e9:.2f} GB",
                flush=True,
            )
        if args.limit == 0 and (
            processed // PROGRESS_EVERY != previous // PROGRESS_EVERY or processed == total
        ):
            np.savez(
                progress_path,
                next_index=np.int64(processed),
                requested=np.int64(total),
                sources_sha256=np.array(sources_sha),
                siglip2_256_sym=sig256,
                siglip2_864_sym=sig864,
                siglip2_mirror_cos=mirror_cos,
            )

    if processed != total:
        raise ValueError(f"处理张数 {processed} 与请求 {total} 不一致")
    for name, array in (("siglip2_256_sym", sig256), ("siglip2_864_sym", sig864)):
        if array.shape != (total, EMBED_DIM):
            raise ValueError(f"{name} 形状非法: {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} 含非有限值")
        norms = np.linalg.norm(array, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-4):
            raise ValueError(f"{name} 不是逐张 L2 归一化: min={norms.min():.6f} max={norms.max():.6f}")
    if not np.isfinite(mirror_cos).all() or np.abs(mirror_cos).max() > 1.0001:
        raise ValueError("siglip2_mirror_cos 非有限或超出余弦值域")

    np.save(args.out / "siglip2_256_sym.f32.npy", sig256)
    np.save(args.out / "siglip2_864_sym.f32.npy", sig864)
    np.save(args.out / "siglip2_mirror_cos.f32.npy", mirror_cos)
    (args.out / "fingerprints.json").write_text(
        json.dumps(fingerprints, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    peak_rss_gb = monitor.stop()
    if peak_rss_gb >= MAX_RSS_GB:
        raise RuntimeError(f"进程峰值 RSS {peak_rss_gb:.2f} GB 超过 {MAX_RSS_GB} GB 红线")

    identity = {
        "format": "native-siglip2-so400m-naflex-v1",
        "decode_version": "display-plane-v3",
        "photos": total,
        "model": "google/siglip2-so400m-patch16-naflex",
        "model_dir": str(model_dir),
        "vision_parameters": int(sum(p.numel() for p in parameters)),
        "embedding_dim": EMBED_DIM,
        "inference_dtype": "float32",
        "tiers": {
            "siglip2_256_sym": {
                "max_num_patches": TIERS[0],
                "token_budget": "224x224 CLIP-equivalent native-aspect forward",
            },
            "siglip2_864_sym": {
                "max_num_patches": TIERS[1],
                "native_grid": "24x36 for 3:2 and 36x24 for 2:3 after patch resize (384x576 / 576x384)",
                "forward": "single global self-attention over the whole uncropped image",
            },
        },
        "views_per_photo_per_tier": 2,
        "mirror": "horizontal pixel flip of the original-aspect RGB preview",
        "normalization": {
            "processor_mean": [0.5, 0.5, 0.5],
            "processor_std": [0.5, 0.5, 0.5],
            "pooler_dim": EMBED_DIM,
            "per_view_l2": True,
            "aggregation": "normalize(0.5 * (e_orig + e_mirror))",
        },
        "mirror_cos": "cos(e_orig, e_mirror) on per-view L2-normalized pooler_output; columns [256, 864]",
        "tf32": {"enabled_for_extraction": True, "gate_min_cosine": tf32_min_cos, "gate_threshold": 0.9999},
        "single_process": {"workers": 0, "pin_memory": False},
        "sources_sha256": sources_sha,
        "previews_identity_sha256": digest(args.previews / "identity.json"),
        "previews_complete_sha256": digest(args.previews / "complete.json"),
        "ref_foundation_fingerprints_sha256": digest(args.ref_foundation / "fingerprints.json"),
        "processor_config_sha256": digest(model_dir / "preprocessor_config.json"),
        "model_config_sha256": digest(model_dir / "config.json"),
        "model_safetensors_bytes": (model_dir / "model.safetensors").stat().st_size,
        "script_sha256": digest(Path(__file__)),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "total_elapsed_seconds": round(time.monotonic() - overall_started, 2),
        "peak_rss_gb": peak_rss_gb,
    }
    write_json(args.out / "identity.json", identity)
    write_json(args.out / "complete.json", {"requested": total, "completed": processed})
    progress_path.unlink(missing_ok=True)
    print(
        f"NATIVE SIGLIP2 DONE: {total} photos x 2 tiers x 2 views in {identity['elapsed_seconds']}s; "
        f"peak RSS={peak_rss_gb:.2f} GB; total elapsed {time.monotonic() - overall_started:.1f}s -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
