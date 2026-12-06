"""提取原生宽高比双镜像 DINOv3-S 第 8 层冻结隐状态缓存（模长分离高保真压缩 + 严格一致性闸）。

只处理预登记的 v2 train 12894 张照片：逐张校验 preview1024 缓存哈希，按长边 576（16 整数倍）
原生网格以纯 fp32 前向提取 `embeddings + model.layer[0..8]` 在原图与水平像素翻转镜像下的输出，
以「逐 token 方向 fp16 × 模长 fp32」压缩落盘（还原 `dir_f16.float() * norm_f32`），供后续仅微调
`model.layer[9..11]` 时单遍复用冻结前段。

正式全量前先对两类网格各 8 张做硬闸：完整模型输出 vs 分段提取 + 量化重建 + 后三层续跑，
要求逐 token 余弦 >= 0.9999，且与 native-foundation 参考缓存的 CLS/patch 余弦分别 >= 0.9999 / 0.9995。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "audit"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from photodb_paths import AUDIT_PIPELINE_ROOT, CACHE_ROOT  # noqa: E402
from evaluation_protocol import digest, write_json
from extract_native_foundation import MEAN, STD, sha256_bytes, target_dino_size

DEFAULT_MODEL_DIR = Path.home() / ".cache/modelscope/hub/models/facebook/dinov3-vits16-pretrain-lvd1689m"
PATCH_SIZE = 16
PREFIX_TOKENS = 5  # 1 CLS + 4 register tokens
GATE_PER_BUCKET = 8


class NativeMidDataset(Dataset):
    """核验预览 PNG 哈希并按原生网格缩放像素，供冻结前段双镜像批推理。"""

    def __init__(self, entries: list[tuple[int, str, dict]], previews: Path, long_edge: int):
        self.entries = entries
        self.previews = previews
        self.long_edge = long_edge

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, slot: int):
        row_idx, fp, record = self.entries[slot]
        png_bytes = (self.previews / f"{fp}.preview.png").read_bytes()
        if sha256_bytes(png_bytes) != record["preview_sha256"]:
            raise ValueError(f"预览 PNG 哈希不匹配: {fp}")
        arr = np.frombuffer(png_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"预览 PNG 解码失败: {fp}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        tw, th = target_dino_size(rgb.shape[1], rgb.shape[0], self.long_edge)
        with Image.fromarray(rgb) as pil_img:
            resized = np.asarray(pil_img.resize((tw, th), Image.BICUBIC), dtype=np.uint8)
        return row_idx, torch.from_numpy(resized.copy()), th // PATCH_SIZE, tw // PATCH_SIZE


def normalize_batch(pixels_u8: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """将 uint8 NHWC 像素按 DINOv3 预处理折算为 fp32 NCHW 归一化张量。"""
    return (pixels_u8.cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255.0 - mean) / std


def split_norm_dir(hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """把 fp32 隐状态拆成逐 token 模长（fp32）与单位方向（fp16），避免 fp16 直接存值溢出/下溢。"""
    norm_f32 = hidden.norm(dim=-1)
    dir_f16 = (hidden / norm_f32.clamp_min(1e-12).unsqueeze(-1)).half()
    return norm_f32, dir_f16


def merge_norm_dir(norm_f32: torch.Tensor, dir_f16: torch.Tensor) -> torch.Tensor:
    """按落盘约定还原隐状态：方向 fp16 升 fp32 后乘回逐 token 模长。"""
    return dir_f16.float() * norm_f32.unsqueeze(-1)


def forward_frozen(model, x: torch.Tensor, pos_emb, split_layer: int) -> torch.Tensor:
    """前向冻结前段（embeddings + model.layer[0..split_layer-1]），返回第 split_layer 层输入隐状态。"""
    h = model.embeddings(x)
    for blk in model.model.layer[:split_layer]:
        h = blk(h, position_embeddings=pos_emb)
    return h


def forward_finetune(model, h: torch.Tensor, pos_emb, split_layer: int) -> torch.Tensor:
    """续跑后续层与最终 LayerNorm，模拟微调段消费还原隐状态后的输出。"""
    for blk in model.model.layer[split_layer:]:
        h = blk(h, position_embeddings=pos_emb)
    return model.norm(h)


def run_parity_gate(
    model,
    args: argparse.Namespace,
    buckets: dict[tuple[int, int], list[tuple[int, str, dict]]],
    rope_gpu: dict[str, tuple[torch.Tensor, torch.Tensor]],
    mean: torch.Tensor,
    std: torch.Tensor,
    ref_cls: np.ndarray,
    ref_patches: np.ndarray,
    ref_offsets: np.ndarray,
) -> dict[str, float]:
    """两类网格各取前 8 张做完整前向 vs 分段量化重建的逐 token 余弦硬闸，不过闸直接报错。"""
    min_tok_cos = 1.0
    min_cls_cos = 1.0
    min_patch_cos = 1.0
    min_roundtrip_cos = 1.0

    with torch.no_grad():
        for (hp, wp), items in sorted(buckets.items()):
            picked = items[:GATE_PER_BUCKET]
            if len(picked) < GATE_PER_BUCKET:
                raise ValueError(
                    f"网格 {hp}x{wp} 仅 {len(picked)} 张，无法完成 {2 * GATE_PER_BUCKET} 图一致性闸；请提高 --limit"
                )
            dataset = NativeMidDataset(picked, args.previews, args.long_edge)
            samples = [dataset[slot] for slot in range(len(picked))]
            for _, _, sample_hp, sample_wp in samples:
                if (sample_hp, sample_wp) != (hp, wp):
                    raise ValueError(f"预览缩放网格 {(sample_hp, sample_wp)} 与桶 {(hp, wp)} 不一致")
            row_indices = torch.tensor([sample[0] for sample in samples], dtype=torch.long)
            pixels = torch.stack([sample[1] for sample in samples])
            rows = row_indices.tolist()

            x = normalize_batch(pixels, mean, std)
            pos_emb = rope_gpu[f"{hp}x{wp}"]
            reference = model(pixel_values=x).last_hidden_state.float()
            h8 = forward_frozen(model, x, pos_emb, args.split_layer)
            norm_f32, dir_f16 = split_norm_dir(h8)
            h_rec = merge_norm_dir(norm_f32, dir_f16)
            seq_rec = forward_finetune(model, h_rec, pos_emb, args.split_layer).float()

            roundtrip_cos = float(
                F.cosine_similarity(h_rec, h8, dim=-1).min().item()
            )
            tok_cos = float(F.cosine_similarity(seq_rec, reference, dim=-1).min().item())

            cls_ref = torch.from_numpy(np.asarray(ref_cls[rows], dtype=np.float32)).cuda()
            patch_ref = torch.stack(
                [
                    torch.from_numpy(
                        np.asarray(ref_patches[int(ref_offsets[r]) : int(ref_offsets[r + 1])], dtype=np.float32)
                    ).cuda()
                    for r in rows
                ]
            )
            patch_rec = seq_rec[:, PREFIX_TOKENS:, :]
            if patch_rec.shape[1] != patch_ref.shape[1]:
                raise ValueError("参考 patch 数与重建 patch 数不一致")
            cls_cos = float(F.cosine_similarity(seq_rec[:, 0, :], cls_ref, dim=-1).min().item())
            patch_cos = float(F.cosine_similarity(patch_rec, patch_ref, dim=-1).min().item())

            min_tok_cos = min(min_tok_cos, tok_cos)
            min_cls_cos = min(min_cls_cos, cls_cos)
            min_patch_cos = min(min_patch_cos, patch_cos)
            min_roundtrip_cos = min(min_roundtrip_cos, roundtrip_cos)
            print(
                f"  gate {hp}x{wp}: n={len(picked)} seq_len={seq_rec.shape[1]} "
                f"min_tok_cos_vs_fp32={tok_cos:.10f} min_cls_cos_vs_ref={cls_cos:.10f} "
                f"min_patch_cos_vs_ref={patch_cos:.10f} min_h8_roundtrip_cos={roundtrip_cos:.10f}",
                flush=True,
            )
            del pixels, x, reference, h8, norm_f32, dir_f16, h_rec, seq_rec, cls_ref, patch_ref

    if min_tok_cos < 0.9999:
        raise ValueError(f"分段量化重建 vs fp32 全图逐 token 余弦未过闸: {min_tok_cos:.10f} < 0.9999")
    if min_cls_cos < 0.9999:
        raise ValueError(f"重建 CLS vs native-foundation CLS 余弦未过闸: {min_cls_cos:.10f} < 0.9999")
    if min_patch_cos < 0.9995:
        raise ValueError(f"重建 patch vs native-foundation patch 余弦未过闸: {min_patch_cos:.10f} < 0.9995")

    print(
        f"PARITY GATE PASSED: min_tok_cos_vs_fp32={min_tok_cos:.10f} "
        f"min_cls_cos_vs_ref={min_cls_cos:.10f} min_patch_cos_vs_ref={min_patch_cos:.10f}",
        flush=True,
    )
    return {
        "min_tok_cos_vs_fp32": min_tok_cos,
        "min_cls_cos_vs_native_foundation": min_cls_cos,
        "min_patch_cos_vs_native_foundation": min_patch_cos,
        "min_h8_roundtrip_cos": min_roundtrip_cos,
    }


def check_finite(path: Path, rows_per_chunk: int = 256, require_positive: bool = False) -> None:
    """分块回读落盘数组并核验有限性（模长额外要求为正），避免一次性载入大缓存。"""
    array = np.load(path, mmap_mode="r")
    for start in range(0, array.shape[0], rows_per_chunk):
        block = np.asarray(array[start : start + rows_per_chunk])
        if not np.isfinite(block).all():
            raise ValueError(f"{path.name} 存在非有限值（行 {start} 起）")
        if require_positive and (block <= 0.0).any():
            raise ValueError(f"{path.name} 存在非正模长（行 {start} 起）")
    del array


def main() -> int:
    """校验输入身份与顺序，先过 16 图一致性闸，再按网格桶全量提取双镜像第 8 层隐状态并落盘。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=AUDIT_PIPELINE_ROOT / "zero_shot_20261111/train_sources.json")
    parser.add_argument(
        "--previews", type=Path, default=CACHE_ROOT / "preview1024-display-plane-v3-train-20261111"
    )
    parser.add_argument(
        "--ref-foundation", type=Path, default=CACHE_ROOT / "native-foundation-v1-train-20261125"
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--split-layer", type=int, default=9, help="冻结 0..split-layer-1 层，余下留待微调")
    parser.add_argument("--long-edge", type=int, default=576)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="仅用于小样本冒烟核验；0 表示全量")
    parser.add_argument("--out", type=Path, default=CACHE_ROOT / "native-mid-l8-v1-train-20261127")
    args = parser.parse_args()

    if args.long_edge % PATCH_SIZE != 0 or args.long_edge < 256:
        raise ValueError("--long-edge 必须为不小于 256 的 16 整数倍")
    if not 1 <= args.split_layer <= 11:
        raise ValueError("--split-layer 必须落在 [1, 11]，以保留至少一层供后续微调")
    if args.batch < 1 or args.workers < 0 or args.limit < 0:
        raise ValueError("--batch 必须为正，--workers 与 --limit 不得为负")

    overall_started = time.monotonic()

    prev_identity = json.loads((args.previews / "identity.json").read_text(encoding="utf-8"))
    prev_complete = json.loads((args.previews / "complete.json").read_text(encoding="utf-8"))
    if prev_identity["decode_version"] != "display-plane-v3":
        raise ValueError("preview1024 缓存解码版本不是 display-plane-v3")
    if prev_complete["completed"] != prev_complete["requested"]:
        raise ValueError("preview1024 缓存完成闸不合法")

    sources = json.loads(args.sources.read_text(encoding="utf-8"))
    if args.limit > 0:
        sources = sources[: args.limit]
    total = len(sources)
    if total == 0:
        raise ValueError("--sources 为空或 --limit 截断后为空")

    ref_fingerprints = json.loads((args.ref_foundation / "fingerprints.json").read_text(encoding="utf-8"))
    fingerprints = [item["Fingerprint"] for item in sources]
    if args.limit == 0:
        if len(fingerprints) != len(ref_fingerprints) or fingerprints != ref_fingerprints:
            raise ValueError("--sources 指纹清单与 ref-foundation 长度或逐元素顺序不一致")
    elif fingerprints != ref_fingerprints[:total]:
        raise ValueError("--limit 子集与 ref-foundation 指纹清单前缀不一致")

    print(f"Scanning {total} preview records & grouping by native aspect grid...", flush=True)
    buckets: dict[tuple[int, int], list[tuple[int, str, dict]]] = defaultdict(list)
    grid_shapes = np.zeros((total, 2), dtype=np.int16)
    for idx, item in enumerate(sources):
        fp = item["Fingerprint"]
        record = json.loads((args.previews / f"{fp}.json").read_text(encoding="utf-8"))
        tw, th = target_dino_size(int(record["width"]), int(record["height"]), args.long_edge)
        hp, wp = th // PATCH_SIZE, tw // PATCH_SIZE
        grid_shapes[idx] = (hp, wp)
        buckets[(hp, wp)].append((idx, fp, record))

    seq_lens = {f"{hp}x{wp}": PREFIX_TOKENS + hp * wp for (hp, wp) in sorted(buckets)}
    if len(set(seq_lens.values())) != 1:
        raise ValueError(f"原生网格的序列长度不唯一，无法按统一形状落盘: {seq_lens}")
    seq_len = next(iter(set(seq_lens.values())))
    print(
        f"Grouped into {len(buckets)} native grid shapes {sorted(buckets)}; seq_len={seq_len}; "
        f"photos={total} (~{total * seq_len * 384 * 2 * 2 / 1e9:.2f} GB fp16 dir + norms)",
        flush=True,
    )

    ref_cls = np.load(args.ref_foundation / "native_cls.f32.npy", mmap_mode="r")
    ref_patches = np.load(args.ref_foundation / "patches.f16.npy", mmap_mode="r")
    ref_offsets = np.load(args.ref_foundation / "grid_offsets.i64.npy")
    if ref_cls.shape[0] != len(ref_fingerprints) or ref_offsets.shape[0] != len(ref_fingerprints) + 1:
        raise ValueError("ref-foundation CLS/偏移清单长度与指纹清单不一致")
    if int(ref_offsets[-1]) != ref_patches.shape[0]:
        raise ValueError("ref-foundation patch 总 token 数与偏移不符")

    from transformers import AutoModel

    model = AutoModel.from_pretrained(args.model_dir, local_files_only=True).cuda().eval()
    num_layers = len(model.model.layer)
    if args.split_layer >= num_layers:
        raise ValueError(f"--split-layer {args.split_layer} 不小于模型层数 {num_layers}")
    param_dtypes = {param.dtype for param in model.parameters()}
    if param_dtypes != {torch.float32}:
        raise ValueError(f"模型权重不是纯 fp32: {param_dtypes}")

    mean = torch.tensor(MEAN, device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(STD, device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    model_dtype = next(model.parameters()).dtype

    # 每类原生网格的 RoPE 只由分辨率决定，预计算后复用，落盘为 CPU fp32 供后续微调复原前段。
    rope_gpu: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    rope_cpu: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for (hp, wp) in sorted(buckets):
        dummy = torch.zeros((1, 3, hp * PATCH_SIZE, wp * PATCH_SIZE), device="cuda", dtype=torch.float32)
        cos, sin = model.rope_embeddings(dummy)
        if cos.dtype != model_dtype or sin.dtype != model_dtype:
            raise ValueError("RoPE 输出精度与模型权重不一致")
        rope_gpu[f"{hp}x{wp}"] = (cos, sin)
        rope_cpu[f"{hp}x{wp}"] = (cos.detach().cpu(), sin.detach().cpu())
        del dummy
    print(f"Prepared RoPE for {sorted(rope_cpu)}: {[tuple(v.shape) for v in rope_cpu[next(iter(rope_cpu))]]}", flush=True)

    started = time.monotonic()
    parity = run_parity_gate(model, args, buckets, rope_gpu, mean, std, ref_cls, ref_patches, ref_offsets)
    del ref_cls, ref_patches, ref_offsets

    args.out.mkdir(parents=True, exist_ok=True)
    dir_shape = (total, seq_len, 384)
    norm_shape = (total, seq_len)
    orig_dir_path = args.out / "h8_orig_dir.f16.npy"
    orig_norm_path = args.out / "h8_orig_norm.f32.npy"
    mirror_dir_path = args.out / "h8_mirror_dir.f16.npy"
    mirror_norm_path = args.out / "h8_mirror_norm.f32.npy"
    orig_dir_mm = np.lib.format.open_memmap(orig_dir_path, mode="w+", dtype=np.float16, shape=dir_shape)
    orig_norm_mm = np.lib.format.open_memmap(orig_norm_path, mode="w+", dtype=np.float32, shape=norm_shape)
    mirror_dir_mm = np.lib.format.open_memmap(mirror_dir_path, mode="w+", dtype=np.float16, shape=dir_shape)
    mirror_norm_mm = np.lib.format.open_memmap(mirror_norm_path, mode="w+", dtype=np.float32, shape=norm_shape)

    processed = 0
    with torch.no_grad():
        for (hp, wp), group_entries in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
            loader = DataLoader(
                NativeMidDataset(group_entries, args.previews, args.long_edge),
                batch_size=args.batch,
                num_workers=args.workers if len(group_entries) >= args.batch else 0,
                pin_memory=True,
            )
            pos_emb = rope_gpu[f"{hp}x{wp}"]
            for row_indices, pixels_u8, sample_hp, sample_wp in loader:
                if int(sample_hp.min()) != hp or int(sample_wp.min()) != wp:
                    raise ValueError(f"批次网格 {(int(sample_hp[0]), int(sample_wp[0]))} 与桶 {(hp, wp)} 不一致")
                rows = row_indices.tolist()
                x_orig = normalize_batch(pixels_u8, mean, std)
                x_mirror = torch.flip(x_orig, dims=[3])

                for x, dir_mm, norm_mm in ((x_orig, orig_dir_mm, orig_norm_mm), (x_mirror, mirror_dir_mm, mirror_norm_mm)):
                    hidden = forward_frozen(model, x, pos_emb, args.split_layer)
                    norm_f32, dir_f16 = split_norm_dir(hidden)
                    if not bool(torch.isfinite(norm_f32).all()) or not bool(torch.isfinite(dir_f16).all()):
                        raise ValueError("隐状态模长或方向出现非有限值")
                    dir_mm[rows] = dir_f16.cpu().numpy()
                    norm_mm[rows] = norm_f32.cpu().numpy()

                processed += len(rows)
                if processed % 1000 < len(rows) or processed == total:
                    print(
                        f"  [{processed}/{total}] grid=({hp}x{wp}) elapsed={time.monotonic() - started:.1f}s",
                        flush=True,
                    )

    for memmap in (orig_dir_mm, orig_norm_mm, mirror_dir_mm, mirror_norm_mm):
        memmap.flush()
    del orig_dir_mm, orig_norm_mm, mirror_dir_mm, mirror_norm_mm
    if processed != total:
        raise ValueError(f"处理张数 {processed} 与请求 {total} 不一致")

    for path in (orig_dir_path, mirror_dir_path):
        check_finite(path)
    for path in (orig_norm_path, mirror_norm_path):
        check_finite(path, require_positive=True)

    np.save(args.out / "grid_shapes.i16.npy", grid_shapes)
    torch.save(rope_cpu, args.out / "rope_embeddings.pt")
    (args.out / "fingerprints.json").write_text(json.dumps(fingerprints, indent=2) + "\n", encoding="utf-8", newline="\n")

    identity = {
        "format": "native-mid-l8-v1",
        "decode_version": "display-plane-v3",
        "long_edge": args.long_edge,
        "patch_size": PATCH_SIZE,
        "split_layer": args.split_layer,
        "num_layers": num_layers,
        "frozen_segment": f"embeddings + model.layer[0..{args.split_layer - 1}]",
        "finetune_segment": [f"model.layer[{index}]" for index in range(args.split_layer, num_layers)],
        "seq_len": seq_len,
        "prefix_tokens": PREFIX_TOKENS,
        "photos": total,
        "model_dtype": str(model_dtype),
        "unique_grid_shapes": {f"{hp}x{wp}": len(items) for (hp, wp), items in sorted(buckets.items())},
        "parity_gate": parity,
        "storage": {
            "dir": "float16 unit direction per token",
            "norm": "float32 per-token norm",
            "restore": "h = dir_f16.float() * norm_f32.unsqueeze(-1)",
        },
        "sources_sha256": digest(args.sources),
        "previews_identity_sha256": digest(args.previews / "identity.json"),
        "ref_foundation_fingerprints_sha256": digest(args.ref_foundation / "fingerprints.json"),
        "model_config_sha256": digest(args.model_dir / "config.json"),
        "script_sha256": digest(Path(__file__)),
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    write_json(args.out / "identity.json", identity)
    write_json(args.out / "complete.json", {"requested": total, "completed": processed})
    print(
        f"NATIVE MID L8 DONE: {total} photos x 2 views, seq_len={seq_len} in {identity['elapsed_seconds']}s; "
        f"total elapsed {time.monotonic() - overall_started:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
