"""提取保持原生宽高比的 DINOv3-S 分块特征、高分辨率直线透视几何与朝向校正姿态底座（迭代 1–3 共用）。

只处理预登记的 v2 train 12894 张照片（或测试小清单），逐张校验 preview1024 缓存哈希：
1. 原生宽高比 DINOv3-S fp32 前向：按长边 576（16 整数倍，不经低清模糊、不压方）提取原生网格 patch（fp16 紧凑落盘）与 CLS；
2. 高分辨率直线透视几何：在 preview1024 上用 OpenCV LSD 提取近水平线倾角残差/离散度，以及近垂直线的左右对称收敛度与非对称歪斜度，外加明度死白/死黑与动态范围；
3. 传感器姿态对齐：读取 accel_export.csv，修正竖拍（H>W）机身 roll 落在 ±90° 的坐标系差异，输出画幅水平残差与俯仰相关度。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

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

DEFAULT_MODEL_DIR = Path.home() / ".cache/modelscope/hub/models/facebook/dinov3-vits16-pretrain-lvd1689m"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

GEOM_FEATURE_NAMES = [
    "is_portrait",
    "log_aspect",
    "log_megapixels",
    "diag_px_norm",
    "has_accel",
    "frame_roll_signed_deg",
    "frame_roll_abs_deg",
    "pitch_deg",
    "pitch_abs_deg",
    "horizon_relevance",
    "h_line_weight",
    "h_line_count_log",
    "h_tilt_abs_deg",
    "h_tilt_signed_deg",
    "h_tilt_std_deg",
    "v_line_weight",
    "v_line_count_log",
    "v_dev_abs_deg",
    "v_asym_lean_deg",
    "v_sym_conv_deg",
    "v_parallel_resid_deg",
    "luma_clip_hi",
    "luma_clip_lo",
    "luma_p05",
    "luma_p50",
    "luma_p95",
    "luma_dr",
    "sat_mean",
]


def sha256_bytes(data: bytes) -> str:
    """计算字节缓冲的 SHA256 小写十六进制摘要。"""
    return hashlib.sha256(data).hexdigest()


def load_accel_table(accel_csv: Path) -> dict[str, tuple[bool, float, float]]:
    """读取传感器姿态表，返回 fingerprint -> (has_accel, roll_deg, pitch_deg)。"""
    table: dict[str, tuple[bool, float, float]] = {}
    with accel_csv.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            fp = row["fingerprint"]
            if row["has_accel"] == "1" and row["roll_deg"] != "" and row["pitch_deg"] != "":
                table[fp] = (True, float(row["roll_deg"]), float(row["pitch_deg"]))
            else:
                table[fp] = (False, 0.0, 0.0)
    return table


def compute_frame_attitude(
    orig_w: int, orig_h: int, has_accel: bool, roll_deg: float, pitch_deg: float
) -> tuple[float, float, float, float, float, float]:
    """将机身传感器 roll/pitch 折算为当前显示朝向（横/竖画幅）下的水平残差与俯仰相关度。"""
    if not has_accel:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if orig_w >= orig_h:
        # 横拍：正常正持在 0° 附近；若倒持接近 ±180° 亦折回 [-90, 90]
        r = ((roll_deg + 180.0) % 360.0) - 180.0
        if r > 90.0:
            r -= 180.0
        elif r < -90.0:
            r += 180.0
        frame_roll = r
    else:
        # 竖拍：机身旋转 ±90°，水平基准在 |roll|=90°
        sign = 1.0 if roll_deg >= 0.0 else -1.0
        frame_roll = sign * (abs(roll_deg) - 90.0)
    pitch_abs = abs(pitch_deg)
    # 俯仰越接近 ±90°（正俯拍/正仰拍），重力横滚角越退化，水平约束自然减弱
    relevance = math.cos(math.radians(min(pitch_abs, 85.0)))
    return 1.0, float(frame_roll), float(abs(frame_roll)), float(pitch_deg), float(pitch_abs), float(relevance)


def extract_line_and_tonal(rgb: np.ndarray) -> list[float]:
    """在保持宽高比的预览图上提取 LSD 长直线水平/垂直透视几何与明度色彩统计。"""
    h, w, _ = rgb.shape
    diag = math.hypot(w, h)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    detected = lsd.detect(gray)[0]

    h_angles, h_weights = [], []
    v_devs, v_xs, v_weights = [], [], []

    if detected is not None and len(detected) > 0:
        segs = detected.reshape(-1, 4)
        dx = segs[:, 2] - segs[:, 0]
        dy = segs[:, 3] - segs[:, 1]
        lengths = np.hypot(dx, dy)
        keep = lengths >= max(16.0, 0.025 * diag)
        if np.any(keep):
            segs = segs[keep]
            dx = dx[keep]
            dy = dy[keep]
            lengths = lengths[keep]
            norm_w = lengths / diag

            # 近水平线：统一 dx >= 0，角度落在 [-90, 90]
            flip_h = (dx < 0) | ((dx == 0) & (dy < 0))
            dx_h = np.where(flip_h, -dx, dx)
            dy_h = np.where(flip_h, -dy, dy)
            theta_h = np.degrees(np.arctan2(dy_h, dx_h))
            mask_h = np.abs(theta_h) <= 15.0
            if np.any(mask_h):
                h_angles = theta_h[mask_h]
                h_weights = norm_w[mask_h]

            # 近垂直线：端点统一按 y 向上排列，计算相对正竖直方向的偏角 δ_v ∈ [-18, 18]
            # 图像坐标 y 向下为正：top 端点 y 更小
            first_is_top = segs[:, 1] <= segs[:, 3]
            x_top = np.where(first_is_top, segs[:, 0], segs[:, 2])
            y_top = np.where(first_is_top, segs[:, 1], segs[:, 3])
            x_bot = np.where(first_is_top, segs[:, 2], segs[:, 0])
            y_bot = np.where(first_is_top, segs[:, 3], segs[:, 1])
            delta_v = np.degrees(np.arctan2(x_top - x_bot, np.maximum(y_bot - y_top, 1e-4)))
            mask_v = np.abs(delta_v) <= 18.0
            if np.any(mask_v):
                v_devs = delta_v[mask_v]
                v_xs = 0.5 * (x_top[mask_v] + x_bot[mask_v]) / max(w, 1)
                v_weights = norm_w[mask_v]

    if len(h_weights) > 0:
        hw = float(np.sum(h_weights))
        hp = h_weights / hw
        h_cnt = math.log1p(len(h_weights))
        h_abs = float(np.sum(hp * np.abs(h_angles)))
        h_signed = float(np.sum(hp * h_angles))
        h_std = float(math.sqrt(max(0.0, float(np.sum(hp * (h_angles - h_signed) ** 2)))))
    else:
        hw, h_cnt, h_abs, h_signed, h_std = 0.0, 0.0, 0.0, 0.0, 0.0

    if len(v_weights) > 0:
        vw = float(np.sum(v_weights))
        vp = v_weights / vw
        v_cnt = math.log1p(len(v_weights))
        v_abs = float(np.sum(vp * np.abs(v_devs)))
        left_mask = v_xs < 0.5
        right_mask = ~left_mask
        if np.any(left_mask) and np.any(right_mask) and np.sum(v_weights[left_mask]) > 0.03 and np.sum(v_weights[right_mask]) > 0.03:
            mean_l = float(np.average(v_devs[left_mask], weights=v_weights[left_mask]))
            mean_r = float(np.average(v_devs[right_mask], weights=v_weights[right_mask]))
            # 正常对称仰拍：左半向右倾 (mean_l > 0)、右半向左倾 (mean_r < 0)，二者相加抵消
            v_asym_lean = 0.5 * abs(mean_l + mean_r)
            v_sym_conv = 0.5 * (mean_l - mean_r)
        else:
            mean_all = float(np.sum(vp * v_devs))
            v_asym_lean = abs(mean_all)
            v_sym_conv = 0.0

        # 扣除线性透视收敛 δ_v(x) = a + b*(x - 0.5) 后的非平行畸变残差
        xc = v_xs - 0.5
        mx = float(np.sum(vp * xc))
        my = float(np.sum(vp * v_devs))
        var_x = float(np.sum(vp * (xc - mx) ** 2))
        if var_x > 1e-4 and len(v_weights) >= 3:
            slope = float(np.sum(vp * (xc - mx) * (v_devs - my))) / var_x
            pred = my + slope * (xc - mx)
            v_resid = float(math.sqrt(max(0.0, float(np.sum(vp * (v_devs - pred) ** 2)))))
        else:
            v_resid = float(math.sqrt(max(0.0, float(np.sum(vp * (v_devs - my) ** 2)))))
    else:
        vw, v_cnt, v_abs, v_asym_lean, v_sym_conv, v_resid = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    rgb_f = rgb.astype(np.float32) / 255.0
    luma = 0.2126 * rgb_f[:, :, 0] + 0.7152 * rgb_f[:, :, 1] + 0.0722 * rgb_f[:, :, 2]
    clip_hi = float(np.mean(luma > 0.985))
    clip_lo = float(np.mean(luma < 0.015))
    p05, p50, p95 = [float(v) for v in np.percentile(luma, [5, 50, 95])]
    cmax = rgb_f.max(axis=2)
    cmin = rgb_f.min(axis=2)
    sat = np.where(cmax > 1e-4, (cmax - cmin) / np.maximum(cmax, 1e-4), 0.0)
    sat_mean = float(np.mean(sat))

    return [
        hw, h_cnt, h_abs, h_signed, h_std,
        vw, v_cnt, v_abs, v_asym_lean, v_sym_conv, v_resid,
        clip_hi, clip_lo, p05, p50, p95, p95 - p05, sat_mean,
    ]


def target_dino_size(width: int, height: int, long_edge: int) -> tuple[int, int]:
    """计算保持宽高比且两边均为 16 整数倍的目标像素尺寸 (target_w, target_h)。"""
    scale = long_edge / max(width, height)
    tw = max(16, int(round(width * scale / 16.0)) * 16)
    th = max(16, int(round(height * scale / 16.0)) * 16)
    return tw, th


class PreviewFoundationDataset(Dataset):
    """核验预览 PNG 哈希、提取高分辨率直线与明度几何，并缩放为固定原生网格像素以供批推理。"""

    def __init__(self, entries: list[tuple[int, str, dict, tuple[bool, float, float]]], previews: Path, long_edge: int):
        self.entries = entries
        self.previews = previews
        self.long_edge = long_edge

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, slot: int):
        row_idx, fp, record, (has_acc, roll_deg, pitch_deg) = self.entries[slot]
        png_path = self.previews / f"{fp}.preview.png"
        png_bytes = png_path.read_bytes()
        if sha256_bytes(png_bytes) != record["preview_sha256"]:
            raise ValueError(f"预览 PNG 哈希不匹配: {fp}")
        arr = np.frombuffer(png_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"预览 PNG 解码失败: {fp}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        orig_w, orig_h = int(record["width"]), int(record["height"])
        is_portrait = 1.0 if orig_h > orig_w else 0.0
        log_aspect = math.log(max(orig_w, 1) / max(orig_h, 1))
        log_mp = math.log(max(orig_w * orig_h, 1) / 1e6)
        diag_norm = math.hypot(orig_w, orig_h) / 7000.0

        att = compute_frame_attitude(orig_w, orig_h, has_acc, roll_deg, pitch_deg)
        line_tonal = extract_line_and_tonal(rgb)
        geom = np.array([is_portrait, log_aspect, log_mp, diag_norm, *att, *line_tonal], dtype=np.float32)

        tw, th = target_dino_size(rgb.shape[1], rgb.shape[0], self.long_edge)
        with Image.fromarray(rgb) as pil_img:
            resized = np.asarray(pil_img.resize((tw, th), Image.BICUBIC), dtype=np.uint8)
        return row_idx, torch.from_numpy(resized.copy()), torch.from_numpy(geom)


def main() -> int:
    """按原生网格桶批量前向提取 DINOv3-S patch/CLS 与几何姿态特征并落盘。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=AUDIT_PIPELINE_ROOT / "zero_shot_20261111/train_sources.json")
    parser.add_argument("--previews", type=Path, default=CACHE_ROOT / "preview1024-display-plane-v3-train-20261111")
    parser.add_argument("--accel", type=Path, default=CACHE_ROOT / "accel_export.csv")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--long-edge", type=int, default=576)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="仅用于小样本冒烟核验；0 表示全量")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.long_edge % 16 != 0 or args.long_edge < 256:
        raise ValueError("--long-edge 必须为不小于 256 的 16 整数倍")

    prev_identity = json.loads((args.previews / "identity.json").read_text(encoding="utf-8"))
    prev_complete = json.loads((args.previews / "complete.json").read_text(encoding="utf-8"))
    if prev_identity["decode_version"] != "display-plane-v3" or prev_complete["completed"] != prev_complete["requested"]:
        raise ValueError("preview1024 缓存版本或完成闸不合法")

    sources = json.loads(args.sources.read_text(encoding="utf-8"))
    if args.limit > 0:
        sources = sources[: args.limit]
    total = len(sources)
    accel_table = load_accel_table(args.accel)

    print(f"Scanning {total} preview records & grouping by native aspect grid...", flush=True)
    buckets: dict[tuple[int, int], list[tuple[int, str, dict, tuple[bool, float, float]]]] = defaultdict(list)
    fingerprints: list[str] = []
    grid_shapes = np.zeros((total, 2), dtype=np.int16)
    orig_shapes = np.zeros((total, 2), dtype=np.int32)

    for idx, item in enumerate(sources):
        fp = item["Fingerprint"]
        fingerprints.append(fp)
        rec = json.loads((args.previews / f"{fp}.json").read_text(encoding="utf-8"))
        orig_w, orig_h = int(rec["width"]), int(rec["height"])
        orig_shapes[idx] = (orig_h, orig_w)
        # 预览缩放保持原宽高比，目标网格由原图宽高比唯一决定
        tw, th = target_dino_size(orig_w, orig_h, args.long_edge)
        hp, wp = th // 16, tw // 16
        grid_shapes[idx] = (hp, wp)
        buckets[(hp, wp)].append((idx, fp, rec, accel_table.get(fp, (False, 0.0, 0.0))))

    offsets = np.zeros(total + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(grid_shapes[:, 0].astype(np.int64) * grid_shapes[:, 1].astype(np.int64))
    total_tokens = int(offsets[-1])
    print(
        f"Grouped into {len(buckets)} native grid shapes; total photos={total}, total tokens={total_tokens} "
        f"(~{total_tokens * 384 * 2 / 1e9:.2f} GB fp16)",
        flush=True,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    patches_path = args.out / "patches.f16.npy"
    patches_mm = np.lib.format.open_memmap(patches_path, mode="w+", dtype=np.float16, shape=(total_tokens, 384))
    native_cls = np.full((total, 384), np.nan, dtype=np.float32)
    geom_features = np.full((total, len(GEOM_FEATURE_NAMES)), np.nan, dtype=np.float32)

    from transformers import AutoModel

    model = AutoModel.from_pretrained(args.model_dir, local_files_only=True).cuda().eval()
    mean = torch.tensor(MEAN, device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(STD, device="cuda", dtype=torch.float32).view(1, 3, 1, 1)

    started = time.monotonic()
    processed = 0
    max_f16_cos_drop = 0.0

    with torch.no_grad():
        for (hp, wp), group_entries in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
            ntok = hp * wp
            loader = DataLoader(
                PreviewFoundationDataset(group_entries, args.previews, args.long_edge),
                batch_size=args.batch,
                num_workers=args.workers if len(group_entries) >= args.batch else 0,
                pin_memory=True,
            )
            for row_indices, pixels_u8, geoms in loader:
                x = (pixels_u8.cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
                hidden = model(pixel_values=x).last_hidden_state.float()
                cls_batch = hidden[:, 0, :]
                patch_batch = hidden[:, -ntok:, :]
                patch_f16 = patch_batch.half()

                # 抽检 fp32 vs fp16 逐 token 余弦保真度
                if processed == 0:
                    p32 = patch_batch[0] / patch_batch[0].norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    p16 = patch_f16[0].float()
                    p16 = p16 / p16.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    min_cos = float((p32 * p16).sum(dim=-1).min().item())
                    max_f16_cos_drop = max(max_f16_cos_drop, 1.0 - min_cos)
                    if min_cos < 0.9995:
                        raise ValueError(f"fp16 量化余弦损失过大: min_cos={min_cos}")

                cls_np = cls_batch.cpu().numpy()
                patch_np = patch_f16.cpu().numpy()
                geom_np = geoms.numpy()

                for b_slot, r_idx in enumerate(row_indices.tolist()):
                    s, e = int(offsets[r_idx]), int(offsets[r_idx + 1])
                    patches_mm[s:e] = patch_np[b_slot]
                    native_cls[r_idx] = cls_np[b_slot]
                    geom_features[r_idx] = geom_np[b_slot]

                processed += len(row_indices)
                if processed % 1000 < len(row_indices) or processed == total:
                    print(
                        f"  [{processed}/{total}] grid=({hp}x{wp}) elapsed={time.monotonic() - started:.1f}s",
                        flush=True,
                    )

    patches_mm.flush()
    del patches_mm

    if not np.isfinite(native_cls).all() or not np.isfinite(geom_features).all():
        raise ValueError("输出 CLS 或几何特征包含非有限值")

    np.save(args.out / "native_cls.f32.npy", native_cls)
    np.save(args.out / "geom_attitude.f32.npy", geom_features)
    np.save(args.out / "grid_shapes.i16.npy", grid_shapes)
    np.save(args.out / "orig_shapes.i32.npy", orig_shapes)
    np.save(args.out / "grid_offsets.i64.npy", offsets)
    (args.out / "fingerprints.json").write_text(json.dumps(fingerprints, indent=2) + "\n", encoding="utf-8", newline="\n")
    (args.out / "geom_feature_names.json").write_text(
        json.dumps(GEOM_FEATURE_NAMES, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    identity = {
        "format": "native-foundation-v1",
        "decode_version": "display-plane-v3",
        "long_edge": args.long_edge,
        "patch_size": 16,
        "photos": total,
        "total_tokens": total_tokens,
        "unique_grid_shapes": {f"{hp}x{wp}": len(items) for (hp, wp), items in sorted(buckets.items())},
        "max_f16_cos_drop_sample": max_f16_cos_drop,
        "sources_sha256": digest(args.sources),
        "previews_identity_sha256": digest(args.previews / "identity.json"),
        "accel_sha256": digest(args.accel),
        "model_config_sha256": digest(args.model_dir / "config.json"),
        "script_sha256": digest(Path(__file__)),
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    write_json(args.out / "identity.json", identity)
    print(f"NATIVE FOUNDATION DONE: {total} photos, {total_tokens} tokens in {identity['elapsed_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
