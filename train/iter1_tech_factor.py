"""迭代 1：原图像素物理底座对齐、监督成因分层审计与内容感知技术因子 s_tech 三折留出验证。

预登记见 EXECUTION-LOG.md 2026-11-25「迭代 1」。核心流程：
1. 读取并核验 display-plane-v3 原图 CV 网格缓存 [7,32,32]，1:1 复现产品 CvHeatmap 的逐格锐度/拖影/方向一致性与
   全图刚体运动拟合不变量（平移/旋转/全局方向一致性/残差），并与 native-foundation-v1 的原生宽高比 DINOv3 patch
   及朝向校正姿态/直线透视几何对齐；
2. 对 train 14 事件同段相似跨档对做物理成因分层审计，定量分离“像素近全等随机淘汰连拍对”与“明确技术差异对”；
3. 按事件三折 × 三种子训练受控四臂（tech_full / tech_no_tie / phys_global / tech_shuffle_cv），在未改动的客观留出集
   （golden 盲评星差 ≥3 及含 0★ 对、同段 cos≥0.95 与 ≥0.88 的 0★ vs ≥1★ 对、整场 AP≥1/≥3 与四档平均召回融合检验）
   上判读过闸或砍除冗余模块；全程不触碰 val/test。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "audit"))
sys.path.insert(0, str(ROOT))
from photodb_paths import ANNOTATION_ROOT, AUDIT_PIPELINE_ROOT, CACHE_ROOT, TRAIN_PIPELINE_ROOT  # noqa: E402
import rating_baseline as rb
from evaluation_protocol import binary_ranking, digest, write_json
from golden_label_check import pair_rows, read_groups
from scene_comparator import GAMMAS, segments_of, similar_edges, tilt
from within_scene_audit import baseline_oof

SEEDS = (0, 1, 2)
STEPS = 1200
BATCH = 256
LR = 1.5e-3
WEIGHT_DECAY = 1e-2
WARMUP = 100
ROLE_DIM = 16
HIDDEN = 32
GRL_WEIGHT = 0.15
TIE_WEIGHT = 0.5
BOOTSTRAP_SEED = 20261125
SHUFFLE_SEED = 20261125

# 产品 CvHeatmap.cs 常量 1:1 对齐
WIDTH_SHARP_PX = 1.5
WIDTH_VIS_PX = 10.0
CONTRAST_LOW = 60.0
CONTRAST_HIGH = 160.0
DRAG_R_MIN_DISPLAY = 0.00033
DRAG_R_RAMP_END = 0.0005
DRAG_R_FALLOFF_START = 0.0020
DRAG_R_MAX_VALID = 0.0040
ANISOTROPY_MIN = 0.20
LOCAL_RADIUS = 2
LOCAL_MIN_SAMPLES = 5

RIGID_FEATURE_NAMES = [
    "cv_valid_edge_frac",
    "cv_sharp_mean",
    "cv_sharp_p90",
    "cv_acuity_p90",
    "cv_contrast_mean",
    "rigid_mask_ratio",
    "rigid_weight_log",
    "rigid_translate_r_mm",
    "rigid_omega_px_r_mm",
    "rigid_r_global",
    "rigid_r_local_p10",
    "rigid_resid_motion_ratio",
]


def contrast_factor_np(contrast: np.ndarray) -> np.ndarray:
    """复现 CvHeatmap.ContrastFactor：block_contrast [60,160] 线性映射到 [0,1]。"""
    out = np.zeros_like(contrast, dtype=np.float32)
    valid = np.isfinite(contrast) & (contrast > CONTRAST_LOW)
    out[valid] = np.clip((contrast[valid] - CONTRAST_LOW) / (CONTRAST_HIGH - CONTRAST_LOW), 0.0, 1.0)
    return out


def trapezoid_weight_np(drag_r: np.ndarray) -> np.ndarray:
    """复现 CvHeatmap.TrapezoidWeight：drag_r 梯形置信权重。"""
    w = np.zeros_like(drag_r, dtype=np.float32)
    m1 = (drag_r > DRAG_R_MIN_DISPLAY) & (drag_r < DRAG_R_RAMP_END)
    m2 = (drag_r >= DRAG_R_RAMP_END) & (drag_r <= DRAG_R_FALLOFF_START)
    m3 = (drag_r > DRAG_R_FALLOFF_START) & (drag_r < DRAG_R_MAX_VALID)
    w[m1] = (drag_r[m1] - DRAG_R_MIN_DISPLAY) / (DRAG_R_RAMP_END - DRAG_R_MIN_DISPLAY)
    w[m2] = 1.0
    w[m3] = (DRAG_R_MAX_VALID - drag_r[m3]) / (DRAG_R_MAX_VALID - DRAG_R_FALLOFF_START)
    return w


def process_single_cv_grid(grid7: np.ndarray, diag: float) -> tuple[np.ndarray, np.ndarray]:
    """从 [7,32,32] 原始 CV 网格提取 [7,32,32] 归一化空间通道与 [12] 刚体/全局物理特征（对齐 CvHeatmap.cs）。"""
    edge_cnt = grid7[0]
    w_p20 = grid7[1]
    drag_w = grid7[3]
    drag_dir = grid7[4]
    aniso = grid7[5]
    contrast = grid7[6]

    cf = contrast_factor_np(contrast)
    log_sharp = math.log(WIDTH_SHARP_PX)
    log_vis = math.log(WIDTH_VIS_PX)

    # 1) 产品锐度图 + 未截断连续细锐度图
    sharp = np.zeros((32, 32), dtype=np.float32)
    acuity = np.zeros((32, 32), dtype=np.float32)
    fin_w = np.isfinite(w_p20) & (w_p20 > 0.0)
    if np.any(fin_w):
        t = np.clip((log_vis - np.log(w_p20[fin_w])) / (log_vis - log_sharp), 0.0, 1.0)
        sharp[fin_w] = t * cf[fin_w]
        acuity[fin_w] = np.clip(
            (math.log(12.0) - np.log(np.clip(w_p20[fin_w], 0.8, 12.0))) / (math.log(12.0) - math.log(0.8)),
            0.0,
            1.0,
        )

    valid_edge = np.where(np.isfinite(edge_cnt) & (edge_cnt > 0), np.log1p(np.clip(edge_cnt, 0.0, 5000.0)) / math.log1p(5000.0), 0.0).astype(np.float32)

    # 2) 抖动掩膜与 5x5 局部 2θ 圆形均值一致性 R_local
    min_w_px = diag * DRAG_R_MIN_DISPLAY if diag > 0 else 0.0
    mask = (
        np.isfinite(drag_w)
        & np.isfinite(drag_dir)
        & (drag_w >= min_w_px)
        & np.isfinite(aniso)
        & (aniso >= ANISOTROPY_MIN)
        & (cf > 0.0)
    )
    cos2 = np.where(mask, np.cos(2.0 * np.nan_to_num(drag_dir, nan=0.0)), 0.0).astype(np.float32)
    sin2 = np.where(mask, np.sin(2.0 * np.nan_to_num(drag_dir, nan=0.0)), 0.0).astype(np.float32)
    m_f = mask.astype(np.float32)

    # 5x5 box sum (无填充裁剪边界，严格等价 CvHeatmap.BuildShakeField 双循环)
    pad = LOCAL_RADIUS
    k = 2 * pad + 1

    def box5(arr: np.ndarray) -> np.ndarray:
        p = np.pad(arr, pad, mode="constant", constant_values=0.0)
        cs = np.pad(p, ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
        return cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]

    cnt_nb = box5(m_f)
    sum_c = box5(cos2)
    sum_s = box5(sin2)
    r_local = np.where(cnt_nb >= LOCAL_MIN_SAMPLES, np.clip(np.hypot(sum_c, sum_s) / np.maximum(cnt_nb, 1.0), 0.0, 1.0), np.nan).astype(np.float32)

    # 3) 加权刚体运动拟合 FitRigidMotion
    drag_r = np.where(np.isfinite(drag_w) & (diag > 0), drag_w / max(diag, 1.0), 0.0).astype(np.float32)
    wgt_grid = np.where(mask, trapezoid_weight_np(drag_r) * cf, 0.0).astype(np.float64)
    ys, xs = np.nonzero(wgt_grid > 0.0)
    sample_count = len(xs)
    mask_ratio = sample_count / 1024.0

    if sample_count >= 6 and diag > 0:
        px = xs.astype(np.float64) - 15.5
        py = ys.astype(np.float64) - 15.5
        d_sel = drag_dir[ys, xs].astype(np.float64)
        w_px_sel = drag_w[ys, xs].astype(np.float64)
        vx = w_px_sel * np.cos(d_sel)
        vy = w_px_sel * np.sin(d_sel)
        w_sel = wgt_grid[ys, xs]

        rl_sel = r_local[ys, xs]
        rl_fin = rl_sel[np.isfinite(rl_sel)]
        if len(rl_fin) > 0:
            rl_sorted = np.sort(rl_fin)
            r_local_p10 = float(rl_sorted[min(int(len(rl_sorted) * 0.10), len(rl_sorted) - 1)])
        else:
            r_local_p10 = 0.0

        def solve_wls(vx_cur: np.ndarray, vy_cur: np.ndarray) -> tuple[float, float, float]:
            wsum_l = float(np.sum(w_sel))
            if wsum_l <= 1e-9:
                return 0.0, 0.0, 0.0
            mx = float(np.sum(w_sel * px)) / wsum_l
            my = float(np.sum(w_sel * py)) / wsum_l
            mvx = float(np.sum(w_sel * vx_cur)) / wsum_l
            mvy = float(np.sum(w_sel * vy_cur)) / wsum_l
            dx_l = px - mx
            dy_l = py - my
            num = float(np.sum(w_sel * (dx_l * (vy_cur - mvy) - dy_l * (vx_cur - mvx))))
            den = float(np.sum(w_sel * (dx_l * dx_l + dy_l * dy_l)))
            om = num / den if den > 1e-6 else 0.0
            return mvx + om * my, mvy - om * mx, om

        for _ in range(3):
            tx, ty, omega = solve_wls(vx, vy)
            dot = (tx - omega * py) * vx + (ty + omega * px) * vy
            flip = dot < 0.0
            if not np.any(flip):
                break
            vx = np.where(flip, -vx, vx)
            vy = np.where(flip, -vy, vy)

        tx, ty, omega = solve_wls(vx, vy)
        wsum = float(np.sum(w_sel))
        rx = vx - (tx - omega * py)
        ry = vy - (ty + omega * px)
        rms = math.sqrt(float(np.sum(w_sel * (rx * rx + ry * ry))) / (2.0 * max(wsum, 1e-9)))
        tm = math.hypot(tx, ty)
        th_2 = 2.0 * np.arctan2(vy, vx)
        r_global = min(1.0, math.hypot(float(np.sum(w_sel * np.cos(th_2))), float(np.sum(w_sel * np.sin(th_2)))) / max(wsum, 1e-9))
        # px, py 以 32x32 格为单位，半对角线格距为 0.5 * hypot(32, 32) = 22.6274 格，乘 |omega| 即边缘旋转位移像素
        omega_px = abs(omega) * (0.5 * math.hypot(32.0, 32.0))
        motion_scale = max(math.hypot(tm, omega_px), 1e-3)
        resid_ratio = min(5.0, rms / motion_scale)
        translate_r_mm = (tm / diag) * 1000.0
        omega_r_mm = (omega_px / diag) * 1000.0
        weight_log = math.log1p(wsum)
    else:
        weight_log, translate_r_mm, omega_r_mm, r_global, r_local_p10, resid_ratio = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    spatial_planes = np.stack(
        [
            sharp,
            acuity,
            valid_edge,
            np.clip(drag_r / DRAG_R_MAX_VALID, 0.0, 1.5),
            np.nan_to_num(r_local, nan=0.0),
            np.where(np.isfinite(aniso), np.clip(aniso, 0.0, 1.0), 0.0).astype(np.float32),
            cf,
        ],
        axis=0,
    )

    fin_frac = float(np.mean(fin_w))
    sharp_mean = float(np.mean(sharp))
    sharp_p90 = float(np.percentile(sharp, 90))
    acuity_p90 = float(np.percentile(acuity, 90))
    cf_mean = float(np.mean(cf))
    rigid_vec = np.array(
        [
            fin_frac,
            sharp_mean,
            sharp_p90,
            acuity_p90,
            cf_mean,
            mask_ratio,
            weight_log,
            translate_r_mm,
            omega_r_mm,
            r_global,
            r_local_p10,
            resid_ratio,
        ],
        dtype=np.float32,
    )
    return spatial_planes, rigid_vec


def load_or_pack_cv(cv_cache: Path, fingerprints: list[str], orig_shapes: np.ndarray, packed_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """核验 display-plane-v3 CV 缓存并打包为紧凑数组（如已打包且身份一致则直接复用）。"""
    identity = json.loads((cv_cache / "identity.json").read_text(encoding="utf-8"))
    complete = json.loads((cv_cache / "complete.json").read_text(encoding="utf-8"))
    if identity["decode_version"] != "display-plane-v3" or complete["completed"] < len(fingerprints):
        raise ValueError("CV 缓存版本不符或尚未完成全部提取")
    id_hash = digest(cv_cache / "identity.json")
    fp_hash = hashlib.sha256("\n".join(fingerprints).encode("utf-8")).hexdigest()

    if packed_path.exists():
        with np.load(packed_path, allow_pickle=False) as arc:
            if str(arc["identity_sha256"]) == id_hash and str(arc["fp_sha256"]) == fp_hash:
                return arc["spatial_planes"].astype(np.float32), arc["rigid_features"].astype(np.float32)

    n = len(fingerprints)
    spatial_all = np.empty((n, 7, 32, 32), dtype=np.float16)
    rigid_all = np.empty((n, len(RIGID_FEATURE_NAMES)), dtype=np.float32)
    started = time.monotonic()
    for idx, fp in enumerate(fingerprints):
        raw = np.fromfile(cv_cache / f"{fp}.cv.bin", dtype="<f4").reshape(7, 32, 32)
        h, w = int(orig_shapes[idx, 0]), int(orig_shapes[idx, 1])
        sp, rv = process_single_cv_grid(raw, math.hypot(w, h))
        spatial_all[idx] = sp.astype(np.float16)
        rigid_all[idx] = rv
        if (idx + 1) % 2000 == 0 or idx + 1 == n:
            print(f"  packed CV [{idx + 1}/{n}] {time.monotonic() - started:.1f}s", flush=True)

    packed_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        packed_path,
        spatial_planes=spatial_all,
        rigid_features=rigid_all,
        identity_sha256=np.array(id_hash),
        fp_sha256=np.array(fp_hash),
    )
    return spatial_all.astype(np.float32), rigid_all


def build_padded_native_tensors(
    foundation_dir: Path, spatial_cv32: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """将可变原生网格 (Hp,Wp) 的 DINO patch、对齐的 [7,Hp,Wp] CV 通道与真实归一化坐标打包为带掩码张量。"""
    shapes = np.load(foundation_dir / "grid_shapes.i16.npy")
    offsets = np.load(foundation_dir / "grid_offsets.i64.npy")
    patches_mm = np.load(foundation_dir / "patches.f16.npy", mmap_mode="r")
    n = len(shapes)
    t_max = int((shapes[:, 0].astype(np.int32) * shapes[:, 1].astype(np.int32)).max())

    tokens_pad = np.zeros((n, t_max, 384), dtype=np.float16)
    cv_pad = np.zeros((n, t_max, 7), dtype=np.float16)
    coords_pad = np.zeros((n, t_max, 3), dtype=np.float16)  # (y_center, x_center, r_center)
    cv_shuffled_pad = np.zeros((n, t_max, 7), dtype=np.float16)
    valid_mask = np.zeros((n, t_max), dtype=bool)

    by_shape: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (hp, wp) in enumerate(shapes.tolist()):
        by_shape[(int(hp), int(wp))].append(idx)

    cv32_t = torch.from_numpy(spatial_cv32)
    for (hp, wp), rows in by_shape.items():
        ntok = hp * wp
        rows_arr = np.array(rows, dtype=np.int64)
        # 在 [0,1]×[0,1] 空间双线性对齐重采样 CV [7,32,32] -> [7,Hp,Wp]
        resampled = F.interpolate(cv32_t[rows_arr], size=(hp, wp), mode="bilinear", align_corners=False)
        resampled_flat = resampled.permute(0, 2, 3, 1).reshape(len(rows), ntok, 7).half().numpy()

        ys = ((np.arange(hp, dtype=np.float32) + 0.5) / hp) - 0.5
        xs = ((np.arange(wp, dtype=np.float32) + 0.5) / wp) - 0.5
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        rr = np.hypot(yy, xx)
        coord = np.stack([yy.ravel(), xx.ravel(), rr.ravel()], axis=-1).astype(np.float16)

        for slot, r_idx in enumerate(rows):
            s, e = int(offsets[r_idx]), int(offsets[r_idx + 1])
            tok = patches_mm[s:e]
            tokens_pad[r_idx, :ntok] = tok
            cv_pad[r_idx, :ntok] = resampled_flat[slot]
            perm = np.random.default_rng([SHUFFLE_SEED, r_idx]).permutation(ntok)
            cv_shuffled_pad[r_idx, :ntok] = resampled_flat[slot][perm]
            coords_pad[r_idx, :ntok] = coord
            valid_mask[r_idx, :ntok] = True

    return (
        torch.from_numpy(tokens_pad),
        torch.from_numpy(cv_pad),
        torch.from_numpy(cv_shuffled_pad),
        torch.from_numpy(coords_pad),
        torch.from_numpy(valid_mask),
    )


class GradientReversal(torch.autograd.Function):
    """梯度反转算子：前向恒等，反向乘 -alpha，抑制语义角色瓶颈记忆具体训练事件。"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


class ContentAwareTechNet(nn.Module):
    """内容感知技术门控网：窄维跨场不变语义角色瓶颈 → 主体焦点注意力聚合区域 CV + 场景条件化姿态/直线几何。"""

    def __init__(self, scalar_dim: int, num_events: int, spatial: bool = True):
        super().__init__()
        self.spatial = spatial
        if spatial:
            self.role_proj = nn.Linear(384, ROLE_DIM, bias=False)
            self.focus_attn = nn.Sequential(
                nn.Linear(ROLE_DIM + 4, HIDDEN),
                nn.GELU(),
                nn.Linear(HIDDEN, 2),  # 通道 0: 主体应清晰焦点权重；通道 1: 背景参照权重
            )
            self.event_head = nn.Sequential(
                nn.Linear(ROLE_DIM, HIDDEN),
                nn.GELU(),
                nn.Linear(HIDDEN, num_events),
            )
            # 空间聚合出的物理对比量：主体加权 CV(7) + 背景加权 CV(7) + 主体-背景差(7) + 主体峰值锐度(2) = 23 维
            in_dim = scalar_dim + 23 + ROLE_DIM
        else:
            in_dim = scalar_dim

        self.scorer = nn.Sequential(
            nn.Linear(in_dim, HIDDEN * 2),
            nn.LayerNorm(HIDDEN * 2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(HIDDEN * 2, HIDDEN),
            nn.GELU(),
            nn.Linear(HIDDEN, 1),
        )

    def forward(
        self,
        scalars: torch.Tensor,
        tokens: torch.Tensor | None = None,
        cv_map: torch.Tensor | None = None,
        coords: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        grl_alpha: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.spatial:
            return self.scorer(scalars).squeeze(-1), None

        t_f = tokens.float()
        t_unit = t_f / t_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        roles = F.normalize(self.role_proj(t_unit), dim=-1)

        mask_f = mask.float()
        denom = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_tok = (t_unit * mask_f.unsqueeze(-1)).sum(dim=1, keepdim=True) / denom.unsqueeze(-1)
        mean_tok = F.normalize(mean_tok, dim=-1)
        rarity = 1.0 - (t_unit * mean_tok).sum(dim=-1, keepdim=True)

        attn_in = torch.cat([roles, coords.float(), rarity], dim=-1)
        logits = self.focus_attn(attn_in).masked_fill(~mask.unsqueeze(-1), -1e4)
        weights = torch.softmax(logits, dim=1)
        w_subj = weights[:, :, 0:1]
        w_bg = weights[:, :, 1:2]

        cv_f = cv_map.float()
        subj_cv = (w_subj * cv_f).sum(dim=1)
        bg_cv = (w_bg * cv_f).sum(dim=1)
        diff_cv = subj_cv - bg_cv

        # 主体焦点区域内的软高分位锐度（区分局部清晰小主体与全图糊）
        sharp_tok = cv_f[:, :, 0]
        acuity_tok = cv_f[:, :, 1]
        subj_gate = (w_subj.squeeze(-1) * denom).clamp(0.0, 5.0)
        peak_sharp = ((sharp_tok * subj_gate).masked_fill(~mask, -1e4)).amax(dim=1, keepdim=True)
        peak_acuity = ((acuity_tok * subj_gate).masked_fill(~mask, -1e4)).amax(dim=1, keepdim=True)

        role_mean = F.normalize((roles * mask_f.unsqueeze(-1)).sum(dim=1) / denom, dim=-1)
        ev_logits = None
        if grl_alpha > 0.0 and self.training:
            ev_logits = self.event_head(GradientReversal.apply(role_mean, grl_alpha))

        joint_in = torch.cat([scalars, subj_cv, bg_cv, diff_cv, peak_sharp, peak_acuity, role_mean], dim=-1)
        return self.scorer(joint_in).squeeze(-1), ev_logits


def audit_and_classify_pairs(
    left: np.ndarray,
    right: np.ndarray,
    cosine: np.ndarray,
    tiers: np.ndarray,
    rigid_feats: np.ndarray,
    geom_feats: np.ndarray,
) -> dict:
    """对同段相似对进行成因分层统计，识别物理等价连拍对与 0★ 技术对比对。"""
    # 关键物理指标差：sharp_p90(idx 2), acuity_p90(idx 3), 定向一致刚体抖动量 r_global * hypot(translate_r, omega_r)
    d_sharp = np.abs(rigid_feats[left, 2] - rigid_feats[right, 2])
    d_acuity = np.abs(rigid_feats[left, 3] - rigid_feats[right, 3])
    eff_shake = rigid_feats[:, 9] * np.hypot(rigid_feats[:, 7], rigid_feats[:, 8])
    d_shake = np.abs(eff_shake[left] - eff_shake[right])
    has_both_acc = (geom_feats[left, 4] > 0.5) & (geom_feats[right, 4] > 0.5)
    d_tilt = np.where(
        has_both_acc,
        np.abs(geom_feats[left, 6] - geom_feats[right, 6]),
        np.abs(geom_feats[left, 12] - geom_feats[right, 12]),
    )

    involves_zero = (tiers[left] == 0) | (tiers[right] == 0)
    cross_tier = tiers[left] != tiers[right]
    zero_vs_pos = involves_zero & cross_tier

    # 像素与姿态高度一致的近全等连拍判据：cos >= 0.98 且锐度/细锐度/定向抖动/水平差均落在微噪声带内
    phys_equivalent = (
        (cosine >= 0.98)
        & (d_sharp <= 0.04)
        & (d_acuity <= 0.035)
        & (d_shake <= 0.15)
        & (d_tilt <= 0.50)
    )
    clear_tech_delta = (d_sharp >= 0.08) | (d_acuity >= 0.06) | (d_shake >= 0.35) | (d_tilt >= 1.2)

    z_98 = zero_vs_pos & (cosine >= 0.98)
    z_95 = zero_vs_pos & (cosine >= 0.95)
    summary = {
        "total_similar_edges_088": int(len(left)),
        "cross_tier_088": int(cross_tier.sum()),
        "zero_vs_pos_088": int(zero_vs_pos.sum()),
        "aesthetic_1to3_088": int((cross_tier & ~involves_zero).sum()),
        "cos098_zero_vs_pos": {
            "pairs": int(z_98.sum()),
            "phys_equivalent_tie_fraction": float(phys_equivalent[z_98].mean()) if z_98.any() else 0.0,
            "clear_tech_delta_fraction": float(clear_tech_delta[z_98].mean()) if z_98.any() else 0.0,
        },
        "cos095_zero_vs_pos": {
            "pairs": int(z_95.sum()),
            "phys_equivalent_tie_fraction": float(phys_equivalent[z_95].mean()) if z_95.any() else 0.0,
            "clear_tech_delta_fraction": float(clear_tech_delta[z_95].mean()) if z_95.any() else 0.0,
        },
    }
    return {
        "summary": summary,
        "zero_vs_pos": zero_vs_pos,
        "phys_equivalent": phys_equivalent,
        "clear_tech_delta": clear_tech_delta,
    }


class TechPairSampler:
    """事件等权的 0★ vs ≥1★ 技术对比抽样器 + 物理近全等连拍对抽样器。"""

    def __init__(
        self,
        left: np.ndarray,
        right: np.ndarray,
        cosine: np.ndarray,
        tiers: np.ndarray,
        event_of: np.ndarray,
        phys_eq: np.ndarray,
        clear_tech: np.ndarray,
        fit_events: list[str],
    ):
        allowed = np.isin(event_of[left], fit_events) & (event_of[left] == event_of[right])
        zvp = allowed & (tiers[left] != tiers[right]) & ((tiers[left] == 0) | (tiers[right] == 0)) & (~phys_eq)

        pos_idx = np.where(tiers[left[zvp]] > tiers[right[zvp]], left[zvp], right[zvp])
        neg_idx = np.where(tiers[left[zvp]] > tiers[right[zvp]], right[zvp], left[zvp])
        cos_z = cosine[zvp]
        ct_z = clear_tech[zvp]
        ev_z = event_of[pos_idx]

        # 近重且存在真实物理差异的对权重更高，事件间总权重严格均衡
        raw_w = np.where(cos_z >= 0.94, np.where(ct_z, 2.5, 1.4), 0.7)
        ev_weights = np.zeros_like(raw_w, dtype=np.float64)
        for ev in fit_events:
            m = ev_z == ev
            if np.any(m):
                ev_weights[m] = raw_w[m] / np.sum(raw_w[m])
        ev_weights /= ev_weights.sum()
        self.pos = pos_idx
        self.neg = neg_idx
        self.probs = ev_weights

        # 平局正则池：拟合事件内所有 cos>=0.98 且物理近全等的对（不论同星或 0v1 随机淘汰）
        tie_mask = allowed & phys_eq
        self.tie_a = left[tie_mask]
        self.tie_b = right[tie_mask]

    def sample_contrast(self, rng: np.random.Generator, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        pick = rng.choice(len(self.pos), size=batch_size, replace=True, p=self.probs)
        return self.pos[pick], self.neg[pick]

    def sample_ties(self, rng: np.random.Generator, batch_size: int) -> tuple[np.ndarray, np.ndarray] | None:
        if len(self.tie_a) == 0:
            return None
        pick = rng.choice(len(self.tie_a), size=min(batch_size // 2, len(self.tie_a)), replace=True)
        return self.tie_a[pick], self.tie_b[pick]


def macro_and_ci(correct: np.ndarray, events: np.ndarray) -> dict:
    """计算逐对正确列的事件宏平均与合并均值。"""
    if len(correct) == 0:
        return {"pairs": 0, "pooled": float("nan"), "event_macro": float("nan"), "by_event": {}}
    by_ev = {ev: float(correct[events == ev].mean()) for ev in sorted(set(events.tolist()))}
    return {
        "pairs": int(len(correct)),
        "events": len(by_ev),
        "pooled": float(correct.mean()),
        "event_macro": float(np.mean(list(by_ev.values()))),
        "by_event": by_ev,
    }


def paired_event_diff(cand: dict, ref: dict) -> dict:
    """计算两个结果字典在共同事件上的宏平均差及 10000 次事件级 bootstrap 95% 区间。"""
    evs = sorted(set(cand["by_event"]) & set(ref["by_event"]))
    diffs = np.array([cand["by_event"][e] - ref["by_event"][e] for e in evs], dtype=np.float64)
    samples = np.random.default_rng(BOOTSTRAP_SEED).choice(diffs, size=(10000, len(diffs))).mean(axis=1)
    return {
        "mean": float(diffs.mean()),
        "event_bootstrap95": np.quantile(samples, (0.025, 0.975)).tolist(),
        "positive_events": int((diffs > 0).sum()),
        "events": len(evs),
    }


def score_margin_correct(scores: np.ndarray, winner: np.ndarray, loser: np.ndarray) -> np.ndarray:
    """胜者分高于败者记 1.0，相等记 0.5。"""
    diff = scores[winner] - scores[loser]
    return np.where(diff == 0.0, 0.5, (diff > 0.0).astype(np.float64))


def main() -> int:
    """执行迭代 1 成因分层审计、四臂三折三种子训练与预登记闸门评估。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv-cache", type=Path, default=CACHE_ROOT / "cv-display-plane-v3-train-20261125")
    parser.add_argument(
        "--foundation", type=Path, default=CACHE_ROOT / "native-foundation-v1-train-20261125"
    )
    parser.add_argument("--dataset", type=Path, default=ANNOTATION_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    inputs = argparse.Namespace(
        photos=AUDIT_PIPELINE_ROOT / "m3_pairs_v2_20260924b/photos.csv",
        split_json=ROOT / "data/split-v2-20260924.json",
        features=TRAIN_PIPELINE_ROOT / "recovery_work/corrected_features.npz",
        local=TRAIN_PIPELINE_ROOT / "recovery_work/rescored_lora_v2/scores.csv",
        global_scores=TRAIN_PIPELINE_ROOT / "recovery_work/corrected_rank/clip_scores.csv",
    )
    metadata, fingerprints_all, features, _ = rb.load_inputs(inputs)
    tiers_all = np.array([min(int(metadata[fp]["rating_raw"]), 3) for fp in fingerprints_all])
    event_all = np.array([metadata[fp]["event"] for fp in fingerprints_all])
    split_all = np.array([metadata[fp]["split"] for fp in fingerprints_all])
    seg_all = np.array([metadata[fp]["event"] + "|" + metadata[fp]["seg_id"] for fp in fingerprints_all])

    train_mask = split_all == "train"
    train_global_idx = np.flatnonzero(train_mask)
    train_events = sorted(
        set(event_all[train_global_idx].tolist()),
        key=lambda ev: hashlib.sha256(("20260926:" + ev).encode()).hexdigest(),
    )

    # 对齐 foundation 行顺序与 train_global_idx
    found_fps = json.loads((args.foundation / "fingerprints.json").read_text(encoding="utf-8"))
    found_row_of = {fp: idx for idx, fp in enumerate(found_fps)}
    order_in_found = np.array([found_row_of[fingerprints_all[g]] for g in train_global_idx], dtype=np.int64)
    train_fps = [fingerprints_all[g] for g in train_global_idx]

    orig_shapes_found = np.load(args.foundation / "orig_shapes.i32.npy")
    geom_found = np.load(args.foundation / "geom_attitude.f32.npy")

    args.out.mkdir(parents=True, exist_ok=True)
    spatial_cv32_found, rigid_found = load_or_pack_cv(
        args.cv_cache, found_fps, orig_shapes_found, args.out / "packed_cv_train.npz"
    )
    print("Building padded native-aspect tensors on CPU & transferring to GPU...", flush=True)
    tok_f, cv_f, cv_shuf_f, coord_f, mask_f = build_padded_native_tensors(args.foundation, spatial_cv32_found)

    # 按 train_global_idx 顺序重排全部张量 (N_train = 12894)
    tokens_gpu = tok_f[order_in_found].cuda()
    cv_gpu = cv_f[order_in_found].cuda()
    cv_shuf_gpu = cv_shuf_f[order_in_found].cuda()
    coords_gpu = coord_f[order_in_found].cuda()
    mask_gpu = mask_f[order_in_found].cuda()

    rigid_tr = rigid_found[order_in_found]
    geom_tr = geom_found[order_in_found]
    scalars_raw = np.concatenate([rigid_tr, geom_tr], axis=1)

    tiers_tr = tiers_all[train_global_idx]
    event_tr = event_all[train_global_idx]
    seg_tr = seg_all[train_global_idx]
    dino_tr = (features["dino"][train_global_idx] / np.sqrt(384.0)).astype(np.float32)

    # 复现正式单图四档基线 OOF
    base_probs_all = baseline_oof(features, tiers_all, event_all, train_events)
    base_probs_tr = base_probs_all[train_global_idx]
    base_p_ge1 = base_probs_tr[:, 1:].sum(axis=1)
    base_exp_tier = (base_probs_tr * np.arange(4)[None, :]).sum(axis=1)

    # 挖掘同段 cos>=0.88 边并做物理成因分层审计（注意：此处传入 0..N_train-1 局部下标）
    local_indices = np.arange(len(train_global_idx))
    left, right, cosine = similar_edges(segments_of(local_indices, seg_tr), dino_tr)
    strata = audit_and_classify_pairs(left, right, cosine, tiers_tr, rigid_tr, geom_tr)
    print("Supervision stratification summary:", json.dumps(strata["summary"], ensure_ascii=False), flush=True)

    # 训练四臂 × 三折 × 三种子
    folds = [train_events[fold::3] for fold in range(3)]
    arms = ("tech_full", "tech_no_tie", "phys_global", "tech_shuffle_cv")
    oof_scores = {arm: np.zeros((len(SEEDS), len(train_global_idx)), dtype=np.float32) for arm in arms}
    inner_oof_scores = {arm: [None, None, None] for arm in arms}

    started = time.monotonic()
    for fold_id, held_events in enumerate(folds):
        fit_events = [e for e in train_events if e not in held_events]
        fit_mask = np.isin(event_tr, fit_events)
        held_rows = np.flatnonzero(np.isin(event_tr, held_events))
        fit_ev_to_id = {e: i for i, e in enumerate(fit_events)}
        ev_targets_all = torch.tensor(
            [fit_ev_to_id.get(e, 0) for e in event_tr.tolist()], device="cuda", dtype=torch.long
        )

        # 标量特征只在拟合事件内标准化
        mu = scalars_raw[fit_mask].mean(axis=0, keepdims=True)
        sd = np.maximum(scalars_raw[fit_mask].std(axis=0, keepdims=True), 1e-5)
        scalars_gpu = torch.from_numpy(((scalars_raw - mu) / sd).astype(np.float32)).cuda()

        sampler = TechPairSampler(
            left, right, cosine, tiers_tr, event_tr, strata["phys_equivalent"], strata["clear_tech_delta"], fit_events
        )

        for arm in arms:
            is_spatial = arm != "phys_global"
            use_ties = arm != "tech_no_tie"
            cur_cv = cv_shuf_gpu if arm == "tech_shuffle_cv" else cv_gpu

            for s_slot, seed in enumerate(SEEDS):
                torch.manual_seed(1000 * fold_id + seed)
                rng = np.random.default_rng(1000 * fold_id + seed)
                net = ContentAwareTechNet(scalars_raw.shape[1], len(fit_events), spatial=is_spatial).cuda()
                opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
                sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1.0, (st + 1) / WARMUP))

                net.train()
                for step in range(STEPS):
                    pos_i, neg_i = sampler.sample_contrast(rng, BATCH)
                    pos_t = torch.as_tensor(pos_i, device="cuda", dtype=torch.long)
                    neg_t = torch.as_tensor(neg_i, device="cuda", dtype=torch.long)
                    pair_idx = torch.cat([pos_t, neg_t], dim=0)

                    grl_a = GRL_WEIGHT * min(1.0, step / max(STEPS * 0.5, 1.0)) if is_spatial else 0.0
                    scores_b, ev_logits = net(
                        scalars_gpu[pair_idx],
                        tokens_gpu[pair_idx] if is_spatial else None,
                        cur_cv[pair_idx] if is_spatial else None,
                        coords_gpu[pair_idx] if is_spatial else None,
                        mask_gpu[pair_idx] if is_spatial else None,
                        grl_alpha=grl_a,
                    )
                    s_pos, s_neg = scores_b[: len(pos_t)], scores_b[len(pos_t) :]
                    loss = F.softplus(-(s_pos - s_neg)).mean()

                    if ev_logits is not None:
                        loss = loss + F.cross_entropy(ev_logits, ev_targets_all[pair_idx])

                    if use_ties:
                        ties = sampler.sample_ties(rng, BATCH)
                        if ties is not None:
                            ta = torch.as_tensor(ties[0], device="cuda", dtype=torch.long)
                            tb = torch.as_tensor(ties[1], device="cuda", dtype=torch.long)
                            t_idx = torch.cat([ta, tb], dim=0)
                            t_sc, _ = net(
                                scalars_gpu[t_idx],
                                tokens_gpu[t_idx] if is_spatial else None,
                                cur_cv[t_idx] if is_spatial else None,
                                coords_gpu[t_idx] if is_spatial else None,
                                mask_gpu[t_idx] if is_spatial else None,
                                grl_alpha=0.0,
                            )
                            loss = loss + TIE_WEIGHT * F.smooth_l1_loss(t_sc[: len(ta)], t_sc[len(ta) :])

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()

                net.eval()
                with torch.no_grad():
                    preds = np.empty(len(held_rows), dtype=np.float32)
                    for start in range(0, len(held_rows), 256):
                        sl = held_rows[start : start + 256]
                        sl_t = torch.as_tensor(sl, device="cuda", dtype=torch.long)
                        out_s, _ = net(
                            scalars_gpu[sl_t],
                            tokens_gpu[sl_t] if is_spatial else None,
                            cur_cv[sl_t] if is_spatial else None,
                            coords_gpu[sl_t] if is_spatial else None,
                            mask_gpu[sl_t] if is_spatial else None,
                            grl_alpha=0.0,
                        )
                        preds[start : start + 256] = out_s.cpu().numpy()
                    oof_scores[arm][s_slot, held_rows] = preds

        print(f"  finished fold {fold_id + 1}/3 in {time.monotonic() - started:.1f}s", flush=True)

    mean_oof = {arm: oof_scores[arm].mean(axis=0) for arm in arms}
    # 亦提供事件内标准化版 z-score 用于跨事件池化与融合
    z_oof = {}
    for arm, sc in mean_oof.items():
        z = np.empty_like(sc)
        for ev in train_events:
            m = event_tr == ev
            z[m] = (sc[m] - sc[m].mean()) / max(float(sc[m].std()), 1e-5)
        z_oof[arm] = z

    # ==================== 客观留出集判读 ====================
    # 1. Golden 盲评集（只读 train 事件）
    local_pos_of_fp = {fp: idx for idx, fp in enumerate(train_fps)}
    golden_rows = pair_rows(read_groups(args.dataset), local_pos_of_fp, event_tr, set(train_events))
    g_win = np.array([r["winner"] for r in golden_rows], dtype=np.int64)
    g_los = np.array([r["loser"] for r in golden_rows], dtype=np.int64)
    g_gap = np.array([r["gap"] for r in golden_rows], dtype=np.int64)
    g_ev = np.array([r["event"] for r in golden_rows])

    # 读取 golden 盲评是否含 0★ 对
    groups_raw = read_groups(args.dataset)
    star_lookup = {}
    for gid, members in groups_raw.items():
        for fp, u_star, _ in members:
            star_lookup[(gid, fp)] = u_star
    g_has_zero = np.array(
        [
            min(star_lookup[(r["group"], train_fps[r["winner"]])], star_lookup[(r["group"], train_fps[r["loser"]])]) == 0
            for r in golden_rows
        ],
        dtype=bool,
    )

    # 2. 同段原星 0★ vs ≥1★ 跨档对（未筛除任何 tie，完整客观测试）
    zvp_all = (tiers_tr[left] != tiers_tr[right]) & ((tiers_tr[left] == 0) | (tiers_tr[right] == 0))
    w_088 = np.where(tiers_tr[left[zvp_all]] > tiers_tr[right[zvp_all]], left[zvp_all], right[zvp_all])
    l_088 = np.where(tiers_tr[left[zvp_all]] > tiers_tr[right[zvp_all]], right[zvp_all], left[zvp_all])
    c_088 = cosine[zvp_all]
    ev_088 = event_tr[w_088]
    m_095 = c_088 >= 0.95

    # 另附诊断：排除物理全等随机连拍后的清晰技术差异子集（仅供解释机制，不作过闸自证）
    clear_095 = m_095 & strata["clear_tech_delta"][zvp_all]

    candidates_eval = {
        "baseline_joint_pge1": base_p_ge1,
        "baseline_joint_exp": base_exp_tier,
        **mean_oof,
    }

    eval_table = {}
    for name, sc in candidates_eval.items():
        eval_table[name] = {
            "golden_all": macro_and_ci(score_margin_correct(sc, g_win, g_los), g_ev),
            "golden_gap_ge3": macro_and_ci(score_margin_correct(sc, g_win[g_gap >= 3], g_los[g_gap >= 3]), g_ev[g_gap >= 3]),
            "golden_has_zero": macro_and_ci(score_margin_correct(sc, g_win[g_has_zero], g_los[g_has_zero]), g_ev[g_has_zero]),
            "golden_gap_1": macro_and_ci(score_margin_correct(sc, g_win[g_gap == 1], g_los[g_gap == 1]), g_ev[g_gap == 1]),
            "seg_0vpos_cos095": macro_and_ci(score_margin_correct(sc, w_088[m_095], l_088[m_095]), ev_088[m_095]),
            "seg_0vpos_cos088": macro_and_ci(score_margin_correct(sc, w_088, l_088), ev_088),
            "diag_clear_tech_cos095": macro_and_ci(
                score_margin_correct(sc, w_088[clear_095], l_088[clear_095]), ev_088[clear_095]
            ),
        }

    comparisons = {
        "golden_gap_ge3": {
            "tech_full_vs_baseline": paired_event_diff(
                eval_table["tech_full"]["golden_gap_ge3"], eval_table["baseline_joint_exp"]["golden_gap_ge3"]
            ),
            "tech_full_vs_phys_global": paired_event_diff(
                eval_table["tech_full"]["golden_gap_ge3"], eval_table["phys_global"]["golden_gap_ge3"]
            ),
            "tech_full_vs_shuffle_cv": paired_event_diff(
                eval_table["tech_full"]["golden_gap_ge3"], eval_table["tech_shuffle_cv"]["golden_gap_ge3"]
            ),
            "tech_full_vs_no_tie": paired_event_diff(
                eval_table["tech_full"]["golden_gap_ge3"], eval_table["tech_no_tie"]["golden_gap_ge3"]
            ),
        },
        "seg_0vpos_cos095": {
            "tech_full_vs_baseline": paired_event_diff(
                eval_table["tech_full"]["seg_0vpos_cos095"], eval_table["baseline_joint_pge1"]["seg_0vpos_cos095"]
            ),
            "tech_full_vs_phys_global": paired_event_diff(
                eval_table["tech_full"]["seg_0vpos_cos095"], eval_table["phys_global"]["seg_0vpos_cos095"]
            ),
            "tech_full_vs_shuffle_cv": paired_event_diff(
                eval_table["tech_full"]["seg_0vpos_cos095"], eval_table["tech_shuffle_cv"]["seg_0vpos_cos095"]
            ),
            "tech_full_vs_no_tie": paired_event_diff(
                eval_table["tech_full"]["seg_0vpos_cos095"], eval_table["tech_no_tie"]["seg_0vpos_cos095"]
            ),
        },
    }

    # 3. 整场 0→1★ 门控融合检验（只在拟合折按 AP>=1 选门控权重 beta，检验 AP>=1 / AP>=3 / 四档平均召回）
    def eval_full_event_probs(probs4: np.ndarray) -> dict:
        ap1_list, ap3_list, rand1_list, rand3_list, rec4_list = [], [], [], [], []
        by_ev_ap1, by_ev_ap3 = {}, {}
        for ev in train_events:
            m = event_tr == ev
            t_ev = tiers_tr[m]
            p_ev = probs4[m]
            r1 = binary_ranking(t_ev >= 1, p_ev[:, 1:].sum(axis=1))
            r3 = binary_ranking(t_ev >= 3, p_ev[:, 3])
            ap1_list.append(r1["ap"])
            ap3_list.append(r3["ap"])
            rand1_list.append(r1["random_ap"])
            rand3_list.append(r3["random_ap"])
            by_ev_ap1[ev] = r1["ap"]
            by_ev_ap3[ev] = r3["ap"]
            pred_cls = np.argmax(p_ev, axis=1)
            recalls = [float((pred_cls[t_ev == c] == c).mean()) for c in range(4) if np.any(t_ev == c)]
            rec4_list.append(float(np.mean(recalls)))
        return {
            "ap_ge1": float(np.mean(ap1_list)),
            "random_ap_ge1": float(np.mean(rand1_list)),
            "ap_ge3": float(np.mean(ap3_list)),
            "random_ap_ge3": float(np.mean(rand3_list)),
            "balanced_recall_4tier": float(np.mean(rec4_list)),
            "by_event_ap1": by_ev_ap1,
            "by_event_ap3": by_ev_ap3,
        }

    def gate_probabilities(base_p: np.ndarray, z_tech: np.ndarray, beta: float) -> np.ndarray:
        """仅对 0★ vs ≥1★ 边界施加技术门控倾斜：log P(c>=1) += beta * z_tech，保持 ≥1 内部条件比例不变。"""
        log_p = np.log(np.clip(base_p, 1e-8, 1.0)).copy()
        log_p[:, 1:] += beta * z_tech[:, None]
        log_p -= log_p.max(axis=1, keepdims=True)
        ex = np.exp(log_p)
        return ex / ex.sum(axis=1, keepdims=True)

    base_event_metrics = eval_full_event_probs(base_probs_tr)
    fusion_metrics = {}
    betas_grid = (0.0, 0.05, 0.10, 0.15, 0.25, 0.40, 0.60)
    for arm in ("tech_full", "phys_global"):
        fused_p = np.empty_like(base_probs_tr)
        chosen_betas = []
        for held_events in folds:
            fit_evs = [e for e in train_events if e not in held_events]
            best_b, best_ap1 = 0.0, -1.0
            for b in betas_grid:
                cand_p = gate_probabilities(base_probs_tr, z_oof[arm], b)
                ap1_fit = np.mean(
                    [
                        binary_ranking(tiers_tr[event_tr == e] >= 1, cand_p[event_tr == e, 1:].sum(axis=1))["ap"]
                        for e in fit_evs
                    ]
                )
                if ap1_fit > best_ap1:
                    best_ap1, best_b = float(ap1_fit), b
            chosen_betas.append(best_b)
            held_m = np.isin(event_tr, held_events)
            fused_p[held_m] = gate_probabilities(base_probs_tr[held_m], z_oof[arm][held_m], best_b)
        fm = eval_full_event_probs(fused_p)
        fm["chosen_betas"] = chosen_betas
        fm["ap1_diff_vs_base"] = paired_event_diff(
            {"by_event": fm["by_event_ap1"]}, {"by_event": base_event_metrics["by_event_ap1"]}
        )
        fm["ap3_diff_vs_base"] = paired_event_diff(
            {"by_event": fm["by_event_ap3"]}, {"by_event": base_event_metrics["by_event_ap3"]}
        )
        fusion_metrics[arm] = fm

    # 判定预登记闸门
    g_acc = eval_table["tech_full"]["golden_gap_ge3"]["event_macro"]
    g_ci_lo = comparisons["golden_gap_ge3"]["tech_full_vs_baseline"]["event_bootstrap95"][0]
    s95_diff = comparisons["seg_0vpos_cos095"]["tech_full_vs_baseline"]["mean"]
    s95_ci_lo = comparisons["seg_0vpos_cos095"]["tech_full_vs_baseline"]["event_bootstrap95"][0]
    spatial_gain_g = comparisons["golden_gap_ge3"]["tech_full_vs_phys_global"]["event_bootstrap95"][0] > 0
    spatial_gain_s = comparisons["seg_0vpos_cos095"]["tech_full_vs_phys_global"]["event_bootstrap95"][0] > 0

    gate_passed = bool((g_acc >= 0.68) and (g_ci_lo > 0.0) and (s95_diff >= 0.03) and (s95_ci_lo > 0.0))

    np.savez(
        args.out / "oof_tech_scores.npz",
        fingerprints=np.array(train_fps),
        **{f"{arm}_seeds": oof_scores[arm] for arm in arms},
        **{f"{arm}_mean": mean_oof[arm] for arm in arms},
        **{f"{arm}_z": z_oof[arm] for arm in arms},
    )

    report = {
        "experiment": "iter1_tech_factor_20261125",
        "scope": "v2 train 14 events 3-fold OOF only; val/test untouched",
        "gate_passed": gate_passed,
        "spatial_attention_beats_global_statistically": bool(spatial_gain_g or spatial_gain_s),
        "supervision_stratification": strata["summary"],
        "evaluation": eval_table,
        "paired_comparisons": comparisons,
        "full_event_gate_fusion": {
            "baseline_joint": base_event_metrics,
            **fusion_metrics,
        },
        "provenance": {
            "cv_cache_identity_sha256": digest(args.cv_cache / "identity.json"),
            "foundation_identity_sha256": digest(args.foundation / "identity.json"),
            "script_sha256": digest(Path(__file__)),
            "elapsed_seconds": round(time.monotonic() - started, 2),
        },
    }
    write_json(args.out / "report.json", report)

    print("\n=== ITERATION 1 SUMMARY ===", flush=True)
    for k in ("baseline_joint_pge1", "baseline_joint_exp", "phys_global", "tech_shuffle_cv", "tech_no_tie", "tech_full"):
        row = eval_table[k]
        print(
            f"{k:20s} | golden_all={row['golden_all']['event_macro']:.4f} "
            f"| golden_ge3={row['golden_gap_ge3']['event_macro']:.4f} "
            f"| seg0v+_095={row['seg_0vpos_cos095']['event_macro']:.4f} "
            f"| clear_095={row['diag_clear_tech_cos095']['event_macro']:.4f}",
            flush=True,
        )
    print(f"Gate passed: {gate_passed}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
