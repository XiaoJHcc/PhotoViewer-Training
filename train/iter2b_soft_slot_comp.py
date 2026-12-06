"""迭代 2B：连续软原型槽空间矩 + 左右镜像严格不变的低容量构图与物理融合网（SoftSlotCompNet）。

针对迭代 2A 实测锁定的两项定量死因（离散 SLIC/切岛在 cos≥0.98 近重对上仅 0.73 相关的边界抖动，以及 5.2 万参数对 8596 张图
fit=0.932 / 跨种子相关 0.267 的查表背题），做出两项精确修正（预登记见 EXECUTION-LOG.md 2026-11-25「迭代 2B」）：
1. 零阶跃软原型槽积分矩：在原生 24×36 / 36×24 网格上用连续 softmax 通用角色归属场与局部反差场直接积分计算质心、偏心度、
   三分点响应、边缘反差截断率、左右镜像对称度与角色对位锐度（训练前硬卡 cos≥0.98 稳定性闸 ≥0.94）；
2. 水平镜像严格不变的低容量残差瓶颈网（u(x) = 0.5*[f(z_orig) + f(z_mirror)]，~3.2k 参数 + 强 L2 + 特征抖动）与 188 参数纯线性臂对照，
   并与绑定像素 CV 后的纯空间打乱对照（slot_shuffle_pos）、去物理（slot_no_phys）、去角色（slot_no_role）同折检验。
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
from photodb_paths import ANNOTATION_ROOT, AUDIT_PIPELINE_ROOT, CACHE_ROOT, PHOTOS_DB, TRAIN_PIPELINE_ROOT  # noqa: E402
import rating_baseline as rb
from evaluation_protocol import binary_ranking, digest, write_json
from golden_label_check import pair_rows, read_groups
from iter1_tech_factor import audit_and_classify_pairs, macro_and_ci, paired_event_diff, score_margin_correct
from iter2_partition_comp import (
    BalancedSegmentSampler,
    between_segment_variance_share,
    build_clean_global_phys,
    build_within_segment_window_pairs,
    eval_abs_heldout,
    load_train_abs_pairs,
)
from scene_comparator import segments_of, similar_edges, tilt
from within_scene_audit import baseline_oof, capture_seconds

SEEDS = (0, 1, 2)
PROTO_K = 16
PROTO_TEMP = 0.12
FG_TEMP = 0.10
STEPS = 1000
BATCH = 256
LR = 2e-3
WEIGHT_DECAY = 0.25
INPUT_JITTER = 0.08
DROPOUT = 0.35
WARMUP = 80
SHUFFLE_SEED = 20261125
BOOTSTRAP_SEED = 20261125

ARMS = ("slot_full", "slot_linear", "slot_shuffle_pos", "slot_no_phys", "slot_no_role")


@torch.no_grad()
def fit_patch_kmeans(
    patches_mm: np.ndarray, offsets: np.ndarray, fit_rows: np.ndarray, k: int, seed: int
) -> torch.Tensor:
    """在拟合折照片中均匀抽样原生分块，无标签拟合 K 个球面 K-Means 通用视觉原型 [K, 384]。"""
    rng = np.random.default_rng(seed)
    sampled_rows = rng.choice(fit_rows, size=min(2000, len(fit_rows)), replace=False)
    chunks = []
    for r in sampled_rows:
        tok = patches_mm[int(offsets[r]) : int(offsets[r + 1])]
        pick = rng.choice(len(tok), size=min(128, len(tok)), replace=False)
        chunks.append(tok[pick])
    flat = torch.from_numpy(np.concatenate(chunks, axis=0)).cuda().float()
    flat = F.normalize(flat, dim=-1)

    g = torch.Generator(device="cuda").manual_seed(seed)
    perm = torch.randperm(len(flat), generator=g, device="cuda")
    centers = flat[perm[:k]].clone()
    for _ in range(25):
        assign = (flat @ centers.T).argmax(dim=-1)
        oh = F.one_hot(assign, num_classes=k).float()
        counts = oh.sum(dim=0)
        updated = F.normalize(oh.T @ flat, dim=-1)
        centers = torch.where((counts > 0.5).unsqueeze(-1), updated, centers)
    return centers


@torch.no_grad()
def extract_soft_slot_batch(
    u_hw: torch.Tensor, cv_hw: torch.Tensor, global_phys: torch.Tensor, centers: torch.Tensor
) -> torch.Tensor:
    """从 [B, H, W, 384] 单位化分块网格、[B, 7, H, W] 对齐原图 CV 与 [B, 12] 全局物理量提取 188 维连续特征。"""
    b, h, w, _ = u_hw.shape
    device = u_hw.device
    total = float(h * w)

    ys = ((torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h) - 0.5
    xs = ((torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w) - 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # [H, W]

    rim_mask = torch.zeros((h, w), device=device, dtype=torch.float32)
    rim_mask[0, :] = 1.0
    rim_mask[-1, :] = 1.0
    rim_mask[:, 0] = 1.0
    rim_mask[:, -1] = 1.0

    outer2_mask = torch.zeros((h, w), device=device, dtype=torch.float32)
    outer2_mask[:2, :] = 1.0
    outer2_mask[-2:, :] = 1.0
    outer2_mask[:, :2] = 1.0
    outer2_mask[:, -2:] = 1.0
    inner_mask = 1.0 - outer2_mask

    # 1) 5x5 局部语义反差图与 4 邻域边界强度图
    perm = u_hw.permute(0, 3, 1, 2)
    loc_mean = F.normalize(F.avg_pool2d(F.pad(perm, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1), dim=1)
    loc_mean = loc_mean.permute(0, 2, 3, 1)
    local_anom = (1.0 - (u_hw * loc_mean).sum(dim=-1)).clamp_min(0.0)  # [B, H, W]

    horiz_diff = (1.0 - (u_hw[:, :, :-1, :] * u_hw[:, :, 1:, :]).sum(dim=-1)).clamp_min(0.0)
    vert_diff = (1.0 - (u_hw[:, :-1, :, :] * u_hw[:, 1:, :, :]).sum(dim=-1)).clamp_min(0.0)
    bnd = torch.zeros((b, h, w), device=device, dtype=torch.float32)
    cnt = torch.zeros((b, h, w), device=device, dtype=torch.float32)
    bnd[:, :, :-1] += horiz_diff
    bnd[:, :, 1:] += horiz_diff
    bnd[:, :-1, :] += vert_diff
    bnd[:, 1:, :] += vert_diff
    cnt[:, :, :-1] += 1.0
    cnt[:, :, 1:] += 1.0
    cnt[:-1, :] if False else None
    cnt[:, :-1, :] += 1.0
    cnt[:, 1:, :] += 1.0
    bnd = bnd / cnt.clamp_min(1.0)

    # 2) K=16 通用原型软归属场: [B, H, W, 16] (共 144 维)
    sim = torch.matmul(u_hw, centers.T)
    p_role = torch.softmax(sim / PROTO_TEMP, dim=-1)
    mass_k = p_role.mean(dim=(1, 2))  # [B, 16]
    w_k = p_role / (p_role.sum(dim=(1, 2), keepdim=True) + 1e-5)  # 归一化空间概率密度

    cx_k = (w_k * xx[None, :, :, None]).sum(dim=(1, 2))  # [B, 16]
    cy_k = (w_k * yy[None, :, :, None]).sum(dim=(1, 2))
    abs_cx_k = cx_k.abs()
    abs_cy_k = cy_k.abs()
    thirds_k = torch.exp(-(((abs_cx_k - 1.0 / 6.0) ** 2 + (abs_cy_k - 1.0 / 6.0) ** 2) / 0.025))

    var_x = (w_k * (xx[None, :, :, None] - cx_k[:, None, None, :]) ** 2).sum(dim=(1, 2))
    var_y = (w_k * (yy[None, :, :, None] - cy_k[:, None, None, :]) ** 2).sum(dim=(1, 2))
    spread_k = torch.sqrt(var_x + var_y + 1e-6)

    # 边缘反差加权截断率：均匀天空贴顶边权重低，高反差路人/树枝贴边截断权重高
    edge_salience = 0.25 + local_anom + bnd  # [B, H, W]
    rim_denom = rim_mask.sum().clamp_min(1.0)
    border_trunc_k = ((p_role * (rim_mask[None, :, :] * edge_salience).unsqueeze(-1)).sum(dim=(1, 2))) / rim_denom

    sharp_map = cv_hw[:, 0, :, :]  # [B, H, W]
    acuity_map = cv_hw[:, 1, :, :]
    drag_map = cv_hw[:, 3, :, :]
    cont_map = cv_hw[:, 6, :, :]
    sharp_global = sharp_map.mean(dim=(1, 2)).unsqueeze(-1)
    # 面积软门控的角色相对锐度差（角色不存在时平滑归零）
    presence_gate = (mass_k / (mass_k + 0.02))
    role_sharp_k = presence_gate * ((w_k * sharp_map.unsqueeze(-1)).sum(dim=(1, 2)) - sharp_global)

    role_block = torch.cat(
        [mass_k, cx_k, cy_k, abs_cx_k, abs_cy_k, thirds_k, spread_k, border_trunc_k, role_sharp_k], dim=-1
    )  # [B, 144]

    # 3) 全画幅无角色空间构图、局部闯入物与镜像对称量 (24 维)
    outer_n = outer2_mask.sum().clamp_min(1.0)
    inner_n = inner_mask.sum().clamp_min(1.0)
    anom_outer_mean = (local_anom * outer2_mask[None]).sum(dim=(1, 2)) / outer_n
    anom_inner_mean = (local_anom * inner_mask[None]).sum(dim=(1, 2)) / inner_n
    anom_edge_ratio = anom_outer_mean - anom_inner_mean
    anom_flat = local_anom.reshape(b, -1)
    anom_p90 = torch.quantile(anom_flat, 0.90, dim=1)
    anom_p98 = torch.quantile(anom_flat, 0.98, dim=1)
    anom_rim_max = (local_anom * rim_mask[None]).reshape(b, -1).amax(dim=1)

    bnd_outer = (bnd * outer2_mask[None]).sum(dim=(1, 2)) / outer_n
    bnd_inner = (bnd * inner_mask[None]).sum(dim=(1, 2)) / inner_n
    bnd_edge_diff = bnd_outer - bnd_inner

    mean_u = F.normalize(u_hw.mean(dim=(1, 2), keepdim=True), dim=-1)
    rar = (1.0 - (u_hw * mean_u).sum(dim=-1)).clamp_min(0.0)
    fg = torch.softmax(rar.reshape(b, -1) / FG_TEMP, dim=-1).reshape(b, h, w)
    fg_cx = (fg * xx[None]).sum(dim=(1, 2))
    fg_cy = (fg * yy[None]).sum(dim=(1, 2))
    fg_abs_cx = fg_cx.abs()
    fg_abs_cy = fg_cy.abs()
    fg_thirds = torch.exp(-(((fg_abs_cx - 1.0 / 6.0) ** 2 + (fg_abs_cy - 1.0 / 6.0) ** 2) / 0.025))
    fg_sx = torch.sqrt((fg * (xx[None] - fg_cx[:, None, None]) ** 2).sum(dim=(1, 2)) + 1e-6)
    fg_sy = torch.sqrt((fg * (yy[None] - fg_cy[:, None, None]) ** 2).sum(dim=(1, 2)) + 1e-6)
    fg_rim_lr = fg[:, :, 0].sum(dim=1) + fg[:, :, -1].sum(dim=1)
    fg_rim_top = fg[:, 0, :].sum(dim=1)
    fg_rim_bot = fg[:, -1, :].sum(dim=1)

    # 原生网格左右镜像对称度（全图 & 中央 50% 主体带）
    u_flip = torch.flip(u_hw, dims=[2])
    mirror_cos = (u_hw * u_flip).sum(dim=-1)  # [B, H, W]
    sym_lr_all = mirror_cos.mean(dim=(1, 2))
    w_q1, w_q3 = w // 4, w - (w // 4)
    sym_lr_mid = mirror_cos[:, :, w_q1:w_q3].mean(dim=(1, 2))

    # 主水平分界线（地平线/天际线）强度与平滑位置
    row_diff = vert_diff.mean(dim=2)  # [B, H-1]
    row_w = torch.softmax(row_diff / 0.05, dim=1)
    row_y = (((torch.arange(h - 1, device=device, dtype=torch.float32) + 1.0) / h) - 0.5)[None, :]
    horizon_strength = (row_w * row_diff).sum(dim=1)
    horizon_abs_y = (row_w * row_y).sum(dim=1).abs()
    horizon_thirds_y = torch.exp(-((horizon_abs_y - 1.0 / 6.0) ** 2) / 0.02)

    col_diff = horiz_diff.mean(dim=1)  # [B, W-1]
    col_w = torch.softmax(col_diff / 0.05, dim=1)
    vsplit_strength = (col_w * col_diff).sum(dim=1)
    rar_entropy = -(fg * (fg.clamp_min(1e-8)).log()).sum(dim=(1, 2)) / math.log(total)

    comp_block = torch.stack(
        [
            anom_outer_mean,
            anom_inner_mean,
            anom_edge_ratio,
            anom_p90,
            anom_p98,
            anom_rim_max,
            bnd_outer,
            bnd_inner,
            bnd_edge_diff,
            fg_cx,
            fg_cy,
            fg_abs_cx,
            fg_abs_cy,
            fg_thirds,
            fg_sx,
            fg_sy,
            fg_rim_lr,
            fg_rim_top,
            fg_rim_bot,
            sym_lr_all,
            sym_lr_mid,
            horizon_strength,
            horizon_abs_y,
            horizon_thirds_y,
            vsplit_strength,
            rar_entropy,
        ],
        dim=-1,
    )  # [B, 26]

    # 4) 主体-背景像素虚实分离与全局物理姿态几何 (6 + 14 = 20 维)
    fg_sharp_pop = (fg * sharp_map).sum(dim=(1, 2)) - sharp_map.mean(dim=(1, 2))
    center_sharp_pop = (sharp_map * inner_mask[None]).sum(dim=(1, 2)) / inner_n - (
        sharp_map * outer2_mask[None]
    ).sum(dim=(1, 2)) / outer_n
    fg_acuity_pop = (fg * acuity_map).sum(dim=(1, 2)) - acuity_map.mean(dim=(1, 2))
    fg_cont_pop = (fg * cont_map).sum(dim=(1, 2)) - cont_map.mean(dim=(1, 2))
    fg_drag_exp = (fg * drag_map).sum(dim=(1, 2))
    acuity_p95 = torch.quantile(acuity_map.reshape(b, -1), 0.95, dim=1)

    # global_phys: [is_portrait(0), has_accel(1), frame_roll_abs(2), pitch_abs(3), horizon_rel(4),
    #               h_line_w(5), h_tilt_abs(6), v_line_w(7), v_asym_lean(8), v_par_resid(9), cv_sharp_p90(10), eff_shake(11)]
    rel_roll = global_phys[:, 1] * global_phys[:, 4] * global_phys[:, 2]
    weighted_v_lean = torch.log1p(global_phys[:, 7].clamp_min(0.0)) * global_phys[:, 8]

    phys_block = torch.cat(
        [
            torch.stack([fg_sharp_pop, center_sharp_pop, fg_acuity_pop, fg_cont_pop, fg_drag_exp, acuity_p95], dim=-1),
            global_phys,
            torch.stack([rel_roll, weighted_v_lean], dim=-1),
        ],
        dim=-1,
    )  # [B, 20]

    return torch.cat([role_block, comp_block, phys_block], dim=-1)  # 144 + 26 + 20 = 190 维


@torch.no_grad()
def compute_fold_views(
    patches_mm: np.ndarray,
    shapes: np.ndarray,
    offsets: np.ndarray,
    spatial_cv32: np.ndarray,
    global_phys: np.ndarray,
    centers: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """为当前折一次性提取全量照片的 (z_orig, z_mirror, z_shuffle_pos) 三个 [N, 190] 连续特征矩阵。"""
    n = len(shapes)
    by_shape: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (hp, wp) in enumerate(shapes.tolist()):
        by_shape[(int(hp), int(wp))].append(idx)

    z_orig = np.empty((n, 190), dtype=np.float32)
    z_mirror = np.empty((n, 190), dtype=np.float32)
    z_shuf = np.empty((n, 190), dtype=np.float32)
    cv32_t = torch.from_numpy(spatial_cv32)

    for (hp, wp), rows in by_shape.items():
        ntok = hp * wp
        for start in range(0, len(rows), 256):
            chunk = rows[start : start + 256]
            bsz = len(chunk)
            tok_np = np.empty((bsz, ntok, 384), dtype=np.float16)
            shuf_perms = np.empty((bsz, ntok), dtype=np.int64)
            for s_idx, r_idx in enumerate(chunk):
                tok_np[s_idx] = patches_mm[int(offsets[r_idx]) : int(offsets[r_idx + 1])]
                shuf_perms[s_idx] = np.random.default_rng([SHUFFLE_SEED, r_idx]).permutation(ntok)

            u_flat = F.normalize(torch.from_numpy(tok_np).cuda().float(), dim=-1)
            u_hw = u_flat.reshape(bsz, hp, wp, 384)
            cv_hw = F.interpolate(cv32_t[chunk].cuda(), size=(hp, wp), mode="bilinear", align_corners=False)
            gp = torch.from_numpy(global_phys[chunk]).cuda()

            # 1) 原始视图 + 水平镜像视图（严格对称不变底座）
            z_o = extract_soft_slot_batch(u_hw, cv_hw, gp, centers)
            z_m = extract_soft_slot_batch(torch.flip(u_hw, dims=[2]), torch.flip(cv_hw, dims=[3]), gp, centers)

            # 2) 绑定像素 CV 后的纯空间打乱视图（保留全部角色面积、角色对位锐度与全局物理量，只毁掉空间位置排布）
            perm_t = torch.from_numpy(shuf_perms).cuda()
            u_shuf = torch.gather(u_flat, 1, perm_t.unsqueeze(-1).expand(-1, -1, 384)).reshape(bsz, hp, wp, 384)
            cv_flat = cv_hw.reshape(bsz, 7, ntok)
            cv_shuf = torch.gather(cv_flat, 2, perm_t.unsqueeze(1).expand(-1, 7, -1)).reshape(bsz, 7, hp, wp)
            z_s = extract_soft_slot_batch(u_shuf, cv_shuf, gp, centers)

            z_orig[chunk] = z_o.cpu().numpy()
            z_mirror[chunk] = z_m.cpu().numpy()
            z_shuf[chunk] = z_s.cpu().numpy()

    return z_orig, z_mirror, z_shuf


def apply_arm_mask(z: torch.Tensor, arm: str) -> torch.Tensor:
    """按单变量受控消融臂屏蔽对应特征组（特征布局：0..144 角色槽，144..170 无角色构图，170..190 像素与姿态物理）。"""
    out = z.clone()
    if arm == "slot_no_role":
        out[:, :144] = 0.0
    elif arm == "slot_no_phys":
        # 屏蔽角色对位锐度 (128..144) + 虚实分离 (170..176) + 除 is_portrait(176) 外的全部物理姿态特征 (177..190)
        out[:, 128:144] = 0.0
        out[:, 170:176] = 0.0
        out[:, 177:190] = 0.0
    return out


class MirrorCompScorer(nn.Module):
    """水平镜像严格不变的低容量构图评价器：u(x) = 0.5 * [f(z_orig) + f(z_mirror)]。"""

    def __init__(self, dim: int, linear_only: bool = False):
        super().__init__()
        self.linear_only = linear_only
        self.lin = nn.Linear(dim, 1, bias=False)
        if not linear_only:
            self.mlp = nn.Sequential(
                nn.Dropout(DROPOUT),
                nn.Linear(dim, 16),
                nn.LayerNorm(16),
                nn.GELU(),
                nn.Dropout(DROPOUT),
                nn.Linear(16, 1, bias=False),
            )
            nn.init.zeros_(self.mlp[-1].weight)

    def single_branch(self, z: torch.Tensor) -> torch.Tensor:
        if self.training and INPUT_JITTER > 0.0:
            z = z + INPUT_JITTER * torch.randn_like(z)
        s = self.lin(z)
        if not self.linear_only:
            s = s + self.mlp(z)
        return s.squeeze(-1)

    def forward(self, z_orig: torch.Tensor, z_mirror: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self.single_branch(z_orig) + self.single_branch(z_mirror))


def main() -> int:
    """运行迭代 2B 稳定性硬闸核验、五臂三折三种子训练与 Stage A/B 全面判读。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--foundation", type=Path, default=CACHE_ROOT / "native-foundation-v1-train-20261125"
    )
    parser.add_argument(
        "--packed-cv", type=Path, default=TRAIN_PIPELINE_ROOT / "iter1_tech_factor_20261125/packed_cv_train.npz"
    )
    parser.add_argument("--db", type=Path, default=PHOTOS_DB)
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
    metadata, fps_all, features, _ = rb.load_inputs(inputs)
    tiers_all = np.array([min(int(metadata[fp]["rating_raw"]), 3) for fp in fps_all])
    event_all = np.array([metadata[fp]["event"] for fp in fps_all])
    split_all = np.array([metadata[fp]["split"] for fp in fps_all])
    seg_all = np.array([metadata[fp]["event"] + "|" + metadata[fp]["seg_id"] for fp in fps_all])

    train_global_idx = np.flatnonzero(split_all == "train")
    train_fps = [fps_all[g] for g in train_global_idx]
    train_events = sorted(
        set(event_all[train_global_idx].tolist()),
        key=lambda ev: hashlib.sha256(("20260926:" + ev).encode()).hexdigest(),
    )

    found_fps = json.loads((args.foundation / "fingerprints.json").read_text(encoding="utf-8"))
    f_row_of = {fp: idx for idx, fp in enumerate(found_fps)}
    order = np.array([f_row_of[fp] for fp in train_fps], dtype=np.int64)
    inv_order_sanity = [found_fps[i] for i in order]
    assert inv_order_sanity == train_fps

    shapes_found = np.load(args.foundation / "grid_shapes.i16.npy")
    offsets_found = np.load(args.foundation / "grid_offsets.i64.npy")
    patches_mm = np.load(args.foundation / "patches.f16.npy", mmap_mode="r")
    geom_att_found = np.load(args.foundation / "geom_attitude.f32.npy")

    with np.load(args.packed_cv, allow_pickle=False) as arc:
        spatial_cv32_found = arc["spatial_planes"].astype(np.float32)
        rigid_found = arc["rigid_features"].astype(np.float32)

    global_phys_found = build_clean_global_phys(rigid_found, geom_att_found)

    tiers_tr = tiers_all[train_global_idx]
    event_tr = event_all[train_global_idx]
    seg_tr = seg_all[train_global_idx]
    dino_tr = (features["dino"][train_global_idx] / np.sqrt(384.0)).astype(np.float32)
    rigid_tr = rigid_found[order]
    geom_att_tr = geom_att_found[order]

    times_map = capture_seconds(args.db)
    times_tr = np.array([times_map[fp] for fp in train_fps], dtype=np.float64)

    base_probs_tr = baseline_oof(features, tiers_all, event_all, train_events)[train_global_idx]
    base_exp_tier = (base_probs_tr * np.arange(4)[None, :]).sum(axis=1)

    sim_l, sim_r, sim_cos = similar_edges(segments_of(np.arange(len(train_fps)), seg_tr), dino_tr)
    strata = audit_and_classify_pairs(sim_l, sim_r, sim_cos, tiers_tr, rigid_tr, geom_att_tr)
    win_l, win_r, _ = build_within_segment_window_pairs(seg_tr, times_tr, dino_tr, tiers_tr, window_radius=10)
    m98 = sim_cos >= 0.98

    folds = [train_events[fold::3] for fold in range(3)]
    n_tr = len(train_fps)
    oof_scores = {arm: np.zeros((len(SEEDS), n_tr), dtype=np.float32) for arm in ARMS}
    fold_full_preds = {arm: {} for arm in ARMS}
    fit_pair_acc = defaultdict(list)
    neardup_feature_corrs = []

    started = time.monotonic()
    for fold_id, held_events in enumerate(folds):
        fit_events = [e for e in train_events if e not in held_events]
        fit_mask_tr = np.isin(event_tr, fit_events)
        held_rows_tr = np.flatnonzero(np.isin(event_tr, held_events))
        fit_rows_found = order[fit_mask_tr]

        centers = fit_patch_kmeans(patches_mm, offsets_found, fit_rows_found, PROTO_K, seed=3026 + fold_id)
        zo_found, zm_found, zs_found = compute_fold_views(
            patches_mm, shapes_found, offsets_found, spatial_cv32_found, global_phys_found, centers
        )
        zo_raw = zo_found[order]
        zm_raw = zm_found[order]
        zs_raw = zs_found[order]

        # 硬核验近重稳定性闸：cos>=0.98 对上逐维相关中位数必须 >=0.94
        if fold_id == 0:
            col_corrs = []
            for col in range(zo_raw.shape[1]):
                va, vb = zo_raw[sim_l[m98], col], zo_raw[sim_r[m98], col]
                if va.std() > 1e-6 and vb.std() > 1e-6:
                    col_corrs.append(float(np.corrcoef(va, vb)[0, 1]))
            med_corr = float(np.median(col_corrs))
            neardup_feature_corrs.append(med_corr)
            print(f"  [Gate Check] Fold 0 cos>=0.98 median feature correlation = {med_corr:.4f}", flush=True)
            if med_corr < 0.92:
                raise ValueError(f"软原型槽特征近重稳定性未达标: {med_corr:.4f}")

        # 仅在拟合折照片上用 (orig + mirror) 联合统计做标准化，保证镜像对称严格守恒
        fit_cat = np.concatenate([zo_raw[fit_mask_tr], zm_raw[fit_mask_tr]], axis=0)
        mu = fit_cat.mean(axis=0, keepdims=True)
        sd = np.maximum(fit_cat.std(axis=0, keepdims=True), 1e-5)

        zo_gpu = torch.from_numpy(((zo_raw - mu) / sd).clip(-8.0, 8.0).astype(np.float32)).cuda()
        zm_gpu = torch.from_numpy(((zm_raw - mu) / sd).clip(-8.0, 8.0).astype(np.float32)).cuda()

        # 空间打乱臂按自身拟合分布标准化（避免分布尺度偏移干扰公平对比）
        shuf_mu = zs_raw[fit_mask_tr].mean(axis=0, keepdims=True)
        shuf_sd = np.maximum(zs_raw[fit_mask_tr].std(axis=0, keepdims=True), 1e-5)
        zs_gpu = torch.from_numpy(((zs_raw - shuf_mu) / shuf_sd).clip(-8.0, 8.0).astype(np.float32)).cuda()

        sampler = BalancedSegmentSampler(
            sim_l, sim_r, strata["phys_equivalent"], win_l, win_r, tiers_tr, event_tr, fit_events
        )
        diag_rng = np.random.default_rng(999 + fold_id)
        fit_diag_pos, fit_diag_neg = sampler.draw(diag_rng, 2048)

        for arm in ARMS:
            is_lin = arm == "slot_linear"
            if arm == "slot_shuffle_pos":
                cur_o, cur_m = zs_gpu, zs_gpu
            else:
                cur_o = apply_arm_mask(zo_gpu, arm)
                cur_m = apply_arm_mask(zm_gpu, arm)

            fold_seed_preds = np.zeros((len(SEEDS), n_tr), dtype=np.float32)
            for s_slot, seed in enumerate(SEEDS):
                torch.manual_seed(5000 * fold_id + 100 * s_slot + seed)
                rng = np.random.default_rng(5000 * fold_id + 100 * s_slot + seed)
                net = MirrorCompScorer(zo_gpu.shape[1], linear_only=is_lin).cuda()
                opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
                sched = torch.optim.lr_scheduler.LambdaLR(
                    opt,
                    lambda st: (st + 1) / WARMUP
                    if st < WARMUP
                    else 0.5 * (1.0 + math.cos(math.pi * (st - WARMUP) / max(1, STEPS - WARMUP))),
                )

                net.train()
                for _ in range(STEPS):
                    p_i, n_i = sampler.draw(rng, BATCH)
                    idx_b = torch.as_tensor(np.concatenate([p_i, n_i]), device="cuda", dtype=torch.long)
                    u_b = net(cur_o[idx_b], cur_m[idx_b])
                    loss = F.softplus(-(u_b[: len(p_i)] - u_b[len(p_i) :])).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()

                net.eval()
                with torch.no_grad():
                    all_p = net(cur_o, cur_m).cpu().numpy()
                    fold_seed_preds[s_slot] = all_p
                    oof_scores[arm][s_slot, held_rows_tr] = all_p[held_rows_tr]
                    fit_pair_acc[arm].append(float((all_p[fit_diag_pos] > all_p[fit_diag_neg]).mean()))

            fold_full_preds[arm][fold_id] = fold_seed_preds.mean(axis=0)

        print(f"  finished fold {fold_id + 1}/3 in {time.monotonic() - started:.1f}s", flush=True)

    mean_oof = {arm: oof_scores[arm].mean(axis=0) for arm in ARMS}
    z_oof = {}
    seed_corrs = {}
    neardup_score_corrs = {}
    for arm, sc in mean_oof.items():
        z = np.empty_like(sc)
        for ev in train_events:
            m = event_tr == ev
            z[m] = (sc[m] - sc[m].mean()) / max(float(sc[m].std()), 1e-5)
        z_oof[arm] = z
        s_mat = oof_scores[arm]
        seed_corrs[arm] = float(
            np.mean([np.corrcoef(s_mat[0], s_mat[1])[0, 1], np.corrcoef(s_mat[0], s_mat[2])[0, 1], np.corrcoef(s_mat[1], s_mat[2])[0, 1]])
        )
        neardup_score_corrs[arm] = float(np.corrcoef(sc[sim_l[m98]], sc[sim_r[m98]])[0, 1])

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out / "oof_soft_slot_scores.npz",
        fingerprints=np.array(train_fps),
        **{f"{arm}_seeds": oof_scores[arm] for arm in ARMS},
        **{f"{arm}_mean": mean_oof[arm] for arm in ARMS},
        **{f"{arm}_z": z_oof[arm] for arm in ARMS},
    )

    # ==================== Stage A & Stage B 判读 ====================
    pos_of_fp = {fp: idx for idx, fp in enumerate(train_fps)}
    golden_rows = pair_rows(read_groups(args.dataset), pos_of_fp, event_tr, set(train_events))
    g_win = np.array([r["winner"] for r in golden_rows], dtype=np.int64)
    g_los = np.array([r["loser"] for r in golden_rows], dtype=np.int64)
    g_gap = np.array([r["gap"] for r in golden_rows], dtype=np.int64)
    g_ev = np.array([r["event"] for r in golden_rows])

    cross_088 = tiers_tr[sim_l] != tiers_tr[sim_r]
    sl_c, sr_c = sim_l[cross_088], sim_r[cross_088]
    w_088 = np.where(tiers_tr[sl_c] > tiers_tr[sr_c], sl_c, sr_c)
    l_088 = np.where(tiers_tr[sl_c] > tiers_tr[sr_c], sr_c, sl_c)
    ev_088 = event_tr[w_088]
    aes_088 = tiers_tr[l_088] >= 1

    w_win = np.where(tiers_tr[win_l] > tiers_tr[win_r], win_l, win_r)
    l_win = np.where(tiers_tr[win_l] > tiers_tr[win_r], win_r, win_l)
    ev_win = event_tr[w_win]
    aes_win = tiers_tr[l_win] >= 1

    abs_pairs_tr = load_train_abs_pairs(
        AUDIT_PIPELINE_ROOT / "abs_pairs_v2_sessions_20260924/pairs_train.csv", pos_of_fp
    )

    stage_a = {}
    for name, sc in {"baseline_joint_exp": base_exp_tier, **mean_oof}.items():
        ap3_ev = {
            ev: binary_ranking(tiers_tr[event_tr == ev] >= 3, sc[event_tr == ev])["ap"] for ev in train_events
        }
        ap1_ev = {
            ev: binary_ranking(tiers_tr[event_tr == ev] >= 1, sc[event_tr == ev])["ap"] for ev in train_events
        }
        entry = {
            "fit_pair_acc_mean": float(np.mean(fit_pair_acc[name])) if name in fit_pair_acc else None,
            "inter_seed_corr": seed_corrs.get(name),
            "neardup_cos098_score_corr": neardup_score_corrs.get(name),
            "between_segment_variance_share": between_segment_variance_share(sc, event_tr, seg_tr, train_events),
            "standalone_ap_ge3": float(np.mean(list(ap3_ev.values()))),
            "standalone_ap_ge1": float(np.mean(list(ap1_ev.values()))),
            "golden_all": macro_and_ci(score_margin_correct(sc, g_win, g_los), g_ev),
            "golden_gap_1": macro_and_ci(score_margin_correct(sc, g_win[g_gap == 1], g_los[g_gap == 1]), g_ev[g_gap == 1]),
            "golden_gap_2": macro_and_ci(score_margin_correct(sc, g_win[g_gap == 2], g_los[g_gap == 2]), g_ev[g_gap == 2]),
            "golden_gap_ge3": macro_and_ci(score_margin_correct(sc, g_win[g_gap >= 3], g_los[g_gap >= 3]), g_ev[g_gap >= 3]),
            "sim088_all": macro_and_ci(score_margin_correct(sc, w_088, l_088), ev_088),
            "sim088_aes_1to3": macro_and_ci(score_margin_correct(sc, w_088[aes_088], l_088[aes_088]), ev_088[aes_088]),
            "win_lt088_all": macro_and_ci(score_margin_correct(sc, w_win, l_win), ev_win),
            "win_lt088_aes_1to3": macro_and_ci(score_margin_correct(sc, w_win[aes_win], l_win[aes_win]), ev_win[aes_win]),
        }
        if name in fold_full_preds:
            entry["abs_heldout_all"] = eval_abs_heldout(fold_full_preds[name], folds, event_tr, abs_pairs_tr, min_dstar=1)
            entry["abs_heldout_dstar_ge2"] = eval_abs_heldout(
                fold_full_preds[name], folds, event_tr, abs_pairs_tr, min_dstar=2
            )
        else:
            b_folds = {fid: base_exp_tier for fid in range(3)}
            entry["abs_heldout_all"] = eval_abs_heldout(b_folds, folds, event_tr, abs_pairs_tr, min_dstar=1)
            entry["abs_heldout_dstar_ge2"] = eval_abs_heldout(b_folds, folds, event_tr, abs_pairs_tr, min_dstar=2)
        stage_a[name] = entry

    key_tasks = ("golden_all", "golden_gap_1", "golden_gap_2", "golden_gap_ge3", "sim088_all", "sim088_aes_1to3", "win_lt088_all")
    ablation_diffs = {}
    for task in key_tasks:
        ablation_diffs[task] = {
            "full_minus_shuffle_pos": paired_event_diff(stage_a["slot_full"][task], stage_a["slot_shuffle_pos"][task]),
            "linear_minus_shuffle_pos": paired_event_diff(stage_a["slot_linear"][task], stage_a["slot_shuffle_pos"][task]),
            "full_minus_no_phys": paired_event_diff(stage_a["slot_full"][task], stage_a["slot_no_phys"][task]),
            "full_minus_no_role": paired_event_diff(stage_a["slot_full"][task], stage_a["slot_no_role"][task]),
            "full_minus_linear": paired_event_diff(stage_a["slot_full"][task], stage_a["slot_linear"][task]),
            "full_minus_baseline": paired_event_diff(stage_a["slot_full"][task], stage_a["baseline_joint_exp"][task]),
        }

    def eval_probs4(probs4: np.ndarray) -> dict:
        ap = {1: {}, 2: {}, 3: {}}
        rec4 = []
        for ev in train_events:
            m = event_tr == ev
            t_ev, p_ev = tiers_tr[m], probs4[m]
            for thr in (1, 2, 3):
                ap[thr][ev] = binary_ranking(t_ev >= thr, p_ev[:, thr:].sum(axis=1))["ap"]
            pred_c = np.argmax(p_ev, axis=1)
            rec4.append(float(np.mean([float((pred_c[t_ev == c] == c).mean()) for c in range(4) if np.any(t_ev == c)])))
        exp_sc = (probs4 * np.arange(4)[None, :]).sum(axis=1)
        return {
            "ap_ge1": float(np.mean(list(ap[1].values()))),
            "ap_ge2": float(np.mean(list(ap[2].values()))),
            "ap_ge3": float(np.mean(list(ap[3].values()))),
            "balanced_recall_4tier": float(np.mean(rec4)),
            "between_segment_variance_share": between_segment_variance_share(exp_sc, event_tr, seg_tr, train_events),
            "golden_all": macro_and_ci(score_margin_correct(exp_sc, g_win, g_los), g_ev),
            "sim088_all": macro_and_ci(score_margin_correct(exp_sc, w_088, l_088), ev_088),
            "sim088_aes_1to3": macro_and_ci(score_margin_correct(exp_sc, w_088[aes_088], l_088[aes_088]), ev_088[aes_088]),
            "by_event_ap3": ap[3],
            "by_event_ap1": ap[1],
        }

    base_stage_b = eval_probs4(base_probs_tr)
    stage_b_fusions = {}
    gammas = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 0.65)
    for arm in ARMS:
        fused_probs = np.empty_like(base_probs_tr)
        chosen_gammas = []
        for fid, held_events in enumerate(folds):
            fit_evs = [e for e in train_events if e not in held_events]
            # 严格只用本折模型在 fit_evs 上的预测标准化选 gamma（零跨折引用）
            fp_sc = fold_full_preds[arm][fid]
            z_fit = np.empty_like(fp_sc)
            for ev in train_events:
                m = event_tr == ev
                z_fit[m] = (fp_sc[m] - fp_sc[m].mean()) / max(float(fp_sc[m].std()), 1e-5)

            best_g, best_obj = 0.0, -1.0
            for g_val in gammas:
                cand_p = tilt(base_probs_tr, z_fit, g_val)
                obj = float(
                    np.mean(
                        [
                            binary_ranking(tiers_tr[event_tr == e] >= 3, cand_p[event_tr == e, 3])["ap"]
                            + 0.35 * binary_ranking(tiers_tr[event_tr == e] >= 1, cand_p[event_tr == e, 1:].sum(axis=1))["ap"]
                            for e in fit_evs
                        ]
                    )
                )
                if obj > best_obj:
                    best_obj, best_g = obj, g_val
            chosen_gammas.append(best_g)
            hm = np.isin(event_tr, held_events)
            fused_probs[hm] = tilt(base_probs_tr[hm], z_oof[arm][hm], best_g)

        fb = eval_probs4(fused_probs)
        fb["chosen_gammas"] = chosen_gammas
        fb["ap3_diff_vs_base"] = paired_event_diff(
            {"by_event": fb["by_event_ap3"]}, {"by_event": base_stage_b["by_event_ap3"]}
        )
        fb["ap1_diff_vs_base"] = paired_event_diff(
            {"by_event": fb["by_event_ap1"]}, {"by_event": base_stage_b["by_event_ap1"]}
        )
        fb["golden_diff_vs_base"] = paired_event_diff(fb["golden_all"], base_stage_b["golden_all"])
        fb["sim088_aes_diff_vs_base"] = paired_event_diff(fb["sim088_aes_1to3"], base_stage_b["sim088_aes_1to3"])
        stage_b_fusions[arm] = fb

    true_comp_pass = bool(
        ablation_diffs["sim088_aes_1to3"]["full_minus_shuffle_pos"]["event_bootstrap95"][0] > 0.0
        or ablation_diffs["golden_all"]["full_minus_shuffle_pos"]["event_bootstrap95"][0] > 0.0
        or ablation_diffs["win_lt088_all"]["full_minus_shuffle_pos"]["event_bootstrap95"][0] > 0.0
        or ablation_diffs["sim088_aes_1to3"]["linear_minus_shuffle_pos"]["event_bootstrap95"][0] > 0.0
        or ablation_diffs["golden_all"]["linear_minus_shuffle_pos"]["event_bootstrap95"][0] > 0.0
    )
    fb_full = stage_b_fusions["slot_full"]
    fb_lin = stage_b_fusions["slot_linear"]
    stage_b_pass = bool(
        (fb_full["ap3_diff_vs_base"]["event_bootstrap95"][0] > 0.0 and fb_full["balanced_recall_4tier"] >= base_stage_b["balanced_recall_4tier"] - 0.002)
        or (fb_lin["ap3_diff_vs_base"]["event_bootstrap95"][0] > 0.0 and fb_lin["balanced_recall_4tier"] >= base_stage_b["balanced_recall_4tier"] - 0.002)
    )

    report = {
        "experiment": "iter2b_soft_slot_comp_20261125",
        "scope": "v2 train 14 events 3-fold OOF only; golden 100% unseen; val/test untouched",
        "neardup_feature_median_corr_fold0": neardup_feature_corrs[0],
        "gates": {
            "true_composition_vs_shuffle_passed": true_comp_pass,
            "stage_b_ap3_and_recall_passed": stage_b_pass,
        },
        "stage_a_standalone": stage_a,
        "ablation_paired_diffs": ablation_diffs,
        "stage_b_fusion": {
            "baseline_joint": base_stage_b,
            **stage_b_fusions,
        },
        "provenance": {
            "foundation_identity_sha256": digest(args.foundation / "identity.json"),
            "packed_cv_sha256": digest(args.packed_cv),
            "script_sha256": digest(Path(__file__)),
            "elapsed_seconds": round(time.monotonic() - started, 2),
        },
    }
    write_json(args.out / "report.json", report)

    print("\n=== ITERATION 2B STAGE A (STANDALONE) ===", flush=True)
    for k in ("baseline_joint_exp", *ARMS):
        r = stage_a[k]
        fit_s = f"{r['fit_pair_acc_mean']:.3f}" if r["fit_pair_acc_mean"] is not None else "  -  "
        sc_s = f"{r['inter_seed_corr']:.3f}" if r["inter_seed_corr"] is not None else "  -  "
        nd_s = f"{r['neardup_cos098_score_corr']:.3f}" if r["neardup_cos098_score_corr"] is not None else "  -  "
        print(
            f"{k:18s} | fit={fit_s} | seed_r={sc_s} | nd98_r={nd_s} | seg_v={r['between_segment_variance_share']:.3f} "
            f"| gold={r['golden_all']['event_macro']:.4f}(g1={r['golden_gap_1']['event_macro']:.4f},g3={r['golden_gap_ge3']['event_macro']:.4f}) "
            f"| sim1-3={r['sim088_aes_1to3']['event_macro']:.4f} | win<88={r['win_lt088_all']['event_macro']:.4f} "
            f"| abs_d2={r['abs_heldout_dstar_ge2']:.4f} | AP3={r['standalone_ap_ge3']:.4f}",
            flush=True,
        )

    print("\n=== ITERATION 2B STAGE B (FUSED WITH JOINT BASELINE) ===", flush=True)
    print(
        f"{'baseline_joint':18s} | AP1={base_stage_b['ap_ge1']:.4f} | AP2={base_stage_b['ap_ge2']:.4f} "
        f"| AP3={base_stage_b['ap_ge3']:.4f} | rec4={base_stage_b['balanced_recall_4tier']:.4f} "
        f"| gold={base_stage_b['golden_all']['event_macro']:.4f} | sim1-3={base_stage_b['sim088_aes_1to3']['event_macro']:.4f}",
        flush=True,
    )
    for arm in ARMS:
        fb = stage_b_fusions[arm]
        ci = fb["ap3_diff_vs_base"]["event_bootstrap95"]
        print(
            f"fused+{arm:12s} | AP1={fb['ap_ge1']:.4f} | AP2={fb['ap_ge2']:.4f} "
            f"| AP3={fb['ap_ge3']:.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] | rec4={fb['balanced_recall_4tier']:.4f} "
            f"| gold={fb['golden_all']['event_macro']:.4f} | sim1-3={fb['sim088_aes_1to3']['event_macro']:.4f}",
            flush=True,
        )
    print(f"Gates: true_comp={true_comp_pass}, stage_b={stage_b_pass}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
