"""迭代 2：原生画幅多尺度区域构图关系网络（PartitionCompNet）与五臂受控消融（v2 train 14 事件三折 OOF）。

预登记见 EXECUTION-LOG.md 2026-11-25「迭代 2」。核心检验：
1. 无监督通用角色原型瓶颈（拟合折内球面 K-Means K=24，零有监督参数接触 384 维空间）vs 有监督 Linear(384,25)（part_raw384）；
2. 多尺度 24 节点（含最多 8 个局部反差/边缘闯入小岛）+ 2 层成对构图/虚实边偏置关系图 Transformer（part_full）；
3. 单变量受控对照：空间构图打乱（part_shuffle_geom）、去像素物理通道（part_no_phys）、去语义角色（part_no_role）；
4. 100% 同段局部比较训练（50% 去平局同段 cos≥0.88 跨档对 + 50% 同段 [-10,+10] 滑窗 cos<0.88 变焦/横竖重构图对，
   两池内部均做 1–3★ 审美对与 0v+ 对 1:1 均衡，零跨段题材梯度）；
5. 全面评估单模型与融合基线后的 golden 盲评（全体/星差 1/2/≥3）、同段构图对、跨场同屏 abs_pairs、段间方差占比及整场 AP≥3 / 四档召回。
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
from scene_comparator import segments_of, similar_edges, tilt
from within_scene_audit import baseline_oof, capture_seconds

SEEDS = (0, 1, 2)
PROTO_K = 24
PROTO_TEMP = 0.12
D_MODEL = 48
N_HEADS = 4
STEPS = 1500
BATCH = 256
LR = 1.2e-3
WEIGHT_DECAY = 2e-2
WARMUP = 100
SHUFFLE_SEED = 20261125
BOOTSTRAP_SEED = 20261125

ARMS = ("part_full", "part_shuffle_geom", "part_no_phys", "part_no_role", "part_raw384")


@torch.no_grad()
def fit_spherical_kmeans(tokens: torch.Tensor, valid: torch.Tensor, k: int, seed: int, iters: int = 22) -> torch.Tensor:
    """在拟合折有效节点单位向量上无标签拟合球面 K-Means，返回 [k, 384] 通用视觉原型。"""
    flat = tokens[valid].float()
    flat = F.normalize(flat, dim=-1)
    g = torch.Generator(device=flat.device).manual_seed(seed)
    # K-Means++ 风格随机子集抽样初始化
    perm = torch.randperm(len(flat), generator=g, device=flat.device)
    centers = flat[perm[:k]].clone()
    chunk = 32768
    for _ in range(iters):
        accum = torch.zeros_like(centers)
        counts = torch.zeros(k, device=flat.device, dtype=torch.float32)
        for s in range(0, len(flat), chunk):
            part = flat[s : s + chunk]
            assign = (part @ centers.T).argmax(dim=-1)
            oh = F.one_hot(assign, num_classes=k).float()
            accum += oh.T @ part
            counts += oh.sum(dim=0)
        non_empty = counts > 0.5
        updated = F.normalize(accum, dim=-1)
        centers = torch.where(non_empty.unsqueeze(-1), updated, centers)
    return centers


@torch.no_grad()
def compute_proto_roles(tokens: torch.Tensor, valid: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """计算每个节点对 K 个通用视觉原型的软分布与最高相似度，返回 [N, 24, K+1]。"""
    t = F.normalize(tokens.float(), dim=-1)
    sim = torch.matmul(t, centers.T)  # [N, 24, K]
    probs = torch.softmax(sim / PROTO_TEMP, dim=-1)
    max_sim = sim.max(dim=-1, keepdim=True).values
    out = torch.cat([probs, max_sim], dim=-1)
    return out * valid.unsqueeze(-1).float()


def permute_spatial_geom(node_geom: np.ndarray, node_valid: np.ndarray, seed: int) -> np.ndarray:
    """真构图证伪对照：保留各节点的非空间属性（面积/小岛标记/内部一致性/局部反差），在有效节点间随机置换空间坐标与贴边截断量。"""
    out = node_geom.copy()
    # 空间列下标: 3..22 (cx, cy, abs_cx, abs_cy, dist_c, dist_th, sx, sy, bx0..by1, bw, bh, compact, touch_*)
    spa_slice = slice(3, 23)
    for i in range(len(node_geom)):
        v_idx = np.flatnonzero(node_valid[i])
        if len(v_idx) > 1:
            perm = np.random.default_rng([seed, i]).permutation(v_idx)
            out[i, v_idx, spa_slice] = node_geom[i, perm, spa_slice]
    return out


def build_clean_global_phys(rigid: np.ndarray, geom_att: np.ndarray) -> np.ndarray:
    """提取不含明度/饱和度/像素数捷径的 12 维全图纯净物理与画幅几何特征。"""
    eff_shake = rigid[:, 9] * np.hypot(rigid[:, 7], rigid[:, 8])
    cols = [
        geom_att[:, 0],   # is_portrait
        geom_att[:, 4],   # has_accel
        geom_att[:, 6],   # frame_roll_abs_deg
        geom_att[:, 8],   # pitch_abs_deg
        geom_att[:, 9],   # horizon_relevance
        geom_att[:, 10],  # h_line_weight
        geom_att[:, 12],  # h_tilt_abs_deg
        geom_att[:, 15],  # v_line_weight
        geom_att[:, 18],  # v_asym_lean_deg
        geom_att[:, 20],  # v_parallel_resid_deg
        rigid[:, 2],      # cv_sharp_p90
        eff_shake,        # directional rigid-motion shake
    ]
    return np.stack(cols, axis=1).astype(np.float32)


def compute_pairwise_edges(
    geom: torch.Tensor, cv_feat: torch.Tensor, unit_tokens: torch.Tensor, include_phys: bool = True
) -> torch.Tensor:
    """在 GPU 上实时构建 [B, 24, 24, 10] 成对空间构图与虚实关系边张量。"""
    cx = geom[:, :, 3]
    cy = geom[:, :, 4]
    log_a = geom[:, :, 2]
    bx0, by0, bx1, by1 = geom[:, :, 11], geom[:, :, 12], geom[:, :, 13], geom[:, :, 14]

    dx = cx[:, :, None] - cx[:, None, :]
    dy = cy[:, :, None] - cy[:, None, :]
    dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
    mirror_x = torch.abs(cx[:, :, None] + cx[:, None, :])
    mirror_y = torch.abs(cy[:, :, None] + cy[:, None, :])
    d_loga = (log_a[:, :, None] - log_a[:, None, :]) * 0.25

    gap_x = torch.maximum(bx0[:, :, None], bx0[:, None, :]) - torch.minimum(bx1[:, :, None], bx1[:, None, :])
    gap_y = torch.maximum(by0[:, :, None], by0[:, None, :]) - torch.minimum(by1[:, :, None], by1[:, None, :])
    bbox_sep = torch.maximum(gap_x, gap_y)

    sem_sim = torch.bmm(unit_tokens, unit_tokens.transpose(1, 2))

    if include_phys:
        sharp_p90 = cv_feat[:, :, 1]
        contrast = cv_feat[:, :, 6]
        d_sharp = sharp_p90[:, :, None] - sharp_p90[:, None, :]
        d_cont = contrast[:, :, None] - contrast[:, None, :]
    else:
        d_sharp = torch.zeros_like(dx)
        d_cont = torch.zeros_like(dx)

    return torch.stack([dx, dy, dist, mirror_x, mirror_y, d_loga, bbox_sep, sem_sim, d_sharp, d_cont], dim=-1)


class EdgeBiasedGraphBlock(nn.Module):
    """置换等变的边偏置多头关系注意力层：将成对几何/语义呼应/虚实差注入注意力权重与值消息。"""

    def __init__(self, d_model: int, n_heads: int, edge_dim: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.edge_attn_bias = nn.Sequential(
            nn.Linear(edge_dim, n_heads * 4),
            nn.GELU(),
            nn.Linear(n_heads * 4, n_heads),
        )
        self.edge_val = nn.Sequential(
            nn.Linear(edge_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(0.12)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, h: torch.Tensor, edges: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        bsz, n_nodes, _ = h.shape
        x = self.norm1(h)
        qkv = self.qkv(x).reshape(bsz, n_nodes, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # [B, H, M, Dh]
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        e_bias = self.edge_attn_bias(edges).permute(0, 3, 1, 2)  # [B, H, M, M]
        attn_logits = attn_logits + e_bias
        key_mask = ~valid[:, None, None, :]  # [B, 1, 1, M]
        attn_logits = attn_logits.masked_fill(key_mask, -1e4)
        attn = torch.softmax(attn_logits, dim=-1)

        # 值聚合 + 边条件关系消息聚合
        msg_node = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(bsz, n_nodes, self.d_model)
        attn_mean = attn.mean(dim=1)  # [B, M, M]
        e_val = self.edge_val(edges)  # [B, M, M, D]
        msg_edge = (attn_mean.unsqueeze(-1) * e_val).sum(dim=2)

        h = h + self.drop(self.proj(msg_node + 0.5 * msg_edge))
        h = h + self.drop(self.ffn(self.norm2(h)))
        return h * valid.unsqueeze(-1).float()


class PartitionCompNet(nn.Module):
    """自训多尺度区域构图与像素物理融合网络。"""

    def __init__(self, role_dim: int, geom_dim: int, cv_dim: int, global_dim: int, raw384: bool = False):
        super().__init__()
        self.raw384 = raw384
        if raw384:
            self.raw_proj = nn.Sequential(nn.Linear(384, role_dim), nn.LayerNorm(role_dim), nn.GELU())

        node_in = role_dim + geom_dim + cv_dim
        self.node_enc = nn.Sequential(nn.Linear(node_in, D_MODEL), nn.LayerNorm(D_MODEL), nn.GELU())
        self.block1 = EdgeBiasedGraphBlock(D_MODEL, N_HEADS, edge_dim=10)
        self.block2 = EdgeBiasedGraphBlock(D_MODEL, N_HEADS, edge_dim=10)

        # 双通道注意力池化：通道 0 捕获核心主体构图张力，通道 1 捕获边缘闯入物/局部瑕疵扣分源
        self.pool_gate = nn.Sequential(nn.Linear(D_MODEL, D_MODEL // 2), nn.GELU(), nn.Linear(D_MODEL // 2, 2))
        self.global_enc = nn.Sequential(nn.Linear(global_dim, 24), nn.LayerNorm(24), nn.GELU())

        self.head = nn.Sequential(
            nn.Linear(D_MODEL * 3 + 24, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        roles_or_tok: torch.Tensor,
        node_geom_norm: torch.Tensor,
        node_geom_raw: torch.Tensor,
        node_cv_norm: torch.Tensor,
        node_cv_raw: torch.Tensor,
        unit_tokens: torch.Tensor,
        valid: torch.Tensor,
        global_phys: torch.Tensor,
        include_phys: bool = True,
    ) -> torch.Tensor:
        roles = self.raw_proj(roles_or_tok.float()) if self.raw384 else roles_or_tok
        x_in = torch.cat([roles, node_geom_norm, node_cv_norm], dim=-1)
        h = self.node_enc(x_in) * valid.unsqueeze(-1).float()

        edges = compute_pairwise_edges(node_geom_raw, node_cv_raw, unit_tokens, include_phys=include_phys)
        h = self.block1(h, edges, valid)
        h = self.block2(h, edges, valid)

        # 1) 面积加权全局画幅池化
        area_w = node_geom_raw[:, :, 1].clamp_min(0.0) * valid.float()
        area_w = area_w / area_w.sum(dim=1, keepdim=True).clamp_min(1e-5)
        area_pooled = (h * area_w.unsqueeze(-1)).sum(dim=1)

        # 2) 双查询软注意力池化（允许占 1% 面积的小岛节点在发现闯入干扰或焦点亮点时高权发声）
        p_logits = self.pool_gate(h).masked_fill(~valid.unsqueeze(-1), -1e4)
        p_weights = torch.softmax(p_logits, dim=1)  # [B, M, 2]
        attn_pool_0 = (h * p_weights[:, :, 0:1]).sum(dim=1)
        attn_pool_1 = (h * p_weights[:, :, 1:2]).sum(dim=1)

        g_emb = self.global_enc(global_phys)
        feat = torch.cat([area_pooled, attn_pool_0, attn_pool_1, g_emb], dim=-1)
        return self.head(feat).squeeze(-1)


def build_within_segment_window_pairs(
    seg_tr: np.ndarray,
    times_sec: np.ndarray,
    dino_tr: np.ndarray,
    tiers_tr: np.ndarray,
    window_radius: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按 HUMAN.md 前后 10 张滑窗构建同段内 cos < 0.88 的变焦/横竖重构图与跨机位比较对。"""
    w_left, w_right, w_cos = [], [], []
    for seg in np.unique(seg_tr):
        idx = np.flatnonzero(seg_tr == seg)
        if len(idx) < 2:
            continue
        idx = idx[np.argsort(times_sec[idx], kind="stable")]
        sim = dino_tr[idx] @ dino_tr[idx].T
        m = len(idx)
        for a in range(m):
            b_end = min(m, a + window_radius + 1)
            for b in range(a + 1, b_end):
                c = float(sim[a, b])
                if c < 0.88 and tiers_tr[idx[a]] != tiers_tr[idx[b]]:
                    w_left.append(int(idx[a]))
                    w_right.append(int(idx[b]))
                    w_cos.append(c)
    return np.array(w_left, dtype=np.int64), np.array(w_right, dtype=np.int64), np.array(w_cos, dtype=np.float32)


class BalancedSegmentSampler:
    """100% 同段比较抽样器：50% 去平局 cos≥0.88 同景池 + 50% [-10,+10] cos<0.88 滑窗重构图池，各池内 1–3★ 与 0v+ 1:1 均衡。"""

    def __init__(
        self,
        sim_l: np.ndarray,
        sim_r: np.ndarray,
        phys_eq: np.ndarray,
        win_l: np.ndarray,
        win_r: np.ndarray,
        tiers: np.ndarray,
        event_of: np.ndarray,
        fit_events: list[str],
    ):
        self.subpools: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for l_arr, r_arr, mask_valid in (
            (sim_l, inv_r := sim_r, ~phys_eq & (tiers[sim_l] != tiers[sim_r])),
            (win_l, win_r, tiers[win_l] != tiers[win_r]),
        ):
            in_fit = mask_valid & np.isin(event_of[l_arr], fit_events) & (event_of[l_arr] == event_of[r_arr])
            la, ra = l_arr[in_fit], r_arr[in_fit]
            pos = np.where(tiers[la] > tiers[ra], la, ra)
            neg = np.where(tiers[la] > tiers[ra], ra, la)
            gap = np.abs(tiers[pos] - tiers[neg])
            is_aes = tiers[neg] >= 1  # 两端均 >=1★

            for sub_mask in (is_aes, ~is_aes):
                p_sub, n_sub, g_sub = pos[sub_mask], neg[sub_mask], gap[sub_mask]
                if len(p_sub) == 0:
                    continue
                # 节点度数反比加权（防超大相似组垄断梯度）× 星差权重 × 事件等权
                deg = np.bincount(np.concatenate([p_sub, n_sub]), minlength=len(tiers)).astype(np.float64)
                raw_w = (1.5 if True else 1.0) * np.where(g_sub >= 2, 1.5, 1.0) / np.sqrt(
                    np.maximum(deg[p_sub] * deg[n_sub], 1.0)
                )
                probs = np.zeros_like(raw_w, dtype=np.float64)
                ev_p = event_of[p_sub]
                for ev in fit_events:
                    em = ev_p == ev
                    if np.any(em):
                        probs[em] = raw_w[em] / np.sum(raw_w[em])
                probs /= probs.sum()
                self.subpools.append((p_sub, n_sub, probs))

    def draw(self, rng: np.random.Generator, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        per = batch_size // len(self.subpools)
        pos_parts, neg_parts = [], []
        for idx, (p_sub, n_sub, probs) in enumerate(self.subpools):
            cnt = per if idx < len(self.subpools) - 1 else (batch_size - per * (len(self.subpools) - 1))
            pick = rng.choice(len(p_sub), size=cnt, replace=True, p=probs)
            pos_parts.append(p_sub[pick])
            neg_parts.append(n_sub[pick])
        return np.concatenate(pos_parts), np.concatenate(neg_parts)


def between_segment_variance_share(scores: np.ndarray, event_tr: np.ndarray, seg_tr: np.ndarray, events: list[str]) -> float:
    """计算模型分数方差落在 10min 拍摄段之间的平均比例（人类真值为 0.022–0.031，单图基线为 0.274）。"""
    shares = []
    for ev in events:
        idx = np.flatnonzero(event_tr == ev)
        vals = scores[idx]
        var_tot = float(vals.var())
        if var_tot <= 1e-12:
            continue
        segs = seg_tr[idx]
        means = {s: float(vals[segs == s].mean()) for s in np.unique(segs)}
        between = float(np.mean([(means[s] - float(vals.mean())) ** 2 for s in segs]))
        shares.append(between / var_tot)
    return float(np.mean(shares))


def load_train_abs_pairs(path: Path, pos_of_fp: dict[str, int]) -> list[tuple[int, int, int, str]]:
    """读取 v2 train 横评同屏对（fp_i 优于 fp_j），返回 [(win_idx, lose_idx, dstar, source)]。"""
    out = []
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            fa, fb = row["fp_i"], row["fp_j"]
            if fa in pos_of_fp and fb in pos_of_fp:
                out.append((pos_of_fp[fa], pos_of_fp[fb], int(row["dstar"]), row["source"]))
    return out


def eval_abs_heldout(
    scores_folds: dict[int, np.ndarray],
    folds_held_events: list[list[str]],
    event_tr: np.ndarray,
    abs_pairs: list[tuple[int, int, int, str]],
    min_dstar: int = 1,
) -> float:
    """严格只在两张照片均属于同一留出折（模型训练完全未见）的横评同屏对上评估准确率。"""
    hits = []
    for fold_id, held_evs in enumerate(folds_held_events):
        held_set = set(held_evs)
        sc = scores_folds[fold_id]
        for w_i, l_i, dstar, _ in abs_pairs:
            if dstar >= min_dstar and (event_tr[w_i] in held_set) and (event_tr[l_i] in held_set):
                diff = float(sc[w_i] - sc[l_i])
                hits.append(0.5 if diff == 0.0 else (1.0 if diff > 0.0 else 0.0))
    return float(np.mean(hits)) if hits else float("nan")


def main() -> int:
    """执行迭代 2 五臂三折 × 三种子训练、真构图置换检验与整场融合评估。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--graphs", type=Path, default=CACHE_ROOT / "partition-graphs-v1-train-20261125"
    )
    parser.add_argument(
        "--foundation", type=Path, default=CACHE_ROOT / "native-foundation-v1-train-20261125"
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

    graph_fps = json.loads((args.graphs / "fingerprints.json").read_text(encoding="utf-8"))
    g_row_of = {fp: idx for idx, fp in enumerate(graph_fps)}
    order = np.array([g_row_of[fp] for fp in train_fps], dtype=np.int64)

    node_tokens_np = np.load(args.graphs / "node_tokens.f16.npy")[order]
    node_geom_np = np.load(args.graphs / "node_geom.f32.npy")[order]
    node_cv_np = np.load(args.graphs / "node_cv.f32.npy")[order]
    node_valid_np = np.load(args.graphs / "node_valid.bool.npy")[order]
    rigid_np = np.load(args.graphs / "rigid_features.f32.npy")[order]
    geom_att_np = np.load(args.foundation / "geom_attitude.f32.npy")[order]

    node_geom_shuf_np = permute_spatial_geom(node_geom_np, node_valid_np, SHUFFLE_SEED)
    global_phys_raw = build_clean_global_phys(rigid_np, geom_att_np)

    tiers_tr = tiers_all[train_global_idx]
    event_tr = event_all[train_global_idx]
    seg_tr = seg_all[train_global_idx]
    dino_tr = (features["dino"][train_global_idx] / np.sqrt(384.0)).astype(np.float32)

    times_map = capture_seconds(args.db)
    times_tr = np.array([times_map[fp] for fp in train_fps], dtype=np.float64)

    # 复现正式单图四档基线
    base_probs_tr = baseline_oof(features, tiers_all, event_all, train_events)[train_global_idx]
    base_exp_tier = (base_probs_tr * np.arange(4)[None, :]).sum(axis=1)

    # 同段相似边 (cos>=0.88) 与同段滑窗重构图边 ([-10,+10], cos<0.88)
    sim_l, sim_r, sim_cos = similar_edges(segments_of(np.arange(len(train_fps)), seg_tr), dino_tr)
    strata = audit_and_classify_pairs(sim_l, sim_r, sim_cos, tiers_tr, rigid_np, geom_att_np)
    win_l, win_r, win_cos = build_within_segment_window_pairs(seg_tr, times_tr, dino_tr, tiers_tr, window_radius=10)
    print(f"Pairs ready: sim_088={len(sim_l)}, window_lt088={len(win_l)}", flush=True)

    # 搬运轻量图张量常驻显存 (~260MB)
    tok_gpu = torch.from_numpy(node_tokens_np).cuda()
    unit_tok_gpu = F.normalize(tok_gpu.float(), dim=-1)
    valid_gpu = torch.from_numpy(node_valid_np).cuda()

    folds = [train_events[fold::3] for fold in range(3)]
    n_tr = len(train_fps)
    oof_scores = {arm: np.zeros((len(SEEDS), n_tr), dtype=np.float32) for arm in ARMS}
    fold_full_preds = {arm: {} for arm in ARMS}  # 供同折双留出 abs_pairs 评估与拟合诊断
    fit_pair_acc = defaultdict(list)

    started = time.monotonic()
    for fold_id, held_events in enumerate(folds):
        fit_events = [e for e in train_events if e not in held_events]
        fit_mask = np.isin(event_tr, fit_events)
        held_rows = np.flatnonzero(np.isin(event_tr, held_events))

        # 1) 拟合折内无标签球面 K-Means 原型提取
        centers = fit_spherical_kmeans(tok_gpu[fit_mask], valid_gpu[fit_mask], PROTO_K, seed=2026 + fold_id)
        proto_roles_gpu = compute_proto_roles(tok_gpu, valid_gpu, centers)  # [N, 24, 25]

        # 2) 拟合折内标准化节点几何/CV与全局物理量
        v_fit = node_valid_np[fit_mask]
        g_mu = node_geom_np[fit_mask][v_fit].mean(axis=0).astype(np.float32)
        g_sd = np.maximum(node_geom_np[fit_mask][v_fit].std(axis=0), 1e-5).astype(np.float32)
        # is_island (col 0) 保持 0/1 原值不缩放
        g_mu[0], g_sd[0] = 0.0, 1.0

        c_mu = node_cv_np[fit_mask][v_fit].mean(axis=0).astype(np.float32)
        c_sd = np.maximum(node_cv_np[fit_mask][v_fit].std(axis=0), 1e-5).astype(np.float32)

        gp_mu = global_phys_raw[fit_mask].mean(axis=0, keepdims=True)
        gp_sd = np.maximum(global_phys_raw[fit_mask].std(axis=0, keepdims=True), 1e-5)
        gp_mu[0, :2], gp_sd[0, :2] = 0.0, 1.0  # is_portrait, has_accel

        geom_norm_gpu = torch.from_numpy((((node_geom_np - g_mu) / g_sd) * node_valid_np[..., None]).astype(np.float32)).cuda()
        geom_shuf_norm_gpu = torch.from_numpy((((node_geom_shuf_np - g_mu) / g_sd) * node_valid_np[..., None]).astype(np.float32)).cuda()
        cv_norm_gpu = torch.from_numpy((((node_cv_np - c_mu) / c_sd) * node_valid_np[..., None]).astype(np.float32)).cuda()

        geom_raw_gpu = torch.from_numpy(node_geom_np).cuda()
        geom_shuf_raw_gpu = torch.from_numpy(node_geom_shuf_np).cuda()
        cv_raw_gpu = torch.from_numpy(node_cv_np).cuda()
        gp_norm_gpu = torch.from_numpy(((global_phys_raw - gp_mu) / gp_sd).astype(np.float32)).cuda()

        sampler = BalancedSegmentSampler(
            sim_l, sim_r, strata["phys_equivalent"], win_l, win_r, tiers_tr, event_tr, fit_events
        )

        # 抽一批固定拟合对用于记录拟合集准确率（诊断是否背题）
        diag_rng = np.random.default_rng(999 + fold_id)
        fit_diag_pos, fit_diag_neg = sampler.draw(diag_rng, 2048)

        for arm in ARMS:
            is_raw384 = arm == "part_raw384"
            inc_phys = arm != "part_no_phys"
            inc_role = arm != "part_no_role"

            cur_geom_norm = geom_shuf_norm_gpu if arm == "part_shuffle_geom" else geom_norm_gpu
            cur_geom_raw = geom_shuf_raw_gpu if arm == "part_shuffle_geom" else geom_raw_gpu
            cur_cv_norm = cv_norm_gpu if inc_phys else torch.zeros_like(cv_norm_gpu)
            cur_cv_raw = cv_raw_gpu if inc_phys else torch.zeros_like(cv_raw_gpu)
            cur_gp = gp_norm_gpu.clone()
            if not inc_phys:
                cur_gp[:, 1:] = 0.0  # 仅保留 is_portrait

            cur_roles_in = tok_gpu if is_raw384 else (proto_roles_gpu if inc_role else torch.zeros_like(proto_roles_gpu))
            role_dim = PROTO_K + 1

            fold_seed_all_preds = np.zeros((len(SEEDS), n_tr), dtype=np.float32)

            for s_slot, seed in enumerate(SEEDS):
                torch.manual_seed(2000 * fold_id + 100 * s_slot + seed)
                rng = np.random.default_rng(2000 * fold_id + 100 * s_slot + seed)
                net = PartitionCompNet(
                    role_dim=role_dim,
                    geom_dim=node_geom_np.shape[-1],
                    cv_dim=node_cv_np.shape[-1],
                    global_dim=global_phys_raw.shape[-1],
                    raw384=is_raw384,
                ).cuda()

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
                    u_b = net(
                        cur_roles_in[idx_b],
                        cur_geom_norm[idx_b],
                        cur_geom_raw[idx_b],
                        cur_cv_norm[idx_b],
                        cur_cv_raw[idx_b],
                        unit_tok_gpu[idx_b],
                        valid_gpu[idx_b],
                        cur_gp[idx_b],
                        include_phys=inc_phys,
                    )
                    u_pos, u_neg = u_b[: len(p_i)], u_b[len(p_i) :]
                    loss = F.softplus(-(u_pos - u_neg)).mean()

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                    sched.step()

                net.eval()
                with torch.no_grad():
                    all_p = np.empty(n_tr, dtype=np.float32)
                    for st in range(0, n_tr, 512):
                        sl = torch.arange(st, min(n_tr, st + 512), device="cuda", dtype=torch.long)
                        all_p[st : st + len(sl)] = (
                            net(
                                cur_roles_in[sl],
                                cur_geom_norm[sl],
                                cur_geom_raw[sl],
                                cur_cv_norm[sl],
                                cur_cv_raw[sl],
                                unit_tok_gpu[sl],
                                valid_gpu[sl],
                                cur_gp[sl],
                                include_phys=inc_phys,
                            )
                            .cpu()
                            .numpy()
                        )
                    fold_seed_all_preds[s_slot] = all_p
                    oof_scores[arm][s_slot, held_rows] = all_p[held_rows]
                    fit_pair_acc[arm].append(float((all_p[fit_diag_pos] > all_p[fit_diag_neg]).mean()))

            fold_full_preds[arm][fold_id] = fold_seed_all_preds.mean(axis=0)

        print(f"  finished fold {fold_id + 1}/3 in {time.monotonic() - started:.1f}s", flush=True)

    mean_oof = {arm: oof_scores[arm].mean(axis=0) for arm in ARMS}
    z_oof = {}
    for arm, sc in mean_oof.items():
        z = np.empty_like(sc)
        for ev in train_events:
            m = event_tr == ev
            z[m] = (sc[m] - sc[m].mean()) / max(float(sc[m].std()), 1e-5)
        z_oof[arm] = z

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out / "oof_partition_comp_scores.npz",
        fingerprints=np.array(train_fps),
        **{f"{arm}_seeds": oof_scores[arm] for arm in ARMS},
        **{f"{arm}_mean": mean_oof[arm] for arm in ARMS},
        **{f"{arm}_z": z_oof[arm] for arm in ARMS},
    )

    # ==================== Stage A: 单模型构图与跨窗全面判读 ====================
    pos_of_fp = {fp: idx for idx, fp in enumerate(train_fps)}
    golden_rows = pair_rows(read_groups(args.dataset), pos_of_fp, event_tr, set(train_events))
    g_win = np.array([r["winner"] for r in golden_rows], dtype=np.int64)
    g_los = np.array([r["loser"] for r in golden_rows], dtype=np.int64)
    g_gap = np.array([r["gap"] for r in golden_rows], dtype=np.int64)
    g_ev = np.array([r["event"] for r in golden_rows])

    # 同段 cos>=0.88 跨档对（全体 & 1-3★ 审美构图对）
    cross_088 = tiers_tr[sim_l] != tiers_tr[sim_r]
    sl_c, sr_c = sim_l[cross_088], sim_r[cross_088]
    w_088 = np.where(tiers_tr[sl_c] > tiers_tr[sr_c], sl_c, sr_c)
    l_088 = np.where(tiers_tr[sl_c] > tiers_tr[sr_c], sr_c, sl_c)
    ev_088 = event_tr[w_088]
    aes_088 = tiers_tr[l_088] >= 1  # 6608 对 1-3★ 纯审美构图对

    # 同段 [-10,+10] cos<0.88 变焦/横竖重构图对（全体 & 1-3★）
    w_win = np.where(tiers_tr[win_l] > tiers_tr[win_r], win_l, win_r)
    l_win = np.where(tiers_tr[win_l] > tiers_tr[win_r], win_r, win_l)
    ev_win = event_tr[w_win]
    aes_win = tiers_tr[l_win] >= 1

    # 跨场同屏盲评 abs_pairs（严格双留出折）
    abs_pairs_tr = load_train_abs_pairs(
        AUDIT_PIPELINE_ROOT / "abs_pairs_v2_sessions_20260924/pairs_train.csv", pos_of_fp
    )

    stage_a = {}
    all_eval_scores = {"baseline_joint_exp": base_exp_tier, **mean_oof}
    for name, sc in all_eval_scores.items():
        ap3_ev = {
            ev: binary_ranking(tiers_tr[event_tr == ev] >= 3, sc[event_tr == ev])["ap"] for ev in train_events
        }
        ap1_ev = {
            ev: binary_ranking(tiers_tr[event_tr == ev] >= 1, sc[event_tr == ev])["ap"] for ev in train_events
        }
        entry = {
            "fit_pair_acc_mean": float(np.mean(fit_pair_acc[name])) if name in fit_pair_acc else None,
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
            # baseline_joint_exp 已是严格三折 OOF，同折内对直接取其 OOF 分即可
            b_folds = {fid: base_exp_tier for fid in range(3)}
            entry["abs_heldout_all"] = eval_abs_heldout(b_folds, folds, event_tr, abs_pairs_tr, min_dstar=1)
            entry["abs_heldout_dstar_ge2"] = eval_abs_heldout(b_folds, folds, event_tr, abs_pairs_tr, min_dstar=2)
        stage_a[name] = entry

    # 关键单变量受控配对差
    key_tasks = ("golden_all", "golden_gap_1", "golden_gap_2", "golden_gap_ge3", "sim088_all", "sim088_aes_1to3", "win_lt088_all")
    ablation_diffs = {}
    for task in key_tasks:
        ablation_diffs[task] = {
            "full_minus_shuffle_geom": paired_event_diff(stage_a["part_full"][task], stage_a["part_shuffle_geom"][task]),
            "full_minus_no_phys": paired_event_diff(stage_a["part_full"][task], stage_a["part_no_phys"][task]),
            "full_minus_no_role": paired_event_diff(stage_a["part_full"][task], stage_a["part_no_role"][task]),
            "full_minus_raw384": paired_event_diff(stage_a["part_full"][task], stage_a["part_raw384"][task]),
            "full_minus_baseline": paired_event_diff(stage_a["part_full"][task], stage_a["baseline_joint_exp"][task]),
        }

    # ==================== Stage B: 与单图视觉语义基线有序倾斜融合 ====================
    def eval_probs4(probs4: np.ndarray) -> dict:
        ap = {1: {}, 2: {}, 3: {}}
        rand = {1: [], 2: [], 3: []}
        rec4 = []
        for ev in train_events:
            m = event_tr == ev
            t_ev, p_ev = tiers_tr[m], probs4[m]
            for thr in (1, 2, 3):
                r = binary_ranking(t_ev >= thr, p_ev[:, thr:].sum(axis=1))
                ap[thr][ev] = r["ap"]
                rand[thr].append(r["random_ap"])
            pred_c = np.argmax(p_ev, axis=1)
            rec4.append(float(np.mean([float((pred_c[t_ev == c] == c).mean()) for c in range(4) if np.any(t_ev == c)])))
        exp_sc = (probs4 * np.arange(4)[None, :]).sum(axis=1)
        return {
            "ap_ge1": float(np.mean(list(ap[1].values()))),
            "ap_ge2": float(np.mean(list(ap[2].values()))),
            "ap_ge3": float(np.mean(list(ap[3].values()))),
            "random_ap_ge1": float(np.mean(rand[1])),
            "random_ap_ge2": float(np.mean(rand[2])),
            "random_ap_ge3": float(np.mean(rand[3])),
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
        for held_events in folds:
            fit_evs = [e for e in train_events if e not in held_events]
            best_g, best_obj = 0.0, -1.0
            for g_val in gammas:
                cand_p = tilt(base_probs_tr, z_oof[arm], g_val)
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

    # 预登记闸门自动判读
    true_comp_pass = bool(
        ablation_diffs["sim088_aes_1to3"]["full_minus_shuffle_geom"]["event_bootstrap95"][0] > 0.0
        or ablation_diffs["golden_all"]["full_minus_shuffle_geom"]["event_bootstrap95"][0] > 0.0
        or ablation_diffs["win_lt088_all"]["full_minus_shuffle_geom"]["event_bootstrap95"][0] > 0.0
    )
    fb_full = stage_b_fusions["part_full"]
    stage_b_pass = bool(
        fb_full["ap3_diff_vs_base"]["event_bootstrap95"][0] > 0.0
        and fb_full["balanced_recall_4tier"] >= base_stage_b["balanced_recall_4tier"] - 0.002
    )

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out / "oof_partition_comp_scores.npz",
        fingerprints=np.array(train_fps),
        **{f"{arm}_seeds": oof_scores[arm] for arm in ARMS},
        **{f"{arm}_mean": mean_oof[arm] for arm in ARMS},
        **{f"{arm}_z": z_oof[arm] for arm in ARMS},
    )

    report = {
        "experiment": "iter2_partition_comp_20261125",
        "scope": "v2 train 14 events 3-fold OOF only; golden 100% unseen; val/test untouched",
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
            "graphs_identity_sha256": digest(args.graphs / "identity.json"),
            "foundation_identity_sha256": digest(args.foundation / "identity.json"),
            "script_sha256": digest(Path(__file__)),
            "elapsed_seconds": round(time.monotonic() - started, 2),
        },
    }
    write_json(args.out / "report.json", report)

    print("\n=== ITERATION 2 STAGE A (STANDALONE) ===", flush=True)
    for k in ("baseline_joint_exp", *ARMS):
        r = stage_a[k]
        fit_s = f"{r['fit_pair_acc_mean']:.3f}" if r["fit_pair_acc_mean"] is not None else "  -  "
        print(
            f"{k:19s} | fit={fit_s} | seg_var={r['between_segment_variance_share']:.3f} "
            f"| golden={r['golden_all']['event_macro']:.4f} (g1={r['golden_gap_1']['event_macro']:.4f}, g3={r['golden_gap_ge3']['event_macro']:.4f}) "
            f"| sim1-3={r['sim088_aes_1to3']['event_macro']:.4f} | win<88={r['win_lt088_all']['event_macro']:.4f} "
            f"| abs_d2={r['abs_heldout_dstar_ge2']:.4f} | AP3={r['standalone_ap_ge3']:.4f}",
            flush=True,
        )

    print("\n=== ITERATION 2 STAGE B (FUSED WITH JOINT BASELINE) ===", flush=True)
    print(
        f"{'baseline_joint':19s} | AP1={base_stage_b['ap_ge1']:.4f} | AP2={base_stage_b['ap_ge2']:.4f} "
        f"| AP3={base_stage_b['ap_ge3']:.4f} | rec4={base_stage_b['balanced_recall_4tier']:.4f} "
        f"| golden={base_stage_b['golden_all']['event_macro']:.4f} | sim1-3={base_stage_b['sim088_aes_1to3']['event_macro']:.4f}",
        flush=True,
    )
    for arm in ARMS:
        fb = stage_b_fusions[arm]
        ci = fb["ap3_diff_vs_base"]["event_bootstrap95"]
        print(
            f"fused+{arm:13s} | AP1={fb['ap_ge1']:.4f} | AP2={fb['ap_ge2']:.4f} "
            f"| AP3={fb['ap_ge3']:.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] | rec4={fb['balanced_recall_4tier']:.4f} "
            f"| golden={fb['golden_all']['event_macro']:.4f} | sim1-3={fb['sim088_aes_1to3']['event_macro']:.4f}",
            flush=True,
        )
    print(f"Gates: true_comp={true_comp_pass}, stage_b={stage_b_pass}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
