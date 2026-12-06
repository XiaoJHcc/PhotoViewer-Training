"""迭代 3：严格嵌套样本外交叉融合单图模型 u(x) + 可微三轮渐进 [-10,+10] 锦标赛算子双向验证。

预登记见 EXECUTION-LOG.md 2026-11-25「迭代 3」。同时回答两个核心问题（全程仅用 v2 train 14 事件三折 OOF，不开 val/test）：
1. 修复迭代 2B Stage B 的样本内选权偏差：在每个外层拟合折（9–10 事件）内部再做确定性两半事件互评（Inner 2-Fold Event CV），
   使单图视觉基线、原生宽高比 CLS、迭代 1 空间焦点物理分支（tech_no_tie）与迭代 2B 镜像对称构图分支（slot_linear / slot_full）
   全部以严格样本外预测拟合四档校准融合头，检验自训构图+物理通道对整场 AP≥3、四档召回与同段 1–3★ 的真实净增量；
2. 建模并实测 HUMAN.md 的 [-10,+10] 三轮渐进锦标赛机制（ProgTourney10，基于累积存活概率坐标动态扩宽有效比较视野）及
   训练期吸收窗口偏差的 ExplainAway 头，在“原星事件标尺（AP≥3 / 四档召回 / 段间方差）”与“三把破窗标尺（跨场同屏 abs_pairs /
   golden 盲评 / is_retouched 精修 AP）”上双向对比全局视野与局部锦标赛窗口的差异。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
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
from iter1_tech_factor import (
    ContentAwareTechNet,
    TechPairSampler,
    audit_and_classify_pairs,
    build_padded_native_tensors,
    macro_and_ci,
    paired_event_diff,
    score_margin_correct,
)
from iter2_partition_comp import (
    BalancedSegmentSampler,
    between_segment_variance_share,
    build_clean_global_phys,
    build_within_segment_window_pairs,
    eval_abs_heldout,
    load_train_abs_pairs,
)
from iter2b_soft_slot_comp import (
    MirrorCompScorer,
    PROTO_K as SLOT_PROTO_K,
    compute_fold_views,
    fit_patch_kmeans,
)
from scene_comparator import segments_of, similar_edges
from within_scene_audit import capture_seconds

BOOTSTRAP_SEED = 20261125
WINDOW_HALF = 10
KAPPA_WIN = 1.5


def zscore_by_event(values: np.ndarray, event_of: np.ndarray) -> np.ndarray:
    """逐事件无标签均值方差标准化（仅依赖同事件输入分数分布，不读任何标签）。"""
    out = np.empty_like(values, dtype=np.float64)
    for ev in np.unique(event_of):
        m = event_of == ev
        v = values[m].astype(np.float64)
        out[m] = (v - v.mean()) / max(float(v.std()), 1e-5)
    return out


def fit_predict_joint_subset(
    feat_dict: dict[str, np.ndarray],
    native_cls: np.ndarray,
    tiers: np.ndarray,
    event_of: np.ndarray,
    fit_events: list[str],
    pred_mask: np.ndarray,
    use_native_cls: bool = False,
) -> np.ndarray:
    """在指定 fit_events 上拟合类别均衡四档分类头并预测 pred_mask 行。"""
    threadpool_limits(2)
    fit_m = np.isin(event_of, fit_events)
    if use_native_cls:
        # native_cls 单位化后放大至与 corrected_features 同等范数尺度 (~sqrt(384))
        n_norm = native_cls / np.maximum(np.linalg.norm(native_cls, axis=1, keepdims=True), 1e-6) * math.sqrt(384.0)
        x_all = np.concatenate([feat_dict["joint"], n_norm], axis=1)
    else:
        x_all = feat_dict["joint"]
    coef, _ = rb.fit_classifier(x_all[fit_m], tiers[fit_m], event_of[fit_m].tolist(), 0.1, "event_class")
    return rb.predict(x_all[pred_mask], coef)


def train_slot_subset(
    patches_mm: np.ndarray,
    shapes_found: np.ndarray,
    offsets_found: np.ndarray,
    spatial_cv32_found: np.ndarray,
    global_phys_found: np.ndarray,
    order_tr: np.ndarray,
    sim_l: np.ndarray,
    sim_r: np.ndarray,
    phys_eq: np.ndarray,
    win_l: np.ndarray,
    win_r: np.ndarray,
    tiers_tr: np.ndarray,
    event_tr: np.ndarray,
    fit_events: list[str],
    seed_base: int,
) -> tuple[np.ndarray, np.ndarray]:
    """在指定 fit_events 上训练镜像对称构图模型（slot_linear 与 slot_full 三种子均值），返回全 train 预测。"""
    fit_mask_tr = np.isin(event_tr, fit_events)
    fit_rows_found = order_tr[fit_mask_tr]

    centers = fit_patch_kmeans(patches_mm, offsets_found, fit_rows_found, SLOT_PROTO_K, seed=seed_base)
    zo_f, zm_f, _ = compute_fold_views(
        patches_mm, shapes_found, offsets_found, spatial_cv32_found, global_phys_found, centers
    )
    zo_raw, zm_raw = zo_f[order_tr], zm_f[order_tr]
    fit_cat = np.concatenate([zo_raw[fit_mask_tr], zm_raw[fit_mask_tr]], axis=0)
    mu = fit_cat.mean(axis=0, keepdims=True)
    sd = np.maximum(fit_cat.std(axis=0, keepdims=True), 1e-5)
    zo_gpu = torch.from_numpy(((zo_raw - mu) / sd).clip(-8.0, 8.0).astype(np.float32)).cuda()
    zm_gpu = torch.from_numpy(((zm_raw - mu) / sd).clip(-8.0, 8.0).astype(np.float32)).cuda()

    sampler = BalancedSegmentSampler(sim_l, sim_r, phys_eq, win_l, win_r, tiers_tr, event_tr, fit_events)
    outs = {}
    for key, is_lin in (("linear", True), ("full", False)):
        preds = np.zeros((2, len(order_tr)), dtype=np.float32)
        for s_idx in range(2):
            torch.manual_seed(seed_base + 31 * s_idx + (0 if is_lin else 7))
            rng = np.random.default_rng(seed_base + 31 * s_idx + (0 if is_lin else 7))
            net = MirrorCompScorer(zo_gpu.shape[1], linear_only=is_lin).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.25)
            steps = 800
            for st in range(steps):
                p_i, n_i = sampler.draw(rng, 256)
                idx_b = torch.as_tensor(np.concatenate([p_i, n_i]), device="cuda", dtype=torch.long)
                u_b = net(zo_gpu[idx_b], zm_gpu[idx_b])
                loss = F.softplus(-(u_b[: len(p_i)] - u_b[len(p_i) :])).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                preds[s_idx] = net(zo_gpu, zm_gpu).cpu().numpy()
        outs[key] = preds.mean(axis=0)
    return outs["linear"], outs["full"]


def train_tech_no_tie_subset(
    scalars_raw: np.ndarray,
    tokens_gpu: torch.Tensor,
    cv_gpu: torch.Tensor,
    coords_gpu: torch.Tensor,
    mask_gpu: torch.Tensor,
    sim_l: np.ndarray,
    sim_r: np.ndarray,
    sim_cos: np.ndarray,
    tiers_tr: np.ndarray,
    event_tr: np.ndarray,
    phys_eq: np.ndarray,
    clear_tech: np.ndarray,
    fit_events: list[str],
    seed_base: int,
) -> np.ndarray:
    """在指定 fit_events 上训练迭代 1 验证有效的 tech_no_tie 空间焦点物理分支（2 种子均值），返回全 train 预测。"""
    fit_mask = np.isin(event_tr, fit_events)
    mu = scalars_raw[fit_mask].mean(axis=0, keepdims=True)
    sd = np.maximum(scalars_raw[fit_mask].std(axis=0, keepdims=True), 1e-5)
    sc_gpu = torch.from_numpy(((scalars_raw - mu) / sd).astype(np.float32)).cuda()
    fit_ev_to_id = {e: i for i, e in enumerate(fit_events)}
    ev_targets = torch.tensor([fit_ev_to_id.get(e, 0) for e in event_tr.tolist()], device="cuda", dtype=torch.long)

    sampler = TechPairSampler(sim_l, sim_r, sim_cos, tiers_tr, event_tr, phys_eq, clear_tech, fit_events)
    preds = np.zeros((2, len(tiers_tr)), dtype=np.float32)
    steps = 800
    for s_idx in range(2):
        torch.manual_seed(seed_base + 53 * s_idx)
        rng = np.random.default_rng(seed_base + 53 * s_idx)
        net = ContentAwareTechNet(scalars_raw.shape[1], len(fit_events), spatial=True).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-2)
        net.train()
        for st in range(steps):
            p_i, n_i = sampler.sample_contrast(rng, 256)
            pair_idx = torch.as_tensor(np.concatenate([p_i, n_i]), device="cuda", dtype=torch.long)
            grl_a = 0.15 * min(1.0, st / (steps * 0.5))
            out_b, ev_log = net(sc_gpu[pair_idx], tokens_gpu[pair_idx], cv_gpu[pair_idx], coords_gpu[pair_idx], mask_gpu[pair_idx], grl_alpha=grl_a)
            loss = F.softplus(-(out_b[: len(p_i)] - out_b[len(p_i) :])).mean()
            if ev_log is not None:
                loss = loss + F.cross_entropy(ev_log, ev_targets[pair_idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            arr = np.empty(len(tiers_tr), dtype=np.float32)
            for start in range(0, len(tiers_tr), 256):
                sl = torch.arange(start, min(len(tiers_tr), start + 256), device="cuda", dtype=torch.long)
                arr[start : start + len(sl)] = net(sc_gpu[sl], tokens_gpu[sl], cv_gpu[sl], coords_gpu[sl], mask_gpu[sl], grl_alpha=0.0)[0].cpu().numpy()
            preds[s_idx] = arr
    return preds.mean(axis=0)


def fit_calibrated_combiner(
    base_probs: np.ndarray,
    extra_cols: np.ndarray,
    tiers: np.ndarray,
    event_of: np.ndarray,
    fit_events: list[str],
) -> np.ndarray:
    """在样本外内层预测上拟合极低维四档校准组合器：log P'(c) = τ * log P_base(c) + X_extra @ W_c + b_c。"""
    m = np.isin(event_of, fit_events)
    log_p = np.log(np.clip(base_probs[m], 1e-7, 1.0))
    x = extra_cols[m]  # [N_fit, K]
    y = tiers[m]
    ev = event_of[m]

    # 事件内类别等权样本权重（对齐 rating_baseline event_class 口径）
    sample_w = np.zeros(len(y), dtype=np.float64)
    for e in fit_events:
        em = ev == e
        present = [c for c in range(4) if np.any(em & (y == c))]
        for c in present:
            cm = em & (y == c)
            sample_w[cm] = 1.0 / (len(fit_events) * len(present) * int(cm.sum()))

    k = x.shape[1]
    # 参数布局: tau (1) + W (k x 4) + bias (4)
    init = np.zeros(1 + k * 4 + 4, dtype=np.float64)
    init[0] = 1.0

    def obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        tau = params[0]
        w = params[1 : 1 + k * 4].reshape(k, 4)
        b = params[1 + k * 4 :]
        logits = tau * log_p + x @ w + b[None, :]
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / ex.sum(axis=1, keepdims=True)

        nll = -float(np.sum(sample_w * np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0))))
        reg = 0.05 * float(np.sum(w * w)) + 0.02 * float((tau - 1.0) ** 2)

        diff = probs.copy()
        diff[np.arange(len(y)), y] -= 1.0
        diff *= sample_w[:, None]
        g_tau = float(np.sum(diff * log_p)) + 0.04 * (tau - 1.0)
        g_w = x.T @ diff + 0.10 * w
        g_b = diff.sum(axis=0)
        grad = np.concatenate([[g_tau], g_w.ravel(), g_b])
        return nll + reg, grad

    res = minimize(obj, init, jac=True, method="L-BFGS-B")
    return res.x


def apply_combiner(base_probs: np.ndarray, extra_cols: np.ndarray, params: np.ndarray) -> np.ndarray:
    """应用已拟合的低维四档校准组合器输出概率 [N, 4]。"""
    k = extra_cols.shape[1]
    tau = params[0]
    w = params[1 : 1 + k * 4].reshape(k, 4)
    b = params[1 + k * 4 :]
    log_p = np.log(np.clip(base_probs, 1e-7, 1.0))
    logits = tau * log_p + extra_cols @ w + b[None, :]
    logits -= logits.max(axis=1, keepdims=True)
    ex = np.exp(logits)
    return ex / ex.sum(axis=1, keepdims=True)


def cum_logits_from_probs(probs4: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从四档概率反解三个晋级累计边界的 logit: s1=logit P(>=1), s2=logit P(>=2), s3=logit P(>=3)。"""
    eps = 1e-6
    p1 = np.clip(probs4[:, 1:].sum(axis=1), eps, 1.0 - eps)
    p2 = np.clip(probs4[:, 2:].sum(axis=1), eps, 1.0 - eps)
    p3 = np.clip(probs4[:, 3], eps, 1.0 - eps)
    logit = lambda p: np.log(p / (1.0 - p))
    return logit(p1), logit(p2), logit(p3)


def probs_from_cum_logits(s1: np.ndarray, s2: np.ndarray, s3: np.ndarray) -> np.ndarray:
    """从三个晋级累计 logit 单调还原合法的四档概率 [N, 4]。"""
    sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    c1 = sig(s1)
    c2 = np.minimum(c1, sig(s2))
    c3 = np.minimum(c2, sig(s3))
    p0 = 1.0 - c1
    p1 = c1 - c2
    p2 = c2 - c3
    p3 = c3
    out = np.stack([p0, p1, p2, p3], axis=1)
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-8)


def apply_progressive_tournament_np(
    probs4: np.ndarray,
    event_of: np.ndarray,
    times_sec: np.ndarray,
    alphas: tuple[float, float, float],
    surv_shifts: tuple[float, float],
    progressive: bool = True,
) -> np.ndarray:
    """在每个事件内部按拍摄时间序执行可微 [-10,+10] 锦标赛算子（progressive=True 三轮扩窗；False 固定±10滑窗）。"""
    a1, a2, a3 = alphas
    sh1, sh2 = surv_shifts
    s1_all, s2_all, s3_all = cum_logits_from_probs(probs4)
    out = np.empty_like(probs4)
    sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    for ev in np.unique(event_of):
        idx = np.flatnonzero(event_of == ev)
        order = np.argsort(times_sec[idx], kind="stable")
        seq = idx[order]
        m = len(seq)
        if m <= 1:
            out[seq] = probs4[seq]
            continue

        s1, s2, s3 = s1_all[seq], s2_all[seq], s3_all[seq]
        pos = np.arange(m, dtype=np.float64)
        raw_dist = np.abs(pos[:, None] - pos[None, :])
        not_self = 1.0 - np.eye(m, dtype=np.float64)

        # 第 1 轮：原始前后 10 张邻域
        w1 = (raw_dist <= WINDOW_HALF).astype(np.float64) * not_self
        mu1 = (w1 @ s1) / np.maximum(w1.sum(axis=1), 1.0)
        # 注意减去全事件均值偏移使整体校准零点不因减去局部均值而漂移
        rel1 = s1 - a1 * (mu1 - float(s1.mean()))

        if not progressive:
            mu2 = (w1 @ s2) / np.maximum(w1.sum(axis=1), 1.0)
            mu3 = (w1 @ s3) / np.maximum(w1.sum(axis=1), 1.0)
            rel2 = s2 - a2 * (mu2 - float(s2.mean()))
            rel3 = s3 - a3 * (mu3 - float(s3.mean()))
            out[seq] = probs_from_cum_logits(rel1, rel2, rel3)
            continue

        # 存活概率校准（匹配真实晋级密度 ~48% / ~25%，使累积存活距离精确对应第 2、3 轮的人眼 20 张窗口）
        q1 = sig(rel1 + sh1)
        c_pos1 = np.cumsum(q1)
        c_dist1 = np.abs(c_pos1[:, None] - c_pos1[None, :])
        w2 = (q1[None, :] * sig(KAPPA_WIN * (WINDOW_HALF + 0.5 - c_dist1))) * not_self
        mu2 = (w2 @ s2) / np.maximum(w2.sum(axis=1), 1e-5)
        rel2 = s2 - a2 * (mu2 - float(s2.mean()))

        q2 = np.minimum(q1, sig(rel2 + sh2))
        c_pos2 = np.cumsum(q2)
        c_dist2 = np.abs(c_pos2[:, None] - c_pos2[None, :])
        w3 = (q2[None, :] * sig(KAPPA_WIN * (WINDOW_HALF + 0.5 - c_dist2))) * not_self
        mu3 = (w3 @ s3) / np.maximum(w3.sum(axis=1), 1e-5)
        rel3 = s3 - a3 * (mu3 - float(s3.mean()))

        out[seq] = probs_from_cum_logits(rel1, rel2, rel3)
    return out


def calibrate_survival_shifts(probs4: np.ndarray, tiers: np.ndarray, fit_mask: np.ndarray) -> tuple[float, float]:
    """在拟合事件上对齐第 1、2 轮平均晋级率（仅标定累积存活坐标密度，2 个标量平移）。"""
    s1, s2, _ = cum_logits_from_probs(probs4[fit_mask])
    target1 = float((tiers[fit_mask] >= 1).mean())
    target2 = float((tiers[fit_mask] >= 2).mean())
    sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    def solve_shift(s: np.ndarray, target: float) -> float:
        lo, hi = -5.0, 5.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if float(sig(s + mid).mean()) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    return solve_shift(s1, target1), solve_shift(s2, target2)


def train_explain_away_head(
    x_all: np.ndarray,
    tiers: np.ndarray,
    event_of: np.ndarray,
    times_sec: np.ndarray,
    fit_events: list[str],
    tourney_alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """训练期套上可微渐进 [-10,+10] 锦标赛观测层拟合原星，吸收局部窗口松紧水分，返回全集底层纯净概率与套赛制概率。"""
    fit_evs_data = []
    for ev in fit_events:
        idx = np.flatnonzero(event_of == ev)
        idx = idx[np.argsort(times_sec[idx], kind="stable")]
        y_ev = tiers[idx]
        # 事件内类别等权
        w_ev = np.zeros(len(y_ev), dtype=np.float32)
        present = [c for c in range(4) if np.any(y_ev == c)]
        for c in present:
            cm = y_ev == c
            w_ev[cm] = 1.0 / (len(fit_events) * len(present) * int(cm.sum()))
        pos = np.arange(len(idx), dtype=np.float32)
        raw_d = (np.abs(pos[:, None] - pos[None, :]) <= WINDOW_HALF).astype(np.float32) * (
            1.0 - np.eye(len(idx), dtype=np.float32)
        )
        fit_evs_data.append(
            (
                torch.from_numpy(x_all[idx]).cuda(),
                torch.from_numpy(y_ev).cuda().long(),
                torch.from_numpy(w_ev).cuda(),
                torch.from_numpy(raw_d).cuda(),
                float((y_ev >= 1).mean()),
                float((y_ev >= 2).mean()),
            )
        )

    dim = x_all.shape[1]
    torch.manual_seed(20261125)
    # 3 个有序晋级累计边界线性头 s1, s2, s3 + 可学习存活偏移
    head = nn.Linear(dim, 3).cuda()
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW([{"params": [head.weight], "weight_decay": 0.12 * 30.0}, {"params": [head.bias], "weight_decay": 0.0}], lr=8e-3)

    for _ in range(350):
        total_loss = torch.tensor(0.0, device="cuda")
        for x_ev, y_ev, w_ev, w1_mat, r1_tgt, r2_tgt in fit_evs_data:
            s = head(x_ev)  # [M, 3] -> s1, s2, s3
            s1, s2, s3 = s[:, 0], s[:, 1], s[:, 2]
            m = len(x_ev)
            not_self = 1.0 - torch.eye(m, device="cuda")

            mu1 = (w1_mat @ s1) / w1_mat.sum(dim=1).clamp_min(1.0)
            rel1 = s1 - tourney_alpha * (mu1 - s1.mean())

            # 用无梯度偏移对齐存活坐标密度以稳定训练
            with torch.no_grad():
                sh1 = math.log(max(r1_tgt, 0.05) / max(1.0 - r1_tgt, 0.05)) - float(rel1.mean().item())
            q1 = torch.sigmoid(rel1 + sh1)
            c1 = torch.cumsum(q1, dim=0)
            cd1 = torch.abs(c1[:, None] - c1[None, :])
            w2_mat = (q1[None, :] * torch.sigmoid(KAPPA_WIN * (WINDOW_HALF + 0.5 - cd1))) * not_self
            mu2 = (w2_mat @ s2) / w2_mat.sum(dim=1).clamp_min(1e-5)
            rel2 = s2 - tourney_alpha * (mu2 - s2.mean())

            with torch.no_grad():
                sh2 = math.log(max(r2_tgt, 0.03) / max(1.0 - r2_tgt, 0.03)) - float(rel2.mean().item())
            q2 = torch.minimum(q1, torch.sigmoid(rel2 + sh2))
            c2 = torch.cumsum(q2, dim=0)
            cd2 = torch.abs(c2[:, None] - c2[None, :])
            w3_mat = (q2[None, :] * torch.sigmoid(KAPPA_WIN * (WINDOW_HALF + 0.5 - cd2))) * not_self
            mu3 = (w3_mat @ s3) / w3_mat.sum(dim=1).clamp_min(1e-5)
            rel3 = s3 - tourney_alpha * (mu3 - s3.mean())

            # 三个累计二元交叉熵之和（天然有序且不湮灭 1★ 档！）
            b1 = F.binary_cross_entropy_with_logits(rel1, (y_ev >= 1).float(), reduction="none")
            b2 = F.binary_cross_entropy_with_logits(rel2, (y_ev >= 2).float(), reduction="none")
            b3 = F.binary_cross_entropy_with_logits(rel3, (y_ev >= 3).float(), reduction="none")
            total_loss = total_loss + ((b1 + b2 + b3) * w_ev).sum()

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        s_all = head(torch.from_numpy(x_all).cuda()).cpu().numpy()
    intrinsic_probs = probs_from_cum_logits(s_all[:, 0], s_all[:, 1], s_all[:, 2])
    sh1_f, sh2_f = calibrate_survival_shifts(intrinsic_probs, tiers, np.isin(event_of, fit_events))
    tourney_probs = apply_progressive_tournament_np(
        intrinsic_probs, event_of, times_sec, (tourney_alpha, tourney_alpha, tourney_alpha), (sh1_f, sh2_f), progressive=True
    )
    return intrinsic_probs, tourney_probs


def main() -> int:
    """运行严格嵌套内层交叉选权融合与四类上下文/锦标赛算子双向评估。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--foundation", type=Path, default=CACHE_ROOT / "native-foundation-v1-train-20261125"
    )
    parser.add_argument(
        "--packed-cv", type=Path, default=TRAIN_PIPELINE_ROOT / "iter1_tech_factor_20261125/packed_cv_train.npz"
    )
    parser.add_argument(
        "--iter1-oof", type=Path, default=TRAIN_PIPELINE_ROOT / "iter1_tech_factor_20261125/oof_tech_scores.npz"
    )
    parser.add_argument(
        "--iter2b-oof", type=Path, default=TRAIN_PIPELINE_ROOT / "iter2b_soft_slot_comp_20261125/oof_soft_slot_scores.npz"
    )
    parser.add_argument("--db", type=Path, default=PHOTOS_DB)
    parser.add_argument("--dataset", type=Path, default=ANNOTATION_ROOT)
    parser.add_argument("--branch-cache", type=Path, default=None, help="可选复用已算好的嵌套内层与外层分支预测 npz")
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
    n_tr = len(train_fps)
    train_events = sorted(
        set(event_all[train_global_idx].tolist()),
        key=lambda ev: hashlib.sha256(("20260926:" + ev).encode()).hexdigest(),
    )

    tiers_tr = tiers_all[train_global_idx]
    event_tr = event_all[train_global_idx]
    seg_tr = seg_all[train_global_idx]
    dino_tr = (features["dino"][train_global_idx] / np.sqrt(384.0)).astype(np.float32)

    found_fps = json.loads((args.foundation / "fingerprints.json").read_text(encoding="utf-8"))
    f_row_of = {fp: idx for idx, fp in enumerate(found_fps)}
    order_tr = np.array([f_row_of[fp] for fp in train_fps], dtype=np.int64)

    native_cls_tr = np.load(args.foundation / "native_cls.f32.npy")[order_tr]
    geom_att_found = np.load(args.foundation / "geom_attitude.f32.npy")
    shapes_found = np.load(args.foundation / "grid_shapes.i16.npy")
    offsets_found = np.load(args.foundation / "grid_offsets.i64.npy")
    patches_mm = np.load(args.foundation / "patches.f16.npy", mmap_mode="r")

    with np.load(args.packed_cv, allow_pickle=False) as arc:
        spatial_cv32_found = arc["spatial_planes"].astype(np.float32)
        rigid_found = arc["rigid_features"].astype(np.float32)

    global_phys_found = build_clean_global_phys(rigid_found, geom_att_found)
    rigid_tr = rigid_found[order_tr]
    geom_att_tr = geom_att_found[order_tr]
    scalars_iter1_tr = np.concatenate([rigid_tr, geom_att_tr], axis=1)

    print("Preparing native tensors on GPU for inner-CV tech_no_tie...", flush=True)
    tok_f, cv_f, _, coord_f, mask_f = build_padded_native_tensors(args.foundation, spatial_cv32_found)
    tokens_gpu = tok_f[order_tr].cuda()
    cv_gpu = cv_f[order_tr].cuda()
    coords_gpu = coord_f[order_tr].cuda()
    mask_gpu = mask_f[order_tr].cuda()
    del tok_f, cv_f, coord_f, mask_f

    times_map = capture_seconds(args.db)
    times_tr = np.array([times_map[fp] for fp in train_fps], dtype=np.float64)

    conn = sqlite3.connect(f"file:{Path(args.db).as_posix()}?mode=ro", uri=True)
    ret_map = dict(conn.execute("SELECT fingerprint, COALESCE(is_retouched, 0) FROM photos").fetchall())
    conn.close()
    retouched_tr = np.array([int(ret_map.get(fp, 0)) for fp in train_fps], dtype=np.int32)

    sim_l, sim_r, sim_cos = similar_edges(segments_of(np.arange(n_tr), seg_tr), dino_tr)
    strata = audit_and_classify_pairs(sim_l, sim_r, sim_cos, tiers_tr, rigid_tr, geom_att_tr)
    win_l, win_r, _ = build_within_segment_window_pairs(seg_tr, times_tr, dino_tr, tiers_tr, window_radius=10)

    # 读取迭代 1 与迭代 2B 已经严格按外层三折算好的留出预测（用于外层 held_events 推断）
    outer_tech_nt = np.load(args.iter1_oof)["tech_no_tie_mean"]
    it2b = np.load(args.iter2b_oof)
    outer_slot_lin = it2b["slot_linear_mean"]
    outer_slot_full = it2b["slot_full_mean"]

    folds = [train_events[fold::3] for fold in range(3)]
    features_tr = {"joint": features["joint"][train_global_idx]}

    # 各候选方法的三折 OOF 四档概率与同折全预测（供双留出 abs_pairs 评估）
    methods = (
        "baseline_joint",
        "native_joint_single",
        "clean_self_fused",
        "clean_fixed_win20",
        "clean_prog_tourney10",
        "intrinsic_self_fused",
        "intrinsic_fixed_win20",
        "intrinsic_prog_tourney10",
        "explain_away_joint_global",
        "explain_away_joint_prog_tourney10",
        "explain_away_clean_global",
        "explain_away_clean_prog_tourney10",
        "explain_away_global",
        "explain_away_prog_tourney10",
    )
    oof_probs = {m: np.zeros((n_tr, 4), dtype=np.float64) for m in methods}
    fold_full_scores = {m: {} for m in methods}
    learned_tourney_alphas = []
    learned_combiner_taus = []

    cached_branches = np.load(args.branch_cache, allow_pickle=False) if (args.branch_cache and args.branch_cache.exists()) else None
    branch_cache_out: dict[str, np.ndarray] = {}

    started = time.monotonic()
    for fid, held_events in enumerate(folds):
        fit_events = [e for e in train_events if e not in held_events]
        fit_m = np.isin(event_tr, fit_events)
        held_m = np.isin(event_tr, held_events)
        all_m = np.ones(n_tr, dtype=bool)

        # 1) 外层单图视觉基线与带原生 CLS 基线（预测全集以便评估双留出 abs_pairs，只取 held_m 入 OOF）
        base_all = fit_predict_joint_subset(features_tr, native_cls_tr, tiers_tr, event_tr, fit_events, all_m, use_native_cls=False)
        nat_all = fit_predict_joint_subset(features_tr, native_cls_tr, tiers_tr, event_tr, fit_events, all_m, use_native_cls=True)
        oof_probs["baseline_joint"][held_m] = base_all[held_m]
        oof_probs["native_joint_single"][held_m] = nat_all[held_m]

        # 2) 严格嵌套内层两半事件交叉（Inner 2-Fold Event CV on fit_events ONLY）：消除样本内膨胀！
        inner_halves = [fit_events[::2], fit_events[1::2]]
        inner_base_probs = np.zeros((n_tr, 4), dtype=np.float64)
        inner_nat_probs = np.zeros((n_tr, 4), dtype=np.float64)
        for val_half in inner_halves:
            sub_fit = [e for e in fit_events if e not in val_half]
            val_hm = np.isin(event_tr, val_half)
            inner_base_probs[val_hm] = fit_predict_joint_subset(
                features_tr, native_cls_tr, tiers_tr, event_tr, sub_fit, val_hm, use_native_cls=False
            )
            inner_nat_probs[val_hm] = fit_predict_joint_subset(
                features_tr, native_cls_tr, tiers_tr, event_tr, sub_fit, val_hm, use_native_cls=True
            )

        if cached_branches is not None:
            inner_slot_lin = cached_branches[f"f{fid}_inner_slot_lin"]
            inner_slot_full = cached_branches[f"f{fid}_inner_slot_full"]
            inner_tech_nt = cached_branches[f"f{fid}_inner_tech_nt"]
            full_sl_l = cached_branches[f"f{fid}_full_sl_l"].copy()
            full_sl_f = cached_branches[f"f{fid}_full_sl_f"].copy()
            full_t_nt = cached_branches[f"f{fid}_full_t_nt"].copy()
        else:
            inner_slot_lin = np.zeros(n_tr, dtype=np.float32)
            inner_slot_full = np.zeros(n_tr, dtype=np.float32)
            inner_tech_nt = np.zeros(n_tr, dtype=np.float32)
            for hid, val_half in enumerate(inner_halves):
                sub_fit = [e for e in fit_events if e not in val_half]
                val_hm = np.isin(event_tr, val_half)
                sl_l, sl_f = train_slot_subset(
                    patches_mm, shapes_found, offsets_found, spatial_cv32_found, global_phys_found,
                    order_tr, sim_l, sim_r, strata["phys_equivalent"], win_l, win_r,
                    tiers_tr, event_tr, sub_fit, seed_base=7000 + 100 * fid + 10 * hid,
                )
                inner_slot_lin[val_hm] = sl_l[val_hm]
                inner_slot_full[val_hm] = sl_f[val_hm]
                t_nt = train_tech_no_tie_subset(
                    scalars_iter1_tr, tokens_gpu, cv_gpu, coords_gpu, mask_gpu,
                    sim_l, sim_r, sim_cos, tiers_tr, event_tr, strata["phys_equivalent"], strata["clear_tech_delta"],
                    sub_fit, seed_base=8000 + 100 * fid + 10 * hid,
                )
                inner_tech_nt[val_hm] = t_nt[val_hm]

            # 同时在外层完整 fit_events 上训一份本折外推特征，以供同折双留出 abs_pairs 公平读取
            full_sl_l, full_sl_f = train_slot_subset(
                patches_mm, shapes_found, offsets_found, spatial_cv32_found, global_phys_found,
                order_tr, sim_l, sim_r, strata["phys_equivalent"], win_l, win_r,
                tiers_tr, event_tr, fit_events, seed_base=9000 + 100 * fid,
            )
            full_t_nt = train_tech_no_tie_subset(
                scalars_iter1_tr, tokens_gpu, cv_gpu, coords_gpu, mask_gpu,
                sim_l, sim_r, sim_cos, tiers_tr, event_tr, strata["phys_equivalent"], strata["clear_tech_delta"],
                fit_events, seed_base=9500 + 100 * fid,
            )
            # 在外层 held_m 上优先使用预存的 3 种子高精度留出均值
            full_sl_l[held_m] = outer_slot_lin[held_m]
            full_sl_f[held_m] = outer_slot_full[held_m]
            full_t_nt[held_m] = outer_tech_nt[held_m]

        branch_cache_out[f"f{fid}_inner_slot_lin"] = inner_slot_lin
        branch_cache_out[f"f{fid}_inner_slot_full"] = inner_slot_full
        branch_cache_out[f"f{fid}_inner_tech_nt"] = inner_tech_nt
        branch_cache_out[f"f{fid}_full_sl_l"] = full_sl_l
        branch_cache_out[f"f{fid}_full_sl_f"] = full_sl_f
        branch_cache_out[f"f{fid}_full_t_nt"] = full_t_nt

        # 在严格样本外的 inner 预测上拟合四档校准融合头（对比去 native_cls 的纯净底座 vs 含 native_cls 底座）
        inner_extra = np.stack(
            [
                zscore_by_event(inner_slot_lin, event_tr),
                zscore_by_event(inner_slot_full, event_tr),
                zscore_by_event(inner_tech_nt, event_tr),
            ],
            axis=1,
        )
        outer_extra = np.stack(
            [
                zscore_by_event(full_sl_l, event_tr),
                zscore_by_event(full_sl_f, event_tr),
                zscore_by_event(full_t_nt, event_tr),
            ],
            axis=1,
        )

        comb_params_clean = fit_calibrated_combiner(inner_base_probs, inner_extra, tiers_tr, event_tr, fit_events)
        comb_params_nat = fit_calibrated_combiner(inner_nat_probs, inner_extra, tiers_tr, event_tr, fit_events)
        learned_combiner_taus.append(
            {"clean_tau": round(float(comb_params_clean[0]), 4), "nat_tau": round(float(comb_params_nat[0]), 4)}
        )

        inner_clean_probs = apply_combiner(inner_base_probs, inner_extra, comb_params_clean)
        outer_clean_probs = apply_combiner(base_all, outer_extra, comb_params_clean)
        oof_probs["clean_self_fused"][held_m] = outer_clean_probs[held_m]

        inner_fused_probs = apply_combiner(inner_nat_probs, inner_extra, comb_params_nat)
        outer_fused_probs = apply_combiner(nat_all, outer_extra, comb_params_nat)
        oof_probs["intrinsic_self_fused"][held_m] = outer_fused_probs[held_m]

        # 3) 在内层样本外预测上网格搜索 [-10,+10] 锦标赛竞争强度 alpha（零触碰 held_events！）
        alpha_grid = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75)

        def select_best_alpha(in_probs: np.ndarray, sh_pair: tuple[float, float], progressive_flag: bool) -> tuple[float, float, float]:
            chosen = []
            for r_idx, thr in enumerate((1, 2, 3)):
                best_ak, best_ap = 0.0, -1.0
                for cand_a in alpha_grid:
                    trial_alphas = [0.30, 0.30, 0.30]
                    trial_alphas[r_idx] = cand_a
                    p_trial = apply_progressive_tournament_np(
                        in_probs[fit_m],
                        event_tr[fit_m],
                        times_tr[fit_m],
                        tuple(trial_alphas),
                        sh_pair,
                        progressive=progressive_flag,
                    )
                    ap_val = float(
                        np.mean(
                            [
                                binary_ranking(
                                    tiers_tr[event_tr == e] >= thr,
                                    p_trial[event_tr[fit_m] == e, thr:].sum(axis=1),
                                )["ap"]
                                for e in fit_events
                            ]
                        )
                    )
                    if ap_val > best_ap:
                        best_ap, best_ak = ap_val, cand_a
                chosen.append(best_ak)
            return (chosen[0], chosen[1], chosen[2])

        sh_clean_in = calibrate_survival_shifts(inner_clean_probs, tiers_tr, fit_m)
        clean_a_fixed = select_best_alpha(inner_clean_probs, sh_clean_in, progressive_flag=False)
        clean_a_prog = select_best_alpha(inner_clean_probs, sh_clean_in, progressive_flag=True)
        sh_clean_out = calibrate_survival_shifts(outer_clean_probs, tiers_tr, fit_m)
        clean_fixed_all = apply_progressive_tournament_np(
            outer_clean_probs, event_tr, times_tr, clean_a_fixed, sh_clean_out, progressive=False
        )
        clean_prog_all = apply_progressive_tournament_np(
            outer_clean_probs, event_tr, times_tr, clean_a_prog, sh_clean_out, progressive=True
        )
        oof_probs["clean_fixed_win20"][held_m] = clean_fixed_all[held_m]
        oof_probs["clean_prog_tourney10"][held_m] = clean_prog_all[held_m]

        sh1_fit, sh2_fit = calibrate_survival_shifts(inner_fused_probs, tiers_tr, fit_m)
        best_alpha_fixed = select_best_alpha(inner_fused_probs, (sh1_fit, sh2_fit), progressive_flag=False)
        best_alpha_prog = select_best_alpha(inner_fused_probs, (sh1_fit, sh2_fit), progressive_flag=True)
        learned_tourney_alphas.append(
            {
                "clean_fixed": clean_a_fixed,
                "clean_progressive": clean_a_prog,
                "nat_fixed": best_alpha_fixed,
                "nat_progressive": best_alpha_prog,
            }
        )

        sh1_out, sh2_out = calibrate_survival_shifts(outer_fused_probs, tiers_tr, fit_m)
        fixed_all = apply_progressive_tournament_np(
            outer_fused_probs, event_tr, times_tr, best_alpha_fixed, (sh1_out, sh2_out), progressive=False
        )
        prog_all = apply_progressive_tournament_np(
            outer_fused_probs, event_tr, times_tr, best_alpha_prog, (sh1_out, sh2_out), progressive=True
        )
        oof_probs["intrinsic_fixed_win20"][held_m] = fixed_all[held_m]
        oof_probs["intrinsic_prog_tourney10"][held_m] = prog_all[held_m]

        # 4) 训练期套上可微渐进锦标赛观测层的 ExplainAway 头（严格 3 组受控特征：仅 joint / joint+自训构图物理 / 含 native_cls）
        j_scaled = (features_tr["joint"] / math.sqrt(384.0)).astype(np.float32)
        n_norm = (
            native_cls_tr / np.maximum(np.linalg.norm(native_cls_tr, axis=1, keepdims=True), 1e-6)
        ).astype(np.float32)
        extra_mixed = (outer_extra * 0.35).astype(np.float32)
        extra_mixed[fit_m] = (inner_extra[fit_m] * 0.35).astype(np.float32)

        ea_j_glob, ea_j_tour = train_explain_away_head(
            j_scaled, tiers_tr, event_tr, times_tr, fit_events, tourney_alpha=0.45
        )
        oof_probs["explain_away_joint_global"][held_m] = ea_j_glob[held_m]
        oof_probs["explain_away_joint_prog_tourney10"][held_m] = ea_j_tour[held_m]

        x_ea_clean = np.concatenate([j_scaled, extra_mixed], axis=1)
        ea_c_glob, ea_c_tour = train_explain_away_head(
            x_ea_clean, tiers_tr, event_tr, times_tr, fit_events, tourney_alpha=0.45
        )
        oof_probs["explain_away_clean_global"][held_m] = ea_c_glob[held_m]
        oof_probs["explain_away_clean_prog_tourney10"][held_m] = ea_c_tour[held_m]

        x_explain = np.concatenate([j_scaled, n_norm, extra_mixed], axis=1)
        ea_glob_all, ea_tour_all = train_explain_away_head(
            x_explain, tiers_tr, event_tr, times_tr, fit_events, tourney_alpha=0.45
        )
        oof_probs["explain_away_global"][held_m] = ea_glob_all[held_m]
        oof_probs["explain_away_prog_tourney10"][held_m] = ea_tour_all[held_m]

        # 保存本折期望档分供双留出 abs_pairs 评估
        exp_of = lambda p4: (p4 * np.arange(4)[None, :]).sum(axis=1)
        fold_full_scores["baseline_joint"][fid] = exp_of(base_all)
        fold_full_scores["native_joint_single"][fid] = exp_of(nat_all)
        fold_full_scores["clean_self_fused"][fid] = exp_of(outer_clean_probs)
        fold_full_scores["clean_fixed_win20"][fid] = exp_of(clean_fixed_all)
        fold_full_scores["clean_prog_tourney10"][fid] = exp_of(clean_prog_all)
        fold_full_scores["intrinsic_self_fused"][fid] = exp_of(outer_fused_probs)
        fold_full_scores["intrinsic_fixed_win20"][fid] = exp_of(fixed_all)
        fold_full_scores["intrinsic_prog_tourney10"][fid] = exp_of(prog_all)
        fold_full_scores["explain_away_joint_global"][fid] = exp_of(ea_j_glob)
        fold_full_scores["explain_away_joint_prog_tourney10"][fid] = exp_of(ea_j_tour)
        fold_full_scores["explain_away_clean_global"][fid] = exp_of(ea_c_glob)
        fold_full_scores["explain_away_clean_prog_tourney10"][fid] = exp_of(ea_c_tour)
        fold_full_scores["explain_away_global"][fid] = exp_of(ea_glob_all)
        fold_full_scores["explain_away_prog_tourney10"][fid] = exp_of(ea_tour_all)

        print(
            f"  finished outer fold {fid + 1}/3 in {time.monotonic() - started:.1f}s "
            f"(taus={learned_combiner_taus[-1]}, clean_prog_a={clean_a_prog})",
            flush=True,
        )

    # ==================== 双向标尺全面判读 ====================
    pos_of_fp = {fp: idx for idx, fp in enumerate(train_fps)}
    golden_rows = pair_rows(read_groups(args.dataset), pos_of_fp, event_tr, set(train_events))
    g_win = np.array([r["winner"] for r in golden_rows], dtype=np.int64)
    g_los = np.array([r["loser"] for r in golden_rows], dtype=np.int64)
    g_ev = np.array([r["event"] for r in golden_rows])

    cross_088 = tiers_tr[sim_l] != tiers_tr[sim_r]
    sl_c, sr_c = sim_l[cross_088], sim_r[cross_088]
    w_088 = np.where(tiers_tr[sl_c] > tiers_tr[sr_c], sl_c, sr_c)
    l_088 = np.where(tiers_tr[sl_c] > tiers_tr[sr_c], sr_c, sl_c)
    ev_088 = event_tr[w_088]
    aes_088 = tiers_tr[l_088] >= 1

    abs_pairs_tr = load_train_abs_pairs(
        AUDIT_PIPELINE_ROOT / "abs_pairs_v2_sessions_20260924/pairs_train.csv", pos_of_fp
    )
    retouched_events = [ev for ev in train_events if np.any(retouched_tr[event_tr == ev] == 1)]

    results = {}
    for m_name in methods:
        p4 = oof_probs[m_name]
        exp_sc = (p4 * np.arange(4)[None, :]).sum(axis=1)
        p_ge3 = p4[:, 3]

        ap = {1: {}, 2: {}, 3: {}}
        rand = {1: [], 2: [], 3: []}
        rec4 = []
        for ev in train_events:
            em = event_tr == ev
            t_ev, pv = tiers_tr[em], p4[em]
            for thr in (1, 2, 3):
                rk = binary_ranking(t_ev >= thr, pv[:, thr:].sum(axis=1))
                ap[thr][ev] = rk["ap"]
                rand[thr].append(rk["random_ap"])
            pred_c = np.argmax(pv, axis=1)
            rec4.append(float(np.mean([float((pred_c[t_ev == c] == c).mean()) for c in range(4) if np.any(t_ev == c)])))

        ret_ap_by_ev = {
            ev: binary_ranking(retouched_tr[event_tr == ev] == 1, p_ge3[event_tr == ev])["ap"]
            for ev in retouched_events
        }
        ret_rand = float(
            np.mean(
                [
                    binary_ranking(retouched_tr[event_tr == ev] == 1, p_ge3[event_tr == ev])["random_ap"]
                    for ev in retouched_events
                ]
            )
        )

        results[m_name] = {
            "ap_ge1": float(np.mean(list(ap[1].values()))),
            "ap_ge2": float(np.mean(list(ap[2].values()))),
            "ap_ge3": float(np.mean(list(ap[3].values()))),
            "random_ap_ge1": float(np.mean(rand[1])),
            "random_ap_ge3": float(np.mean(rand[3])),
            "ap3_gap_closure": float((np.mean(list(ap[3].values())) - np.mean(rand[3])) / (1.0 - np.mean(rand[3]))),
            "balanced_recall_4tier": float(np.mean(rec4)),
            "between_segment_variance_share": between_segment_variance_share(p_ge3, event_tr, seg_tr, train_events),
            "sim088_all": macro_and_ci(score_margin_correct(exp_sc, w_088, l_088), ev_088),
            "sim088_aes_1to3": macro_and_ci(score_margin_correct(exp_sc, w_088[aes_088], l_088[aes_088]), ev_088[aes_088]),
            "golden_all": macro_and_ci(score_margin_correct(exp_sc, g_win, g_los), g_ev),
            "abs_heldout_all": eval_abs_heldout(fold_full_scores[m_name], folds, event_tr, abs_pairs_tr, min_dstar=1),
            "abs_heldout_dstar_ge2": eval_abs_heldout(
                fold_full_scores[m_name], folds, event_tr, abs_pairs_tr, min_dstar=2
            ),
            "retouched_ap": float(np.mean(list(ret_ap_by_ev.values()))),
            "retouched_random_ap": ret_rand,
            "by_event_ap3": ap[3],
            "by_event_ap1": ap[1],
            "by_event_retouched_ap": ret_ap_by_ev,
        }

    base_r = results["baseline_joint"]
    paired_vs_baseline = {}
    for m_name in methods[1:]:
        cand_r = results[m_name]
        paired_vs_baseline[m_name] = {
            "ap_ge3_diff": paired_event_diff({"by_event": cand_r["by_event_ap3"]}, {"by_event": base_r["by_event_ap3"]}),
            "ap_ge1_diff": paired_event_diff({"by_event": cand_r["by_event_ap1"]}, {"by_event": base_r["by_event_ap1"]}),
            "retouched_ap_diff": paired_event_diff(
                {"by_event": cand_r["by_event_retouched_ap"]}, {"by_event": base_r["by_event_retouched_ap"]}
            ),
            "sim088_aes_1to3_diff": paired_event_diff(cand_r["sim088_aes_1to3"], base_r["sim088_aes_1to3"]),
            "golden_all_diff": paired_event_diff(cand_r["golden_all"], base_r["golden_all"]),
        }

    # 额外直接对比：套渐进锦标赛 vs 纯全局，以及在相同 ExplainAway 观测算子下自训构图+物理通道的净增量
    tourney_vs_global = {
        "clean_prog_minus_global_ap3": paired_event_diff(
            {"by_event": results["clean_prog_tourney10"]["by_event_ap3"]},
            {"by_event": results["clean_self_fused"]["by_event_ap3"]},
        ),
        "intrinsic_prog_minus_global_ap3": paired_event_diff(
            {"by_event": results["intrinsic_prog_tourney10"]["by_event_ap3"]},
            {"by_event": results["intrinsic_self_fused"]["by_event_ap3"]},
        ),
        "explain_clean_prog_minus_global_ap3": paired_event_diff(
            {"by_event": results["explain_away_clean_prog_tourney10"]["by_event_ap3"]},
            {"by_event": results["explain_away_clean_global"]["by_event_ap3"]},
        ),
        "explain_prog_minus_global_ap3": paired_event_diff(
            {"by_event": results["explain_away_prog_tourney10"]["by_event_ap3"]},
            {"by_event": results["explain_away_global"]["by_event_ap3"]},
        ),
        "explain_clean_minus_joint_tourney_ap3": paired_event_diff(
            {"by_event": results["explain_away_clean_prog_tourney10"]["by_event_ap3"]},
            {"by_event": results["explain_away_joint_prog_tourney10"]["by_event_ap3"]},
        ),
        "explain_full_minus_joint_tourney_ap3": paired_event_diff(
            {"by_event": results["explain_away_prog_tourney10"]["by_event_ap3"]},
            {"by_event": results["explain_away_joint_prog_tourney10"]["by_event_ap3"]},
        ),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    if cached_branches is None:
        np.savez(args.out / "branch_cache.npz", **branch_cache_out)
    np.savez(
        args.out / "oof_iter3_probs.npz",
        fingerprints=np.array(train_fps),
        **oof_probs,
    )

    report = {
        "experiment": "iter3_tournament_and_fusion_20261125",
        "scope": "v2 train 14 events 3-fold OOF with strict nested inner-2-fold event CV; val/test untouched",
        "learned_combiner_taus": learned_combiner_taus,
        "learned_tourney_alphas": learned_tourney_alphas,
        "methods": results,
        "paired_vs_baseline": paired_vs_baseline,
        "tourney_vs_global": tourney_vs_global,
        "provenance": {
            "foundation_identity_sha256": digest(args.foundation / "identity.json"),
            "iter1_oof_sha256": digest(args.iter1_oof),
            "iter2b_oof_sha256": digest(args.iter2b_oof),
            "script_sha256": digest(Path(__file__)),
            "elapsed_seconds": round(time.monotonic() - started, 2),
        },
    }
    write_json(args.out / "report.json", report)

    print("\n=== ITERATION 3 DUAL-RULER SUMMARY (v2 train 14-event OOF) ===", flush=True)
    header = (
        f"{'Method':34s} | {'AP>=3':6s} | {'AP>=2':6s} | {'AP>=1':6s} | {'Rec4':6s} | {'SegVar':6s} "
        f"| {'Sim1-3':6s} | {'Golden':6s} | {'AbsD2':6s} | {'RetAP':6s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for m_name in methods:
        r = results[m_name]
        print(
            f"{m_name:34s} | {r['ap_ge3']:.4f} | {r['ap_ge2']:.4f} | {r['ap_ge1']:.4f} "
            f"| {r['balanced_recall_4tier']:.4f} | {r['between_segment_variance_share']:.4f} "
            f"| {r['sim088_aes_1to3']['event_macro']:.4f} | {r['golden_all']['event_macro']:.4f} "
            f"| {r['abs_heldout_dstar_ge2']:.4f} | {r['retouched_ap']:.4f}",
            flush=True,
        )

    print("\n=== PAIRED DIFFS VS BASELINE_JOINT (AP>=3 95% Event Bootstrap CI) ===", flush=True)
    for m_name in methods[1:]:
        d = paired_vs_baseline[m_name]["ap_ge3_diff"]
        ds = paired_vs_baseline[m_name]["sim088_aes_1to3_diff"]
        print(
            f"{m_name:34s} | dAP>=3={d['mean']:+.4f} [{d['event_bootstrap95'][0]:+.4f},{d['event_bootstrap95'][1]:+.4f}] "
            f"({d['positive_events']}/14) | dSim1-3={ds['mean']:+.4f} [{ds['event_bootstrap95'][0]:+.4f},{ds['event_bootstrap95'][1]:+.4f}]",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
