"""迭代 6A：对等样本外 ExplainAway 融合修正（仅 v2 train 14 事件嵌套互评）。

问题：现行 `iter4_1_v2bal` 在 `train_explain_away_head` 中把 1,152 维原始 `j_scaled`（对 `fit_events` 而言是
样本内特征）与乘 0.35 的 3 个严格样本外标量 `[b_lin, b_v2bal, b_tnt]` 放进同一个 `wd=3.6` 的线性头，
千维样本内特征压低了可迁移构图/物理分支的权重。

本脚本在外层 3 折 × 内层两半事件互评下，精确复现既有三条融合基线后，比较四条受控融合臂：
- `oos_sym6`：      [L_joint(3), b_lin, b_v2bal, b_tnt] 六列严格样本外累计 logit，低维 Linear(6,3) 渐进赛制头；
- `oos_sym9_dc`：   [L_dino(3), L_clip(3), b_lin, b_v2bal, b_tnt] 九列分离 DINO/CLIP 权重；
- `decoupled_wd`：  [j_scaled(1152), b_lin, b_v2bal, b_tnt] 不乘 0.35，高维列 wd=3.6、低维列 wd=0.15 的分组解耦正则；
- `oos_combiner_prog10`：对样本外 joint 概率拟合 17 参数校准组合器，再套 0.45 渐进锦标赛。

严格口径：`fit_events` 两半互评提供内层样本外特征与 wd 选择，`held_events` 只用由全 `fit_events` 拟合的
特征模型预测，任何标签都不进入 held 事件。严禁触碰 val / test。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np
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
from iter1_tech_factor import audit_and_classify_pairs, macro_and_ci, paired_event_diff, score_margin_correct
from iter2_partition_comp import (
    between_segment_variance_share,
    build_clean_global_phys,
    build_within_segment_window_pairs,
    eval_abs_heldout,
    load_train_abs_pairs,
)
from iter3_tournament_and_fusion import (
    KAPPA_WIN,
    WINDOW_HALF,
    apply_combiner,
    apply_progressive_tournament_np,
    calibrate_survival_shifts,
    cum_logits_from_probs,
    fit_calibrated_combiner,
    fit_predict_joint_subset,
    probs_from_cum_logits,
    zscore_by_event,
)
from scene_comparator import segments_of, similar_edges
from within_scene_audit import capture_seconds

HIDDEN = 3
WD_GRID = (0.02, 0.08, 0.25, 0.80)
TOURNEY_ALPHA = 0.45
EA_STEPS = 350
EA_LR = 8e-3
REFERENCE_WD = 0.12 * 30.0


class DecoupledCumHead(nn.Module):
    """高维列与低维列分组解耦正则的三边界累计 logit 线性头（等价于逐列权重的 AdamW 衰减）。"""

    def __init__(self, split_dim: int, total_dim: int):
        super().__init__()
        self.high = nn.Linear(split_dim, HIDDEN, bias=False)
        self.low = nn.Linear(total_dim - split_dim, HIDDEN)
        nn.init.zeros_(self.high.weight)
        nn.init.zeros_(self.low.weight)
        nn.init.zeros_(self.low.bias)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """拼接前段高维列与后段低维标量列的三边界累计 logit。"""
        return self.high(values[:, : self.high.in_features]) + self.low(values[:, self.high.in_features :])


def _build_event_tensors(
    x_all: np.ndarray,
    tiers: np.ndarray,
    event_of: np.ndarray,
    times_sec: np.ndarray,
    fit_events: list[str],
    device: str,
) -> list[tuple]:
    """按事件构造时间序张量、事件内类别等权权重与原始 ±10 邻域矩阵。"""
    fit_evs_data = []
    for ev in fit_events:
        idx = np.flatnonzero(event_of == ev)
        idx = idx[np.argsort(times_sec[idx], kind="stable")]
        y_ev = tiers[idx]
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
                torch.from_numpy(x_all[idx]).to(device),
                torch.from_numpy(y_ev).to(device).long(),
                torch.from_numpy(w_ev).to(device),
                torch.from_numpy(raw_d).to(device),
                float((y_ev >= 1).mean()),
                float((y_ev >= 2).mean()),
                torch.tensor(
                    math.log(
                        max(float((y_ev >= 1).mean()), 0.05) / max(1.0 - float((y_ev >= 1).mean()), 0.05)
                    ),
                    dtype=torch.float64,
                    device=device,
                ),
                torch.tensor(
                    math.log(
                        max(float((y_ev >= 2).mean()), 0.03) / max(1.0 - float((y_ev >= 2).mean()), 0.03)
                    ),
                    dtype=torch.float64,
                    device=device,
                ),
            )
        )
    return fit_evs_data


def train_explain_away_cum(
    x_all: np.ndarray,
    tiers: np.ndarray,
    event_of: np.ndarray,
    times_sec: np.ndarray,
    fit_events: list[str],
    *,
    tourney_alpha: float = TOURNEY_ALPHA,
    weight_decay: float = REFERENCE_WD,
    split_dim: int | None = None,
    weight_decay_low: float = 0.15,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """训练期套可微渐进锦标赛观测层拟合原星，返回全集底层纯净概率与套赛制概率。

    `split_dim=None` 时复现迭代 3 的单线性头（全部列共用 `weight_decay`）；给定 `split_dim` 时前段高维列使用
    `weight_decay`、后段低维标量列使用 `weight_decay_low` 的分组解耦正则。

    存活偏移用 float64 张量在设备内计算并 detach（与主机 double 标量路径逐位同值、同样不携带梯度），避免每事件
    每步两次主机同步把 GPU 队列反复排空。
    """
    x_all = x_all.astype(np.float32, copy=False)
    fit_evs_data = _build_event_tensors(x_all, tiers, event_of, times_sec, fit_events, device)

    torch.manual_seed(20261125)
    if split_dim is None:
        head: nn.Module = nn.Linear(x_all.shape[1], HIDDEN).to(device)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        groups = [
            {"params": [head.weight], "weight_decay": weight_decay},
            {"params": [head.bias], "weight_decay": 0.0},
        ]
    else:
        head = DecoupledCumHead(split_dim, x_all.shape[1]).to(device)
        groups = [
            {"params": [head.high.weight], "weight_decay": weight_decay},
            {"params": [head.low.weight], "weight_decay": weight_decay_low},
            {"params": [head.low.bias], "weight_decay": 0.0},
        ]
    opt = torch.optim.AdamW(groups, lr=EA_LR)

    for _ in range(EA_STEPS):
        total_loss = torch.tensor(0.0, device=device)
        for x_ev, y_ev, w_ev, w1_mat, r1_tgt, r2_tgt, r1_logit, r2_logit in fit_evs_data:
            s = head(x_ev)
            s1, s2, s3 = s[:, 0], s[:, 1], s[:, 2]
            m = len(x_ev)
            not_self = 1.0 - torch.eye(m, device=device)

            mu1 = (w1_mat @ s1) / w1_mat.sum(dim=1).clamp_min(1.0)
            rel1 = s1 - tourney_alpha * (mu1 - s1.mean())

            sh1 = (r1_logit - rel1.mean().detach().double()).float()
            q1 = torch.sigmoid(rel1 + sh1)
            c1 = torch.cumsum(q1, dim=0)
            cd1 = torch.abs(c1[:, None] - c1[None, :])
            w2_mat = (q1[None, :] * torch.sigmoid(KAPPA_WIN * (WINDOW_HALF + 0.5 - cd1))) * not_self
            mu2 = (w2_mat @ s2) / w2_mat.sum(dim=1).clamp_min(1e-5)
            rel2 = s2 - tourney_alpha * (mu2 - s2.mean())

            sh2 = (r2_logit - rel2.mean().detach().double()).float()
            q2 = torch.minimum(q1, torch.sigmoid(rel2 + sh2))
            c2 = torch.cumsum(q2, dim=0)
            cd2 = torch.abs(c2[:, None] - c2[None, :])
            w3_mat = (q2[None, :] * torch.sigmoid(KAPPA_WIN * (WINDOW_HALF + 0.5 - cd2))) * not_self
            mu3 = (w3_mat @ s3) / w3_mat.sum(dim=1).clamp_min(1e-5)
            rel3 = s3 - tourney_alpha * (mu3 - s3.mean())

            b1 = F.binary_cross_entropy_with_logits(rel1, (y_ev >= 1).float(), reduction="none")
            b2 = F.binary_cross_entropy_with_logits(rel2, (y_ev >= 2).float(), reduction="none")
            b3 = F.binary_cross_entropy_with_logits(rel3, (y_ev >= 3).float(), reduction="none")
            total_loss = total_loss + ((b1 + b2 + b3) * w_ev).sum()

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        s_all = head(torch.from_numpy(x_all).to(device)).cpu().numpy()
    intrinsic_probs = probs_from_cum_logits(s_all[:, 0], s_all[:, 1], s_all[:, 2])
    sh1_f, sh2_f = calibrate_survival_shifts(intrinsic_probs, tiers, np.isin(event_of, fit_events))
    tourney_probs = apply_progressive_tournament_np(
        intrinsic_probs,
        event_of,
        times_sec,
        (tourney_alpha, tourney_alpha, tourney_alpha),
        (sh1_f, sh2_f),
        progressive=True,
    )
    return intrinsic_probs, tourney_probs


def fit_four_tier(
    features: np.ndarray,
    tiers: np.ndarray,
    event_of: np.ndarray,
    fit_events: list[str],
    predict_mask: np.ndarray,
) -> np.ndarray:
    """在指定事件上用与基线一致的类别均衡四档头拟合并预测目标行。"""
    fit_m = np.isin(event_of, fit_events)
    coef, _ = rb.fit_classifier(features[fit_m], tiers[fit_m], event_of[fit_m].tolist(), 0.1, "event_class")
    return rb.predict(features[predict_mask], coef)


def nested_oos_probs(
    feature_blocks: dict[str, np.ndarray],
    tiers: np.ndarray,
    event_of: np.ndarray,
    fit_events: list[str],
    inner_halves: list[list[str]],
    held_events: list[str],
) -> dict[str, np.ndarray]:
    """外层三折内的两半事件互评：fit 行取另一半拟合预测，held 行取全 fit_events 拟合预测。"""
    fit_m = np.isin(event_of, fit_events)
    held_m = np.isin(event_of, held_events)
    out: dict[str, np.ndarray] = {}
    for name, feature in feature_blocks.items():
        # L-BFGS 的 float64 目标在高维特征上必须走 float64 BLAS 快路径，float32 输入会每次迭代隐式升格
        feature = np.asarray(feature, dtype=np.float64)
        probs4 = np.zeros((len(tiers), 4), dtype=np.float64)
        for val_half in inner_halves:
            sub_fit = [e for e in fit_events if e not in val_half]
            val_hm = np.isin(event_of, val_half)
            probs4[val_hm] = fit_four_tier(feature, tiers, event_of, sub_fit, val_hm)
        probs4[held_m] = fit_four_tier(feature, tiers, event_of, fit_events, held_m)
        if not np.isfinite(probs4[fit_m | held_m]).all():
            raise ValueError(f"{name} 的样本外概率含非有限值")
        out[name] = probs4
    return out


def select_lowdim_wd(
    x_all: np.ndarray,
    tiers: np.ndarray,
    event_of: np.ndarray,
    times_sec: np.ndarray,
    fit_events: list[str],
    inner_halves: list[list[str]],
    wd_grid: tuple[float, ...] = WD_GRID,
) -> tuple[float, dict[str, float]]:
    """在 fit_events 内层两半事件互评上按渐进赛制 AP>=3 选择低维头权重衰减。"""
    records: dict[str, float] = {}
    best_wd, best_ap = wd_grid[0], -1.0
    for wd in wd_grid:
        ap_by_direction = []
        for train_half_index, train_half in enumerate(inner_halves):
            eval_half = inner_halves[1 - train_half_index]
            train_events = [e for e in fit_events if e in train_half]
            _, prog = train_explain_away_cum(
                x_all, tiers, event_of, times_sec, train_events, weight_decay=wd
            )
            eval_m = np.isin(event_of, eval_half)
            aps = [
                binary_ranking(tiers[event_of == ev] >= 3, prog[event_of == ev, 3])["ap"] for ev in eval_half
            ]
            ap_by_direction.append(float(np.mean(aps)))
        ap = float(np.mean(ap_by_direction))
        records[f"wd={wd:g}"] = ap
        print(f"    wd candidate {wd:<5g} inner prog10 AP>=3 = {ap:.5f}", flush=True)
        if ap > best_ap:
            best_ap, best_wd = ap, wd
    return best_wd, {"by_wd": records, "selected_inner_ap3": best_ap}


def fold_scalar_branches(
    fid: int,
    iter3_cache,
    v2bal_cache: dict[str, np.ndarray],
    event_of: np.ndarray,
    fit_m: np.ndarray,
) -> dict[str, np.ndarray]:
    """按迭代 3/4.1 口径把内层样本外与外层全拟合标量分支拼接成逐事件 z 分数。"""

    def mix_z(in_values: np.ndarray, out_values: np.ndarray) -> np.ndarray:
        values = zscore_by_event(out_values, event_of)
        values[fit_m] = zscore_by_event(in_values, event_of)[fit_m]
        return values.astype(np.float32)

    return {
        "b_lin": mix_z(iter3_cache[f"f{fid}_inner_slot_lin"], iter3_cache[f"f{fid}_full_sl_l"]),
        "b_ful_old": mix_z(iter3_cache[f"f{fid}_inner_slot_full"], iter3_cache[f"f{fid}_full_sl_f"]),
        "b_tnt": mix_z(iter3_cache[f"f{fid}_inner_tech_nt"], iter3_cache[f"f{fid}_full_t_nt"]),
        "b_v2bal": mix_z(v2bal_cache[f"f{fid}_in_v2bal"], v2bal_cache[f"f{fid}_out_v2bal"]),
    }


def load_train_context(args: argparse.Namespace) -> dict:
    """核验 v2 事件身份并装回 14 个 train 事件的三折 OOF 上下文（只读 train）。"""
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
    if len(train_global_idx) != 12894:
        raise ValueError(f"train 张数与登记不符: {len(train_global_idx)}")
    train_fps = [fps_all[g] for g in train_global_idx]
    n_tr = len(train_fps)
    train_events = sorted(
        set(event_all[train_global_idx].tolist()),
        key=lambda ev: hashlib.sha256(("20260926:" + ev).encode()).hexdigest(),
    )
    if len(train_events) != 14:
        raise ValueError(f"train 事件数与登记不符: {len(train_events)}")

    tiers_tr = tiers_all[train_global_idx]
    event_tr = event_all[train_global_idx]
    seg_tr = seg_all[train_global_idx]
    features_tr = {
        name: values[train_global_idx] for name, values in features.items() if len(values) == len(fps_all)
    }
    dino_tr = (features_tr["dino"] / np.sqrt(384.0)).astype(np.float32)

    found_fps = json.loads((args.foundation / "fingerprints.json").read_text(encoding="utf-8"))
    if len(found_fps) != 12894 or len(set(found_fps)) != len(found_fps):
        raise ValueError("native-foundation 指纹清单不完整")
    f_row_of = {fp: idx for idx, fp in enumerate(found_fps)}
    order_tr = np.array([f_row_of[fp] for fp in train_fps], dtype=np.int64)
    native_cls_tr = np.load(args.foundation / "native_cls.f32.npy")[order_tr]

    with np.load(args.packed_cv, allow_pickle=False) as arc:
        rigid_found = arc["rigid_features"].astype(np.float32)
    geom_att_found = np.load(args.foundation / "geom_attitude.f32.npy")
    global_phys_found = build_clean_global_phys(rigid_found, geom_att_found)
    rigid_tr = rigid_found[order_tr]
    geom_att_tr = geom_att_found[order_tr]

    times_map = capture_seconds(args.db)
    times_tr = np.array([times_map[fp] for fp in train_fps], dtype=np.float64)

    conn = sqlite3.connect(f"file:{Path(args.db).as_posix()}?mode=ro", uri=True)
    ret_map = dict(conn.execute("SELECT fingerprint, COALESCE(is_retouched, 0) FROM photos").fetchall())
    conn.close()
    retouched_tr = np.array([int(ret_map.get(fp, 0)) for fp in train_fps], dtype=np.int32)

    sim_l, sim_r, sim_cos = similar_edges(segments_of(np.arange(n_tr), seg_tr), dino_tr)
    strata = audit_and_classify_pairs(sim_l, sim_r, sim_cos, tiers_tr, rigid_tr, geom_att_tr)
    win_l, win_r, _ = build_within_segment_window_pairs(seg_tr, times_tr, dino_tr, tiers_tr, window_radius=10)

    return {
        "metadata": metadata,
        "train_fps": train_fps,
        "train_events": train_events,
        "folds": [train_events[fold::3] for fold in range(3)],
        "tiers_tr": tiers_tr,
        "event_tr": event_tr,
        "seg_tr": seg_tr,
        "features": features_tr,
        "dino_tr": dino_tr,
        "native_cls_tr": native_cls_tr,
        "order_tr": order_tr,
        "rigid_tr": rigid_tr,
        "geom_att_tr": geom_att_tr,
        "global_phys_found": global_phys_found,
        "times_tr": times_tr,
        "retouched_tr": retouched_tr,
        "sim_l": sim_l,
        "sim_r": sim_r,
        "sim_cos": sim_cos,
        "strata": strata,
        "win_l": win_l,
        "win_r": win_r,
        "n_tr": n_tr,
    }


def evaluate_methods(
    oof_probs: dict[str, np.ndarray],
    fold_full_scores: dict[str, dict[int, np.ndarray]],
    ctx: dict,
    args: argparse.Namespace,
) -> dict:
    """在三条标尺上计算完整指标面板。"""
    tiers_tr, event_tr, seg_tr = ctx["tiers_tr"], ctx["event_tr"], ctx["seg_tr"]
    train_events, train_fps, folds = ctx["train_events"], ctx["train_fps"], ctx["folds"]
    sim_l, sim_r, rigid_tr = ctx["sim_l"], ctx["sim_r"], ctx["rigid_tr"]
    retouched_tr = ctx["retouched_tr"]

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
    sharp_mean = rigid_tr[:, 1]
    bokeh_pop = rigid_tr[:, 2] - rigid_tr[:, 1]
    shallow_aes_088 = aes_088 & (sharp_mean[w_088] < np.percentile(sharp_mean, 35)) & (
        bokeh_pop[w_088] > np.median(bokeh_pop)
    )

    abs_pairs_tr = load_train_abs_pairs(
        AUDIT_PIPELINE_ROOT / "abs_pairs_v2_sessions_20260924/pairs_train.csv", pos_of_fp
    )
    retouched_events = [ev for ev in train_events if np.any(retouched_tr[event_tr == ev] == 1)]

    results = {}
    for m_name, p4 in oof_probs.items():
        exp_sc = (p4 * np.arange(4)[None, :]).sum(axis=1)
        p_ge3 = p4[:, 3]
        ap = {1: {}, 2: {}, 3: {}}
        rand = {1: [], 3: []}
        rec4 = {}
        for ev in train_events:
            em = event_tr == ev
            t_ev, pv = tiers_tr[em], p4[em]
            for thr in (1, 2, 3):
                rk = binary_ranking(t_ev >= thr, pv[:, thr:].sum(axis=1))
                ap[thr][ev] = rk["ap"]
                if thr in rand:
                    rand[thr].append(rk["random_ap"])
            pc = np.argmax(pv, axis=1)
            rec4[ev] = float(
                np.mean([float((pc[t_ev == c] == c).mean()) for c in range(4) if np.any(t_ev == c)])
            )
        ret_ap_by_ev = {
            ev: binary_ranking(retouched_tr[event_tr == ev] == 1, p_ge3[event_tr == ev])["ap"]
            for ev in retouched_events
        }
        results[m_name] = {
            "ap_ge1": float(np.mean(list(ap[1].values()))),
            "ap_ge2": float(np.mean(list(ap[2].values()))),
            "ap_ge3": float(np.mean(list(ap[3].values()))),
            "ap3_gap_closure": float(
                (np.mean(list(ap[3].values())) - np.mean(rand[3])) / (1.0 - np.mean(rand[3]))
            ),
            "balanced_recall_4tier": float(np.mean(list(rec4.values()))),
            "between_segment_variance_share": between_segment_variance_share(
                p_ge3, event_tr, seg_tr, train_events
            ),
            "sim088_all": macro_and_ci(score_margin_correct(exp_sc, w_088, l_088), ev_088),
            "sim088_aes_1to3": macro_and_ci(
                score_margin_correct(exp_sc, w_088[aes_088], l_088[aes_088]), ev_088[aes_088]
            ),
            "shallow_aes_1to3": macro_and_ci(
                score_margin_correct(exp_sc, w_088[shallow_aes_088], l_088[shallow_aes_088]),
                ev_088[shallow_aes_088],
            ),
            "golden_all": macro_and_ci(score_margin_correct(exp_sc, g_win, g_los), g_ev),
            "golden_gap1": macro_and_ci(
                score_margin_correct(exp_sc, g_win[g_gap == 1], g_los[g_gap == 1]), g_ev[g_gap == 1]
            ),
            "golden_gap_ge3": macro_and_ci(
                score_margin_correct(exp_sc, g_win[g_gap >= 3], g_los[g_gap >= 3]), g_ev[g_gap >= 3]
            ),
            "golden_p3_gap_ge3": macro_and_ci(
                score_margin_correct(p_ge3, g_win[g_gap >= 3], g_los[g_gap >= 3]), g_ev[g_gap >= 3]
            ),
            "abs_heldout_dstar_ge2": eval_abs_heldout(
                fold_full_scores[m_name], folds, event_tr, abs_pairs_tr, min_dstar=2
            ),
            "retouched_ap": float(np.mean(list(ret_ap_by_ev.values()))),
            "taohong_botanical_ap3": ap[3]["2026-3-29 桃红柳绿"],
            "by_event_ap3": ap[3],
        }
    return results


def main() -> int:
    """复现既有融合基线并比较四条对等样本外融合臂。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--foundation", type=Path, default=CACHE_ROOT / "native-foundation-v1-train-20261125"
    )
    parser.add_argument(
        "--packed-cv", type=Path, default=TRAIN_PIPELINE_ROOT / "iter1_tech_factor_20261125/packed_cv_train.npz"
    )
    parser.add_argument(
        "--iter3-branch-cache",
        type=Path,
        default=TRAIN_PIPELINE_ROOT / "iter3_tournament_and_fusion_20261125/branch_cache.npz",
    )
    parser.add_argument(
        "--iter4-dir",
        type=Path,
        default=TRAIN_PIPELINE_ROOT / "iter4_1_bokeh_deconfound_20261126",
    )
    parser.add_argument("--db", type=Path, default=PHOTOS_DB)
    parser.add_argument("--dataset", type=Path, default=ANNOTATION_ROOT)
    parser.add_argument(
        "--out",
        type=Path,
        default=TRAIN_PIPELINE_ROOT / "iter6a_oos_fusion_20261127",
    )
    args = parser.parse_args()

    started = time.monotonic()
    threadpool_limits(2)
    ctx = load_train_context(args)
    n_tr = ctx["n_tr"]
    tiers_tr, event_tr, times_tr = ctx["tiers_tr"], ctx["event_tr"], ctx["times_tr"]
    folds = ctx["folds"]
    features = ctx["features"]
    j_scaled = (features["joint"].astype(np.float64) / math.sqrt(384.0)).astype(np.float32)
    feature_blocks = {
        "dino": features["dino"],
        "clip": features["clip"],
        "joint": features["joint"],
    }

    it3_cache = np.load(args.iter3_branch_cache, allow_pickle=False)
    it4_cache = np.load(args.iter4_dir / "v2bal_branch_cache.npz", allow_pickle=False)
    cached_oof = np.load(args.iter4_dir / "oof_iter4_1_probs.npz", allow_pickle=False)
    if [str(v) for v in cached_oof["fingerprints"].tolist()] != ctx["train_fps"]:
        raise ValueError("迭代 4.1 OOF 指纹顺序与当前 train 清单不一致")

    methods = (
        "baseline_joint",
        "iter3_ea_clean_global",
        "iter3_ea_clean_prog10",
        "iter4_1_v2bal_global",
        "iter4_1_v2bal_prog10",
        "oos_sym6_global",
        "oos_sym6_prog10",
        "oos_sym9_dc_global",
        "oos_sym9_dc_prog10",
        "decoupled_wd_global",
        "decoupled_wd_prog10",
        "oos_combiner_global",
        "oos_combiner_prog10",
    )
    new_methods = methods[5:]
    oof_probs = {m: np.zeros((n_tr, 4), dtype=np.float64) for m in methods}
    fold_full_scores = {m: {} for m in methods}
    oos_cache: dict[str, np.ndarray] = {}
    selection_log: dict[str, dict] = {}
    repro_errors: dict[str, float] = {}
    oos_feature_shapes: dict[str, list[int]] = {}

    def record_repro(name: str, observed: np.ndarray, mask: np.ndarray) -> None:
        cached = cached_oof[name][mask]
        repro_errors[name] = float(np.abs(observed[mask] - cached).max())

    for fid, held_events in enumerate(folds):
        fit_events = [e for e in ctx["train_events"] if e not in held_events]
        fit_m = np.isin(event_tr, fit_events)
        held_m = np.isin(event_tr, held_events)
        all_m = np.ones(n_tr, dtype=bool)
        inner_halves = [fit_events[::2], fit_events[1::2]]
        print(f"[fold {fid}] fit_events={len(fit_events)} held_events={len(held_events)}", flush=True)

        # 1) 精确复现 baseline_joint 与两条 ExplainAway 融合基线
        base_all = fit_predict_joint_subset(
            {"joint": features["joint"]}, ctx["native_cls_tr"], tiers_tr, event_tr, fit_events, all_m, use_native_cls=False
        )
        oof_probs["baseline_joint"][held_m] = base_all[held_m]
        exp_of = lambda p4: (p4 * np.arange(4)[None, :]).sum(axis=1)
        fold_full_scores["baseline_joint"][fid] = exp_of(base_all)
        record_repro("baseline_joint", base_all, held_m)

        scalars = fold_scalar_branches(fid, it3_cache, it4_cache, event_tr, fit_m)
        b_lin, b_v2bal, b_tnt = scalars["b_lin"], scalars["b_v2bal"], scalars["b_tnt"]
        repro_specs = [
            ("iter3_ea_clean", [b_lin, scalars["b_ful_old"], b_tnt]),
            ("iter4_1_v2bal", [b_lin, b_v2bal, b_tnt]),
        ]
        for prefix, cols in repro_specs:
            ext = (np.stack(cols, axis=1) * 0.35).astype(np.float32)
            pg, pp = train_explain_away_cum(
                np.concatenate([j_scaled, ext], axis=1), tiers_tr, event_tr, times_tr, fit_events
            )
            oof_probs[f"{prefix}_global"][held_m] = pg[held_m]
            oof_probs[f"{prefix}_prog10"][held_m] = pp[held_m]
            fold_full_scores[f"{prefix}_global"][fid] = exp_of(pg)
            fold_full_scores[f"{prefix}_prog10"][fid] = exp_of(pp)
            record_repro(f"{prefix}_global", pg, held_m)
            record_repro(f"{prefix}_prog10", pp, held_m)

        # 2) 三个特征空间的内层样本外四档概率与累计 logit
        modal_probs = nested_oos_probs(feature_blocks, tiers_tr, event_tr, fit_events, inner_halves, held_events)
        for name, probs4 in modal_probs.items():
            oos_cache[f"f{fid}_probs_{name}"] = probs4
        logits = {name: np.stack(cum_logits_from_probs(p), axis=1) for name, p in modal_probs.items()}
        for name, values in logits.items():
            oos_cache[f"f{fid}_L_{name}"] = values
            oos_cache[f"f{fid}_Z_{name}"] = zscore_by_event(values, event_tr)
            oos_feature_shapes[name] = list(values.shape)

        # 3a) oos_sym6：六列对等样本外输入
        x6 = np.concatenate([logits["joint"], np.stack([b_lin, b_v2bal, b_tnt], axis=1)], axis=1).astype(np.float32)
        wd6, rec6 = select_lowdim_wd(x6, tiers_tr, event_tr, times_tr, fit_events, inner_halves)
        selection_log[f"f{fid}_oos_sym6"] = {"selected_wd": wd6, **rec6}
        pg, pp = train_explain_away_cum(x6, tiers_tr, event_tr, times_tr, fit_events, weight_decay=wd6)
        oof_probs["oos_sym6_global"][held_m] = pg[held_m]
        oof_probs["oos_sym6_prog10"][held_m] = pp[held_m]
        fold_full_scores["oos_sym6_global"][fid] = exp_of(pg)
        fold_full_scores["oos_sym6_prog10"][fid] = exp_of(pp)

        # 3b) oos_sym9_dc：九列分离 DINO 与 CLIP 权重
        x9 = np.concatenate(
            [logits["dino"], logits["clip"], np.stack([b_lin, b_v2bal, b_tnt], axis=1)], axis=1
        ).astype(np.float32)
        wd9, rec9 = select_lowdim_wd(x9, tiers_tr, event_tr, times_tr, fit_events, inner_halves)
        selection_log[f"f{fid}_oos_sym9_dc"] = {"selected_wd": wd9, **rec9}
        pg, pp = train_explain_away_cum(x9, tiers_tr, event_tr, times_tr, fit_events, weight_decay=wd9)
        oof_probs["oos_sym9_dc_global"][held_m] = pg[held_m]
        oof_probs["oos_sym9_dc_prog10"][held_m] = pp[held_m]
        fold_full_scores["oos_sym9_dc_global"][fid] = exp_of(pg)
        fold_full_scores["oos_sym9_dc_prog10"][fid] = exp_of(pp)

        # 3c) decoupled_wd：高维样本内列与低维样本外标量列分组解耦正则
        xd = np.concatenate([j_scaled, np.stack([b_lin, b_v2bal, b_tnt], axis=1)], axis=1).astype(np.float32)
        pg, pp = train_explain_away_cum(
            xd,
            tiers_tr,
            event_tr,
            times_tr,
            fit_events,
            weight_decay=REFERENCE_WD,
            split_dim=1152,
            weight_decay_low=0.15,
        )
        oof_probs["decoupled_wd_global"][held_m] = pg[held_m]
        oof_probs["decoupled_wd_prog10"][held_m] = pp[held_m]
        fold_full_scores["decoupled_wd_global"][fid] = exp_of(pg)
        fold_full_scores["decoupled_wd_prog10"][fid] = exp_of(pp)

        # 3d) oos_combiner：17 参数概率组合器 + 0.45 渐进锦标赛
        comb_extra = np.stack([b_lin, b_v2bal, b_tnt], axis=1).astype(np.float32)
        comb_params = fit_calibrated_combiner(modal_probs["joint"], comb_extra, tiers_tr, event_tr, fit_events)
        comb_all = apply_combiner(modal_probs["joint"], comb_extra, comb_params)
        sh1, sh2 = calibrate_survival_shifts(comb_all, tiers_tr, fit_m)
        comb_prog = apply_progressive_tournament_np(
            comb_all, event_tr, times_tr, (TOURNEY_ALPHA, TOURNEY_ALPHA, TOURNEY_ALPHA), (sh1, sh2), progressive=True
        )
        oof_probs["oos_combiner_global"][held_m] = comb_all[held_m]
        oof_probs["oos_combiner_prog10"][held_m] = comb_prog[held_m]
        fold_full_scores["oos_combiner_global"][fid] = exp_of(comb_all)
        fold_full_scores["oos_combiner_prog10"][fid] = exp_of(comb_prog)
        oos_cache[f"f{fid}_combiner_params"] = comb_params.astype(np.float32)

        print(f"  fold {fid} done at {time.monotonic() - started:.1f}s", flush=True)

    bad = {name: err for name, err in repro_errors.items() if err >= 1e-6}
    print("\n=== REPRODUCTION GATE (max abs error vs iter4.1 OOF) ===", flush=True)
    for name, err in repro_errors.items():
        print(f"  {name:26s} max_abs_err={err:.3e}", flush=True)
    if bad:
        raise AssertionError(f"复现闸失败: {bad}")

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "iter6a_oos_cache.npz", **oos_cache, fingerprints=np.array(ctx["train_fps"]))
    np.savez(args.out / "oof_iter6a_probs.npz", fingerprints=np.array(ctx["train_fps"]), **oof_probs)

    results = evaluate_methods(oof_probs, fold_full_scores, ctx, args)
    refs = ("baseline_joint", "iter3_ea_clean_prog10", "iter4_1_v2bal_prog10")
    paired_vs = {}
    for m in new_methods:
        paired_vs[m] = {
            f"vs_{ref}": {
                "ap_ge3": paired_event_diff(
                    {"by_event": results[m]["by_event_ap3"]}, {"by_event": results[ref]["by_event_ap3"]}
                ),
                "sim088_aes_1to3": paired_event_diff(results[m]["sim088_aes_1to3"], results[ref]["sim088_aes_1to3"]),
                "golden_all": paired_event_diff(results[m]["golden_all"], results[ref]["golden_all"]),
            }
            for ref in refs
        }

    write_json(
        args.out / "report.json",
        {
            "experiment": "iter6a_oos_fusion_20261127",
            "scope": "v2 train 14 events 3-fold OOF with inner-2-fold event CV; val/test strictly untouched",
            "hypothesis": (
                "1152-dim in-sample j_scaled under wd=3.6 suppresses transferable layout/physics scalar branches; "
                "strictly OOS low-dim logits and decoupled weight decay restore their weight"
            ),
            "reproduction_gate": {
                "max_abs_error": repro_errors,
                "threshold": 1e-6,
                "reference": str(args.iter4_dir / "oof_iter4_1_probs.npz"),
            },
            "oos_feature_shapes": oos_feature_shapes,
            "wd_selection": selection_log,
            "methods": results,
            "paired_vs_references": paired_vs,
            "provenance": {
                "iter3_branch_cache_sha256": digest(args.iter3_branch_cache),
                "iter4_oof_sha256": digest(args.iter4_dir / "oof_iter4_1_probs.npz"),
                "script_sha256": digest(Path(__file__)),
                "elapsed_seconds": round(time.monotonic() - started, 2),
            },
        },
    )

    print("\n=== ITERATION 6A EQUAL-FOOTING OOS FUSION (v2 train 14-event OOF) ===", flush=True)
    hdr = (
        f"{'Method':26s} | {'AP>=3':6s} | {'AP>=1':6s} | {'Rec4':6s} | {'SegVar':6s} "
        f"| {'Sim1-3':6s} | {'Shal13':6s} | {'Golden':6s} | {'P3_g3':6s} | {'TaoHong':7s} | {'AbsD2':6s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for m in methods:
        r = results[m]
        print(
            f"{m:26s} | {r['ap_ge3']:.4f} | {r['ap_ge1']:.4f} | {r['balanced_recall_4tier']:.4f} "
            f"| {r['between_segment_variance_share']:.4f} | {r['sim088_aes_1to3']['event_macro']:.4f} "
            f"| {r['shallow_aes_1to3']['event_macro']:.4f} | {r['golden_all']['event_macro']:.4f} "
            f"| {r['golden_p3_gap_ge3']['event_macro']:.4f} | {r['taohong_botanical_ap3']:.4f} "
            f"| {r['abs_heldout_dstar_ge2']:.4f}",
            flush=True,
        )
    print("\n--- paired AP>=3 vs iter4_1_v2bal_prog10 ---", flush=True)
    for m in new_methods:
        dv = paired_vs[m]["vs_iter4_1_v2bal_prog10"]["ap_ge3"]
        print(f"  {m:26s}: {dv['mean']:+.4f} {dv['event_bootstrap95']} ({dv['positive_events']}/14)", flush=True)
    print("\n--- paired AP>=3 vs baseline_joint ---", flush=True)
    for m in new_methods:
        dv = paired_vs[m]["vs_baseline_joint"]["ap_ge3"]
        print(f"  {m:26s}: {dv['mean']:+.4f} {dv['event_bootstrap95']} ({dv['positive_events']}/14)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
