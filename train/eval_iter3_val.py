"""迭代 3 冻结候选在 v2 val 四事件上的单次正式里程碑验真（严禁触碰 test，严禁据 val 调参）。

预登记见 EXECUTION-LOG.md 2026-11-26「迭代 3 冻结候选在 v2 val 四事件上的单次正式里程碑验真」：
1. 全部模型权重、K=16 无监督视觉原型、特征归一化统计、融合器参数与渐进锦标赛竞争强度 100% 仅由
   v2 train 14 个事件决定（融合层与 ExplainAway 头使用 train 三折样本外分支预测拟合，防样本内膨胀）；
2. 启动前对 baseline_joint 在 val 上的正式成绩（AP>=3=0.1660, 四档平均召回=0.2900）执行逐位复现硬闸；
3. 对 val 4 个未见事件（5437 张）仅做单次前向推断（事件内无标签均值方差标准化与无标签拍摄时间序赛制），
   按统一协议 photo-rating-v2-20261014 输出完整排序、四档分档、预算纯度/召回及同段构图/段间方差诊断。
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "audit"))
sys.path.insert(0, str(ROOT))
from photodb_paths import AUDIT_PIPELINE_ROOT, CACHE_ROOT, PHOTOS_DB, TRAIN_PIPELINE_ROOT  # noqa: E402
import rating_baseline as rb
from evaluation_protocol import RATING_VERSION, binary_ranking, digest, ranking_metrics, write_json
from iter1_tech_factor import (
    ContentAwareTechNet,
    TechPairSampler,
    audit_and_classify_pairs,
    build_padded_native_tensors,
    load_or_pack_cv,
    macro_and_ci,
    paired_event_diff,
    score_margin_correct,
)
from iter2_partition_comp import (
    BalancedSegmentSampler,
    between_segment_variance_share,
    build_clean_global_phys,
    build_within_segment_window_pairs,
)
from iter2b_soft_slot_comp import (
    MirrorCompScorer,
    PROTO_K as SLOT_PROTO_K,
    compute_fold_views,
    fit_patch_kmeans,
)
from iter3_tournament_and_fusion import (
    apply_combiner,
    apply_progressive_tournament_np,
    calibrate_survival_shifts,
    fit_calibrated_combiner,
    train_explain_away_head,
    zscore_by_event,
)
from scene_comparator import segments_of, similar_edges
from within_scene_audit import capture_seconds


def fit_full_train_slot_and_predict_val(
    train_foundation: Path,
    val_foundation: Path,
    tr_spatial_cv32: np.ndarray,
    val_spatial_cv32: np.ndarray,
    tr_global_phys: np.ndarray,
    val_global_phys: np.ndarray,
    order_tr: np.ndarray,
    order_val: np.ndarray,
    sim_l: np.ndarray,
    sim_r: np.ndarray,
    phys_eq: np.ndarray,
    win_l: np.ndarray,
    win_r: np.ndarray,
    tiers_tr: np.ndarray,
    event_tr: np.ndarray,
    train_events: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """在全量 14 个 train 事件上拟合 K=16 软原型构图网（3 种子均值）并单次推理 val。"""
    tr_patches = np.load(train_foundation / "patches.f16.npy", mmap_mode="r")
    tr_shapes = np.load(train_foundation / "grid_shapes.i16.npy")
    tr_offsets = np.load(train_foundation / "grid_offsets.i64.npy")

    val_patches = np.load(val_foundation / "patches.f16.npy", mmap_mode="r")
    val_shapes = np.load(val_foundation / "grid_shapes.i16.npy")
    val_offsets = np.load(val_foundation / "grid_offsets.i64.npy")

    centers = fit_patch_kmeans(tr_patches, tr_offsets, order_tr, SLOT_PROTO_K, seed=20261126)
    zo_tr_f, zm_tr_f, _ = compute_fold_views(
        tr_patches, tr_shapes, tr_offsets, tr_spatial_cv32, tr_global_phys, centers
    )
    zo_val_f, zm_val_f, _ = compute_fold_views(
        val_patches, val_shapes, val_offsets, val_spatial_cv32, val_global_phys, centers
    )

    zo_tr_raw, zm_tr_raw = zo_tr_f[order_tr], zm_tr_f[order_tr]
    zo_val_raw, zm_val_raw = zo_val_f[order_val], zm_val_f[order_val]

    fit_cat = np.concatenate([zo_tr_raw, zm_tr_raw], axis=0)
    mu = fit_cat.mean(axis=0, keepdims=True)
    sd = np.maximum(fit_cat.std(axis=0, keepdims=True), 1e-5)

    zo_tr_gpu = torch.from_numpy(((zo_tr_raw - mu) / sd).clip(-8.0, 8.0).astype(np.float32)).cuda()
    zm_tr_gpu = torch.from_numpy(((zm_tr_raw - mu) / sd).clip(-8.0, 8.0).astype(np.float32)).cuda()
    zo_val_gpu = torch.from_numpy(((zo_val_raw - mu) / sd).clip(-8.0, 8.0).astype(np.float32)).cuda()
    zm_val_gpu = torch.from_numpy(((zm_val_raw - mu) / sd).clip(-8.0, 8.0).astype(np.float32)).cuda()

    sampler = BalancedSegmentSampler(sim_l, sim_r, phys_eq, win_l, win_r, tiers_tr, event_tr, train_events)
    outs = {}
    for key, is_lin in (("linear", True), ("full", False)):
        preds = np.zeros((3, len(order_val)), dtype=np.float32)
        for s_idx in range(3):
            seed = 12000 + 37 * s_idx + (0 if is_lin else 11)
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = MirrorCompScorer(zo_tr_gpu.shape[1], linear_only=is_lin).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.25)
            net.train()
            for _ in range(1000):
                p_i, n_i = sampler.draw(rng, 256)
                idx_b = torch.as_tensor(np.concatenate([p_i, n_i]), device="cuda", dtype=torch.long)
                u_b = net(zo_tr_gpu[idx_b], zm_tr_gpu[idx_b])
                loss = F.softplus(-(u_b[: len(p_i)] - u_b[len(p_i) :])).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                preds[s_idx] = net(zo_val_gpu, zm_val_gpu).cpu().numpy()
        outs[key] = preds.mean(axis=0)
    return outs["linear"], outs["full"]


def fit_full_train_tech_and_predict_val(
    scalars_tr_raw: np.ndarray,
    scalars_val_raw: np.ndarray,
    tr_tokens_gpu: torch.Tensor,
    tr_cv_gpu: torch.Tensor,
    tr_coords_gpu: torch.Tensor,
    tr_mask_gpu: torch.Tensor,
    val_tokens_gpu: torch.Tensor,
    val_cv_gpu: torch.Tensor,
    val_coords_gpu: torch.Tensor,
    val_mask_gpu: torch.Tensor,
    sim_l: np.ndarray,
    sim_r: np.ndarray,
    sim_cos: np.ndarray,
    tiers_tr: np.ndarray,
    event_tr: np.ndarray,
    phys_eq: np.ndarray,
    clear_tech: np.ndarray,
    train_events: list[str],
) -> np.ndarray:
    """在全量 14 个 train 事件上拟合 tech_no_tie 空间焦点物理网（3 种子均值）并单次推理 val。"""
    mu = scalars_tr_raw.mean(axis=0, keepdims=True)
    sd = np.maximum(scalars_tr_raw.std(axis=0, keepdims=True), 1e-5)
    sc_tr_gpu = torch.from_numpy(((scalars_tr_raw - mu) / sd).astype(np.float32)).cuda()
    sc_val_gpu = torch.from_numpy(((scalars_val_raw - mu) / sd).astype(np.float32)).cuda()

    ev_to_id = {e: i for i, e in enumerate(train_events)}
    ev_targets = torch.tensor([ev_to_id[e] for e in event_tr.tolist()], device="cuda", dtype=torch.long)

    sampler = TechPairSampler(sim_l, sim_r, sim_cos, tiers_tr, event_tr, phys_eq, clear_tech, train_events)
    preds = np.zeros((3, len(scalars_val_raw)), dtype=np.float32)
    steps = 1200
    for s_idx in range(3):
        seed = 15000 + 53 * s_idx
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = ContentAwareTechNet(scalars_tr_raw.shape[1], len(train_events), spatial=True).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-2)
        net.train()
        for st in range(steps):
            p_i, n_i = sampler.sample_contrast(rng, 256)
            pair_idx = torch.as_tensor(np.concatenate([p_i, n_i]), device="cuda", dtype=torch.long)
            grl_a = 0.15 * min(1.0, st / (steps * 0.5))
            out_b, ev_log = net(
                sc_tr_gpu[pair_idx], tr_tokens_gpu[pair_idx], tr_cv_gpu[pair_idx],
                tr_coords_gpu[pair_idx], tr_mask_gpu[pair_idx], grl_alpha=grl_a
            )
            loss = F.softplus(-(out_b[: len(p_i)] - out_b[len(p_i) :])).mean()
            if ev_log is not None:
                loss = loss + F.cross_entropy(ev_log, ev_targets[pair_idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            arr = np.empty(len(scalars_val_raw), dtype=np.float32)
            for start in range(0, len(scalars_val_raw), 256):
                sl = torch.arange(start, min(len(scalars_val_raw), start + 256), device="cuda", dtype=torch.long)
                arr[start : start + len(sl)] = net(
                    sc_val_gpu[sl], val_tokens_gpu[sl], val_cv_gpu[sl],
                    val_coords_gpu[sl], val_mask_gpu[sl], grl_alpha=0.0
                )[0].cpu().numpy()
            preds[s_idx] = arr
    return preds.mean(axis=0)


def select_alpha_on_train_oof(
    tr_probs: np.ndarray,
    tiers_tr: np.ndarray,
    event_tr: np.ndarray,
    times_tr: np.ndarray,
    train_events: list[str],
    sh_pair: tuple[float, float],
    progressive_flag: bool,
) -> tuple[float, float, float]:
    """仅在 train 14 事件样本外概率上选定渐进锦标赛竞争强度 alpha（零触碰 val）。"""
    alpha_grid = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75)
    chosen = []
    for r_idx, thr in enumerate((1, 2, 3)):
        best_ak, best_ap = 0.0, -1.0
        for cand_a in alpha_grid:
            trial_alphas = [0.30, 0.30, 0.30]
            trial_alphas[r_idx] = cand_a
            p_trial = apply_progressive_tournament_np(
                tr_probs, event_tr, times_tr, tuple(trial_alphas), sh_pair, progressive=progressive_flag
            )
            ap_val = float(
                np.mean(
                    [
                        binary_ranking(
                            tiers_tr[event_tr == e] >= thr,
                            p_trial[event_tr == e, thr:].sum(axis=1),
                        )["ap"]
                        for e in train_events
                    ]
                )
            )
            if ap_val > best_ap:
                best_ap, best_ak = ap_val, cand_a
        chosen.append(best_ak)
    return (chosen[0], chosen[1], chosen[2])


def main() -> int:
    """执行迭代 3 冻结架构在 v2 val 四事件上的单次正式评估与全协议报告导出。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-foundation", type=Path, default=CACHE_ROOT / "native-foundation-v1-train-20261125"
    )
    parser.add_argument(
        "--train-packed-cv", type=Path, default=TRAIN_PIPELINE_ROOT / "iter1_tech_factor_20261125/packed_cv_train.npz"
    )
    parser.add_argument(
        "--val-cv-cache", type=Path, default=CACHE_ROOT / "cv-preview1024-display-plane-v3-val-20261126"
    )
    parser.add_argument(
        "--val-foundation", type=Path, default=CACHE_ROOT / "native-foundation-v1-val-20261126"
    )
    parser.add_argument(
        "--iter1-oof", type=Path, default=TRAIN_PIPELINE_ROOT / "iter1_tech_factor_20261125/oof_tech_scores.npz"
    )
    parser.add_argument(
        "--iter2b-oof", type=Path, default=TRAIN_PIPELINE_ROOT / "iter2b_soft_slot_comp_20261125/oof_soft_slot_scores.npz"
    )
    parser.add_argument(
        "--iter3-oof", type=Path, default=TRAIN_PIPELINE_ROOT / "iter3_tournament_and_fusion_20261125/oof_iter3_probs.npz"
    )
    parser.add_argument("--db", type=Path, default=PHOTOS_DB)
    parser.add_argument("--branch-cache", type=Path, default=None, help="可选复用已算好的 val 分支预测 npz")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    started = time.monotonic()
    threadpool_limits(2)
    inputs = argparse.Namespace(
        photos=AUDIT_PIPELINE_ROOT / "m3_pairs_v2_20260924b/photos.csv",
        split_json=ROOT / "data/split-v2-20260924.json",
        features=TRAIN_PIPELINE_ROOT / "recovery_work/corrected_features.npz",
        local=TRAIN_PIPELINE_ROOT / "recovery_work/rescored_lora_v2/scores.csv",
        global_scores=TRAIN_PIPELINE_ROOT / "recovery_work/corrected_rank/clip_scores.csv",
    )
    metadata, fps_all, features, references = rb.load_inputs(inputs)
    split_cfg = json.loads(inputs.split_json.read_text(encoding="utf-8"))
    val_events = list(split_cfg["val"])
    if len(val_events) != 4:
        raise ValueError(f"预期 4 个 val 事件，实际 {len(val_events)}")

    tiers_all = np.array([min(int(metadata[fp]["rating_raw"]), 3) for fp in fps_all])
    event_all = np.array([metadata[fp]["event"] for fp in fps_all])
    split_all = np.array([metadata[fp]["split"] for fp in fps_all])
    seg_all = np.array([metadata[fp]["event"] + "|" + metadata[fp]["seg_id"] for fp in fps_all])

    # 硬隔离断言：绝不抽取 test 索引进入任何模型拟合或评估
    tr_idx = np.flatnonzero(split_all == "train")
    val_idx = np.flatnonzero(split_all == "val")
    if set(event_all[val_idx].tolist()) != set(val_events):
        raise ValueError("val 事件集合不匹配")
    if np.any(split_all[tr_idx] == "test") or np.any(split_all[val_idx] == "test"):
        raise AssertionError("禁止触碰 test")

    train_fps = [fps_all[i] for i in tr_idx]
    val_fps = [fps_all[i] for i in val_idx]
    train_events = sorted(
        set(event_all[tr_idx].tolist()),
        key=lambda ev: hashlib.sha256(("20260926:" + ev).encode()).hexdigest(),
    )

    tiers_tr = tiers_all[tr_idx]
    event_tr = event_all[tr_idx]
    seg_tr = seg_all[tr_idx]
    dino_tr = (features["dino"][tr_idx] / np.sqrt(384.0)).astype(np.float32)

    tiers_val = tiers_all[val_idx]
    event_val = event_all[val_idx]
    seg_val = seg_all[val_idx]
    dino_val = (features["dino"][val_idx] / np.sqrt(384.0)).astype(np.float32)

    # 1) 复现并核验正式 baseline_joint 在 val 上的成绩硬闸 (AP>=3=0.1660, Rec4=0.2900)
    threadpool_limits(2)
    coef_joint, fit_rec_joint = rb.fit_classifier(
        features["joint"][tr_idx], tiers_tr, event_tr.tolist(), 0.1, "event_class"
    )
    base_val_probs = rb.predict(features["joint"][val_idx], coef_joint)
    base_val_metrics = rb.measure(metadata, dict(zip(val_fps, base_val_probs.tolist())), val_events)
    base_ap3 = base_val_metrics["ranking"]["3"]["ap_macro"]
    base_rec4 = base_val_metrics["rating"]["balanced_accuracy_macro"]
    print(f"Parity gate baseline_joint on val: AP>=3={base_ap3:.6f}, Rec4={base_rec4:.6f}", flush=True)
    if abs(base_ap3 - 0.16597) > 2e-4 or abs(base_rec4 - 0.2900) > 2e-4:
        raise RuntimeError(f"baseline_joint val 复现偏离正式快照: AP>=3={base_ap3}, Rec4={base_rec4}")

    # 2) 加载 train 与 val 的对齐物理 + 原生宽高比底座
    tr_found_fps = json.loads((args.train_foundation / "fingerprints.json").read_text(encoding="utf-8"))
    tr_row_of = {fp: idx for idx, fp in enumerate(tr_found_fps)}
    order_tr = np.array([tr_row_of[fp] for fp in train_fps], dtype=np.int64)

    val_found_fps = json.loads((args.val_foundation / "fingerprints.json").read_text(encoding="utf-8"))
    val_row_of = {fp: idx for idx, fp in enumerate(val_found_fps)}
    order_val = np.array([val_row_of[fp] for fp in val_fps], dtype=np.int64)

    with np.load(args.train_packed_cv, allow_pickle=False) as arc:
        tr_spatial_cv32 = arc["spatial_planes"].astype(np.float32)
        tr_rigid_found = arc["rigid_features"].astype(np.float32)
    tr_geom_found = np.load(args.train_foundation / "geom_attitude.f32.npy")
    tr_global_phys = build_clean_global_phys(tr_rigid_found, tr_geom_found)

    val_orig_shapes = np.load(args.val_foundation / "orig_shapes.i32.npy")
    val_spatial_cv32, val_rigid_found = load_or_pack_cv(
        args.val_cv_cache, val_found_fps, val_orig_shapes, args.out / "packed_cv_val.npz"
    )
    val_geom_found = np.load(args.val_foundation / "geom_attitude.f32.npy")
    val_global_phys = build_clean_global_phys(val_rigid_found, val_geom_found)

    times_map = capture_seconds(args.db)
    times_tr = np.array([times_map[fp] for fp in train_fps], dtype=np.float64)
    times_val = np.array([times_map[fp] for fp in val_fps], dtype=np.float64)

    conn = sqlite3.connect(f"file:{Path(args.db).as_posix()}?mode=ro", uri=True)
    ret_map = dict(conn.execute("SELECT fingerprint, COALESCE(is_retouched, 0) FROM photos").fetchall())
    conn.close()
    retouched_val = np.array([int(ret_map.get(fp, 0)) for fp in val_fps], dtype=np.int32)

    # 3) 在全量 14 个 train 事件上训练冻结的构图分支 (slot_linear / slot_full) 与空间物理分支 (tech_no_tie)
    args.out.mkdir(parents=True, exist_ok=True)
    branch_cache_path = args.branch_cache or (args.out / "val_branch_cache.npz")
    if branch_cache_path.exists():
        print(f"Reusing cached val branch predictions from {branch_cache_path}...", flush=True)
        bc = np.load(branch_cache_path, allow_pickle=False)
        val_slot_lin = bc["val_slot_lin"]
        val_slot_full = bc["val_slot_full"]
        val_tech_nt = bc["val_tech_nt"]
    else:
        sim_l_tr, sim_r_tr, sim_cos_tr = similar_edges(segments_of(np.arange(len(train_fps)), seg_tr), dino_tr)
        tr_rigid = tr_rigid_found[order_tr]
        tr_geom = tr_geom_found[order_tr]
        strata_tr = audit_and_classify_pairs(sim_l_tr, sim_r_tr, sim_cos_tr, tiers_tr, tr_rigid, tr_geom)
        win_l_tr, win_r_tr, _ = build_within_segment_window_pairs(seg_tr, times_tr, dino_tr, tiers_tr, window_radius=10)

        print("Training frozen SoftSlotCompNet (linear + full, 3 seeds) on 14 train events...", flush=True)
        val_slot_lin, val_slot_full = fit_full_train_slot_and_predict_val(
            args.train_foundation, args.val_foundation,
            tr_spatial_cv32, val_spatial_cv32, tr_global_phys, val_global_phys,
            order_tr, order_val, sim_l_tr, sim_r_tr, strata_tr["phys_equivalent"],
            win_l_tr, win_r_tr, tiers_tr, event_tr, train_events,
        )

        print("Training frozen ContentAwareTechNet (tech_no_tie, 3 seeds) on 14 train events...", flush=True)
        tr_tok_f, tr_cv_f, _, tr_coord_f, tr_mask_f = build_padded_native_tensors(args.train_foundation, tr_spatial_cv32)
        val_tok_f, val_cv_f, _, val_coord_f, val_mask_f = build_padded_native_tensors(args.val_foundation, val_spatial_cv32)

        scalars_tr_raw = np.concatenate([tr_rigid, tr_geom], axis=1)
        scalars_val_raw = np.concatenate([val_rigid_found[order_val], val_geom_found[order_val]], axis=1)
        val_tech_nt = fit_full_train_tech_and_predict_val(
            scalars_tr_raw, scalars_val_raw,
            tr_tok_f[order_tr].cuda(), tr_cv_f[order_tr].cuda(), tr_coord_f[order_tr].cuda(), tr_mask_f[order_tr].cuda(),
            val_tok_f[order_val].cuda(), val_cv_f[order_val].cuda(), val_coord_f[order_val].cuda(), val_mask_f[order_val].cuda(),
            sim_l_tr, sim_r_tr, sim_cos_tr, tiers_tr, event_tr,
            strata_tr["phys_equivalent"], strata_tr["clear_tech_delta"], train_events,
        )
        del tr_tok_f, tr_cv_f, tr_coord_f, tr_mask_f, val_tok_f, val_cv_f, val_coord_f, val_mask_f
        torch.cuda.empty_cache()
        np.savez(branch_cache_path, val_slot_lin=val_slot_lin, val_slot_full=val_slot_full, val_tech_nt=val_tech_nt)

    # 4) 利用 train 14 事件的严格三折样本外分支预测拟合冻结融合头、ProgTourney10 参数与 ExplainAway 头
    oof_base_tr = np.load(args.iter3_oof)["baseline_joint"]
    oof_tech_tr = np.load(args.iter1_oof)["tech_no_tie_mean"]
    it2b_oof = np.load(args.iter2b_oof)
    oof_sl_lin_tr = it2b_oof["slot_linear_mean"]
    oof_sl_full_tr = it2b_oof["slot_full_mean"]

    tr_extra = np.stack(
        [
            zscore_by_event(oof_sl_lin_tr, event_tr),
            zscore_by_event(oof_sl_full_tr, event_tr),
            zscore_by_event(oof_tech_tr, event_tr),
        ],
        axis=1,
    )
    val_extra = np.stack(
        [
            zscore_by_event(val_slot_lin, event_val),
            zscore_by_event(val_slot_full, event_val),
            zscore_by_event(val_tech_nt, event_val),
        ],
        axis=1,
    )

    comb_params = fit_calibrated_combiner(oof_base_tr, tr_extra, tiers_tr, event_tr, train_events)
    tr_clean_fused_oof = apply_combiner(oof_base_tr, tr_extra, comb_params)
    val_clean_fused = apply_combiner(base_val_probs, val_extra, comb_params)

    sh_tr = calibrate_survival_shifts(tr_clean_fused_oof, tiers_tr, np.ones(len(train_fps), dtype=bool))
    frozen_alpha_prog = select_alpha_on_train_oof(
        tr_clean_fused_oof, tiers_tr, event_tr, times_tr, train_events, sh_tr, progressive_flag=True
    )
    val_clean_prog = apply_progressive_tournament_np(
        val_clean_fused, event_val, times_val, frozen_alpha_prog, sh_tr, progressive=True
    )

    # ExplainAway clean (joint + 样本外自训构图物理分支，在 14 个 train 事件上套可微渐进赛制训练，单次推理 val)
    j_tr_scaled = (features["joint"][tr_idx] / math.sqrt(384.0)).astype(np.float32)
    j_val_scaled = (features["joint"][val_idx] / math.sqrt(384.0)).astype(np.float32)
    x_ea_tr_val = np.concatenate(
        [
            np.vstack([j_tr_scaled, j_val_scaled]),
            np.vstack([(tr_extra * 0.35).astype(np.float32), (val_extra * 0.35).astype(np.float32)]),
        ],
        axis=1,
    )
    tiers_tr_val = np.concatenate([tiers_tr, np.zeros(len(val_fps), dtype=tiers_tr.dtype)])  # val 标签置零且绝不进入 fit_events!
    ev_tr_val = np.concatenate([event_tr, event_val])
    times_tr_val = np.concatenate([times_tr, times_val])

    ea_glob_both, ea_tour_both = train_explain_away_head(
        x_ea_tr_val, tiers_tr_val, ev_tr_val, times_tr_val, train_events, tourney_alpha=0.45
    )
    val_ea_glob = ea_glob_both[len(train_fps) :]
    val_ea_tour = ea_tour_both[len(train_fps) :]

    # 5) 统一协议评估 (photo-rating-v2-20261014) 与同段构图/段间方差诊断
    val_probs_by_method = {
        "baseline_joint": base_val_probs,
        "clean_self_fused": val_clean_fused,
        "clean_prog_tourney10": val_clean_prog,
        "explain_away_clean_global": val_ea_glob,
        "explain_away_clean_prog_tourney10": val_ea_tour,
    }

    sim_l_v, sim_r_v, _ = similar_edges(segments_of(np.arange(len(val_fps)), seg_val), dino_val)
    cross_v = tiers_val[sim_l_v] != tiers_val[sim_r_v]
    sl_vc, sr_vc = sim_l_v[cross_v], sim_r_v[cross_v]
    w_v = np.where(tiers_val[sl_vc] > tiers_val[sr_vc], sl_vc, sr_vc)
    l_v = np.where(tiers_val[sl_vc] > tiers_val[sr_vc], sr_vc, sl_vc)
    ev_v088 = event_val[w_v]
    aes_v = tiers_val[l_v] >= 1

    win_lv, win_rv, _ = build_within_segment_window_pairs(seg_val, times_val, dino_val, tiers_val, window_radius=10)
    ev_win_v = event_val[win_lv]
    ret_val_evs = [ev for ev in val_events if np.any(retouched_val[event_val == ev] == 1)]

    protocol_models = {}
    diagnostics = {}
    paired_vs_base = {}
    for m_name, p4_raw in val_probs_by_method.items():
        # 严格转为 float64 并归一化，消除 float32 在 1e-7 容差处的行和舍入残差
        p4 = np.clip(p4_raw.astype(np.float64), 0.0, 1.0)
        p4 = p4 / p4.sum(axis=1, keepdims=True)
        val_probs_by_method[m_name] = p4
        prob_map = dict(zip(val_fps, p4.tolist()))
        m_res = rb.measure(metadata, prob_map, val_events)
        protocol_models[m_name] = m_res

        exp_sc = (p4 * np.arange(4)[None, :]).sum(axis=1)
        p_ge3 = p4[:, 3]
        ret_by_ev = {
            ev: binary_ranking(retouched_val[event_val == ev] == 1, p_ge3[event_val == ev])["ap"]
            for ev in ret_val_evs
        }
        diagnostics[m_name] = {
            "between_segment_variance_share": between_segment_variance_share(p_ge3, event_val, seg_val, val_events),
            "sim088_all": macro_and_ci(score_margin_correct(exp_sc, w_v, l_v), ev_v088),
            "sim088_aes_1to3": macro_and_ci(score_margin_correct(exp_sc, w_v[aes_v], l_v[aes_v]), ev_v088[aes_v]),
            "win_lt088_all": macro_and_ci(score_margin_correct(exp_sc, win_lv, win_rv), ev_win_v),
            "retouched_ap": float(np.mean(list(ret_by_ev.values()))) if ret_by_ev else None,
            "by_event_retouched_ap": ret_by_ev,
        }
        if m_name != "baseline_joint":
            paired_vs_base[m_name] = {
                "ap_ge3": rb.paired_difference(m_res, base_val_metrics, "ranking", "ap"),
                "balanced_recall_4tier": rb.paired_difference(m_res, base_val_metrics, "rating", "balanced_accuracy"),
                "sim088_aes_1to3": paired_event_diff(
                    diagnostics[m_name]["sim088_aes_1to3"], diagnostics["baseline_joint"]["sim088_aes_1to3"]
                ),
            }

    rank_sum_ref = {"ranking": ranking_metrics(metadata, references["rank_sum"], val_events)}

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out / "val_iter3_probs.npz",
        fingerprints=np.array(val_fps),
        val_slot_lin=val_slot_lin,
        val_slot_full=val_slot_full,
        val_tech_nt=val_tech_nt,
        **val_probs_by_method,
    )

    report = {
        "version": RATING_VERSION,
        "experiment": "val_eval_iter3_frozen_20261126",
        "scope": "Single frozen evaluation on v2 val (4 events, 5437 photos); 100% parameters fit on 14 train events; test untouched",
        "frozen_hyperparameters_from_train": {
            "combiner_tau": round(float(comb_params[0]), 4),
            "clean_prog_tourney_alphas": frozen_alpha_prog,
            "survival_shifts_from_train": [round(sh_tr[0], 4), round(sh_tr[1], 4)],
            "explain_away_tourney_alpha": 0.45,
            "baseline_joint_fit": fit_rec_joint,
        },
        "references": {"rank_sum": rank_sum_ref},
        "models": protocol_models,
        "diagnostics": diagnostics,
        "paired_vs_baseline_joint": paired_vs_base,
        "provenance": {
            "train_foundation_identity_sha256": digest(args.train_foundation / "identity.json"),
            "val_cv_identity_sha256": digest(args.val_cv_cache / "identity.json"),
            "val_foundation_identity_sha256": digest(args.val_foundation / "identity.json"),
            "iter1_oof_sha256": digest(args.iter1_oof),
            "iter2b_oof_sha256": digest(args.iter2b_oof),
            "iter3_oof_sha256": digest(args.iter3_oof),
            "script_sha256": digest(Path(__file__)),
            "elapsed_seconds": round(time.monotonic() - started, 2),
        },
    }
    write_json(args.out / "result.json", report)

    print("\n=== OFFICIAL FROZEN EVALUATION ON v2 VAL (4 EVENTS, 5437 PHOTOS) ===", flush=True)
    print(f"Reference rank_sum: AP>=3={rank_sum_ref['ranking']['3']['ap_macro']:.4f} (closure={rank_sum_ref['ranking']['3']['ap_closure']:.4f})", flush=True)
    hdr = (
        f"{'Method':34s} | {'AP>=3':6s} | {'Close':6s} | {'AP>=2':6s} | {'AP>=1':6s} | "
        f"{'Rec4':6s} | {'0/1/2/>=3 Recall':21s} | {'SegVar':6s} | {'Sim1-3':6s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for m_name in val_probs_by_method:
        pm = protocol_models[m_name]
        dg = diagnostics[m_name]
        rk3 = pm["ranking"]["3"]
        rk2 = pm["ranking"]["2"]
        rk1 = pm["ranking"]["1"]
        rt = pm["rating"]
        recs = "/".join(f"{rt['class_recall_macro'][str(c)]:.3f}" for c in range(4))
        print(
            f"{m_name:34s} | {rk3['ap_macro']:.4f} | {rk3['ap_closure']:.4f} | {rk2['ap_macro']:.4f} | "
            f"{rk1['ap_macro']:.4f} | {rt['balanced_accuracy_macro']:.4f} | {recs:21s} | "
            f"{dg['between_segment_variance_share']:.4f} | {dg['sim088_aes_1to3']['event_macro']:.4f}",
            flush=True,
        )

    short_tag = {
        "baseline_joint": "base_joint",
        "clean_self_fused": "clean_fused",
        "clean_prog_tourney10": "clean_prog10",
        "explain_away_clean_global": "ea_global",
        "explain_away_clean_prog_tourney10": "ea_prog10",
    }
    print("\n=== PER-EVENT AP>=3 ON v2 VAL ===", flush=True)
    for ev in val_events:
        row_s = " | ".join(
            f"{short_tag[m]}:{protocol_models[m]['ranking']['3']['by_event'][ev]['ap']:.4f}"
            for m in val_probs_by_method
        )
        rand_ev = protocol_models["baseline_joint"]["ranking"]["3"]["by_event"][ev]["random_ap"]
        print(f"  {ev:22s} (rand={rand_ev:.4f}) -> {row_s}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
