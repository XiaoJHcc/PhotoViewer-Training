"""迭代 4.1：全量同段均衡训练的 198 维景深/合焦截断感知软槽分支 slot_v2_bal 受控验证（仅 v2 train 14 事件 OOF）。

预登记见 EXECUTION-LOG.md 2026-11-26「迭代 4.1」。基于迭代 4 正交归因锁定的精确事实：
1. tech_no_tie（窄维语义焦点 × 原图锐度）是 >=3★ 主体合焦核心正信号，不可从 s3 剔除；
2. 延续比连乘 c3 = σ(s1)σ(h2)σ(h3) 会将 1152 维 joint 在 s1 上的场景噪声乘入 P(>=3★)；
3. 旧 190 维 slot_full 缺少散景虚化与“仅对合焦物计分”的边缘截断不变量而误扣浅景深特写，仅用 1-3★ 子集训 slot_aes 又损失了 79% 同段配对量。

本脚本在完全固定迭代 3 的累计 BCE ExplainAway 训练器、正则与 tech_no_tie 分支的前提下，仅单变量检验：
- iter3_ea_clean: [slot_lin, slot_full_190, tech_nt] (原迭代 3 基准)
- iter4_1_v2bal:  [slot_lin, slot_v2_bal_198, tech_nt] (全量均衡对训练 198 维 3 题材软门控镜像头，1:1 替换旧 slot_full)
- iter4_1_v2both: [slot_lin, slot_v2_bal_198, slot_aes_198, tech_nt] (+纯 1-3★ 审美软槽分支)
- iter4_1_v2stance: 上行 + 零参数去共线性同机位双指数 (st_phys, st_tran)，量化“破窗 golden 增益 vs 连拍跳出中心微折损”边界。
严禁触碰 val 与 test。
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
import torch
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
from iter2b_soft_slot_comp import PROTO_K, fit_patch_kmeans
from iter3_tournament_and_fusion import fit_predict_joint_subset, train_explain_away_head, zscore_by_event
from iter4_decoupled_and_burst import (
    GENRE_CTX_IDX,
    GenreGatedMirrorScorer,
    compute_fold_views_v2,
    scale_zero_preserving,
)
from scene_comparator import segments_of, similar_edges
from within_scene_audit import capture_seconds


def train_slot_v2_balanced_subset(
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
    n_seeds: int = 2,
    with_shuffle: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """在全量均衡同段对（BalancedSegmentSampler）上训练 198 维景深感知 3 题材软门控镜像头 slot_v2_bal。"""
    fit_mask = np.isin(event_tr, fit_events)
    centers = fit_patch_kmeans(patches_mm, offsets_found, order_tr[fit_mask], PROTO_K, seed=seed_base)
    zo_f, zm_f, zs_f = compute_fold_views_v2(
        patches_mm, shapes_found, offsets_found, spatial_cv32_found, global_phys_found, centers, with_shuffle=with_shuffle
    )
    zo_raw, zm_raw = zo_f[order_tr], zm_f[order_tr]
    fit_cat = np.concatenate([zo_raw[fit_mask], zm_raw[fit_mask]], axis=0)
    mu = fit_cat.mean(axis=0, keepdims=True)
    sd = np.maximum(fit_cat.std(axis=0, keepdims=True), 1e-5)
    zo_gpu = torch.from_numpy(((zo_raw - mu) / sd).clip(-8.0, 8.0).astype(np.float32)).cuda()
    zm_gpu = torch.from_numpy(((zm_raw - mu) / sd).clip(-8.0, 8.0).astype(np.float32)).cuda()

    sampler = BalancedSegmentSampler(sim_l, sim_r, phys_eq, win_l, win_r, tiers_tr, event_tr, fit_events)
    n_tr = len(order_tr)

    def fit_seeds(o_t: torch.Tensor, m_t: torch.Tensor, off: int) -> np.ndarray:
        preds = np.zeros((n_seeds, n_tr), dtype=np.float32)
        for s_i in range(n_seeds):
            torch.manual_seed(seed_base + off + 31 * s_i)
            rng = np.random.default_rng(seed_base + off + 31 * s_i)
            net = GenreGatedMirrorScorer(o_t.shape[1], GENRE_CTX_IDX, n_genres=3).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.30)
            net.train()
            for _ in range(850):
                p_i, n_i = sampler.draw(rng, 256)
                idx_b = torch.as_tensor(np.concatenate([p_i, n_i]), device="cuda", dtype=torch.long)
                u_b = net(o_t[idx_b], m_t[idx_b])
                loss = F.softplus(-(u_b[: len(p_i)] - u_b[len(p_i) :])).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                preds[s_i] = net(o_t, m_t).cpu().numpy()
        return preds.mean(axis=0)

    main_pred = fit_seeds(zo_gpu, zm_gpu, 0)
    shuf_pred = None
    if with_shuffle and zs_f is not None:
        zs_raw = zs_f[order_tr]
        s_mu = zs_raw[fit_mask].mean(axis=0, keepdims=True)
        s_sd = np.maximum(zs_raw[fit_mask].std(axis=0, keepdims=True), 1e-5)
        zs_gpu = torch.from_numpy(((zs_raw - s_mu) / s_sd).clip(-8.0, 8.0).astype(np.float32)).cuda()
        shuf_pred = fit_seeds(zs_gpu, zs_gpu, 500)
    return main_pred, shuf_pred


def main() -> int:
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
        default=TRAIN_PIPELINE_ROOT / "iter4_decoupled_and_burst_20261126",
    )
    parser.add_argument("--db", type=Path, default=PHOTOS_DB)
    parser.add_argument("--dataset", type=Path, default=ANNOTATION_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    started = time.monotonic()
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
    assert np.all(split_all[train_global_idx] == "train")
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

    geom_att_found = np.load(args.foundation / "geom_attitude.f32.npy")
    shapes_found = np.load(args.foundation / "grid_shapes.i16.npy")
    offsets_found = np.load(args.foundation / "grid_offsets.i64.npy")
    patches_mm = np.load(args.foundation / "patches.f16.npy", mmap_mode="r")
    native_cls_tr = np.load(args.foundation / "native_cls.f32.npy")[order_tr]

    with np.load(args.packed_cv, allow_pickle=False) as arc:
        spatial_cv32_found = arc["spatial_planes"].astype(np.float32)
        rigid_found = arc["rigid_features"].astype(np.float32)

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

    it3_cache = np.load(args.iter3_branch_cache, allow_pickle=False)
    it4_cache = np.load(args.iter4_dir / "iter4_branch_cache.npz", allow_pickle=False)
    stance18 = np.load(args.iter4_dir / "stance_transient_train.npz", allow_pickle=False)["stance_features"]

    folds = [train_events[fold::3] for fold in range(3)]
    features_tr = {"joint": features["joint"][train_global_idx]}
    j_scaled = (features_tr["joint"] / math.sqrt(384.0)).astype(np.float32)

    methods = (
        "baseline_joint",
        "iter3_ea_clean_global",
        "iter3_ea_clean_prog10",
        "iter4_1_v2bal_global",
        "iter4_1_v2bal_prog10",
        "iter4_1_v2both_global",
        "iter4_1_v2both_prog10",
        "iter4_1_v2stance_global",
        "iter4_1_v2stance_prog10",
    )
    oof_probs = {m: np.zeros((n_tr, 4), dtype=np.float64) for m in methods}
    fold_full_scores = {m: {} for m in methods}
    oof_v2_bal = np.zeros(n_tr, dtype=np.float32)
    oof_v2_bal_shuf = np.zeros(n_tr, dtype=np.float32)
    v2bal_cache_out: dict[str, np.ndarray] = {}

    for fid, held_events in enumerate(folds):
        fit_events = [e for e in train_events if e not in held_events]
        fit_m = np.isin(event_tr, fit_events)
        held_m = np.isin(event_tr, held_events)
        all_m = np.ones(n_tr, dtype=bool)
        inner_halves = [fit_events[::2], fit_events[1::2]]

        base_all = fit_predict_joint_subset(features_tr, native_cls_tr, tiers_tr, event_tr, fit_events, all_m, use_native_cls=False)
        oof_probs["baseline_joint"][held_m] = base_all[held_m]

        in_v2bal = np.zeros(n_tr, dtype=np.float32)
        for hid, val_half in enumerate(inner_halves):
            sub_fit = [e for e in fit_events if e not in val_half]
            val_hm = np.isin(event_tr, val_half)
            pred_sub, _ = train_slot_v2_balanced_subset(
                patches_mm, shapes_found, offsets_found, spatial_cv32_found, global_phys_found,
                order_tr, sim_l, sim_r, strata["phys_equivalent"], win_l, win_r,
                tiers_tr, event_tr, sub_fit, seed_base=21000 + 100 * fid + 10 * hid, n_seeds=2, with_shuffle=False,
            )
            in_v2bal[val_hm] = pred_sub[val_hm]

        out_v2bal, out_v2bal_shuf = train_slot_v2_balanced_subset(
            patches_mm, shapes_found, offsets_found, spatial_cv32_found, global_phys_found,
            order_tr, sim_l, sim_r, strata["phys_equivalent"], win_l, win_r,
            tiers_tr, event_tr, fit_events, seed_base=22000 + 100 * fid, n_seeds=3, with_shuffle=True,
        )
        assert out_v2bal_shuf is not None
        oof_v2_bal[held_m] = out_v2bal[held_m]
        oof_v2_bal_shuf[held_m] = out_v2bal_shuf[held_m]
        v2bal_cache_out[f"f{fid}_in_v2bal"] = in_v2bal
        v2bal_cache_out[f"f{fid}_out_v2bal"] = out_v2bal

        def mix_z(in_v: np.ndarray, out_v: np.ndarray) -> np.ndarray:
            v = zscore_by_event(out_v, event_tr)
            v[fit_m] = zscore_by_event(in_v, event_tr)[fit_m]
            return v.astype(np.float32)

        b_lin = mix_z(it3_cache[f"f{fid}_inner_slot_lin"], it3_cache[f"f{fid}_full_sl_l"])
        b_ful_old = mix_z(it3_cache[f"f{fid}_inner_slot_full"], it3_cache[f"f{fid}_full_sl_f"])
        b_tnt = mix_z(it3_cache[f"f{fid}_inner_tech_nt"], it3_cache[f"f{fid}_full_t_nt"])
        b_v2bal = mix_z(in_v2bal, out_v2bal)
        b_sae = mix_z(it4_cache[f"f{fid}_in_sl_ae"], it4_cache[f"f{fid}_out_sl_ae"])

        s_norm = np.stack([scale_zero_preserving(stance18[:, k], fit_m) for k in range(18)], axis=1)
        st_phys = scale_zero_preserving(s_norm[:, [0, 1, 4, 5, 6, 7]].mean(axis=1), fit_m).astype(np.float32)
        st_tran = scale_zero_preserving((-s_norm[:, 9] - s_norm[:, 10] - s_norm[:, 11] + 0.5 * s_norm[:, 15]) / 3.5, fit_m).astype(np.float32)

        arm_specs = [
            ("iter3_ea_clean", [b_lin, b_ful_old, b_tnt]),
            ("iter4_1_v2bal", [b_lin, b_v2bal, b_tnt]),
            ("iter4_1_v2both", [b_lin, b_v2bal, b_sae, b_tnt]),
            ("iter4_1_v2stance", [b_lin, b_v2bal, b_sae, b_tnt, st_phys, st_tran]),
        ]
        exp_of = lambda p4: (p4 * np.arange(4)[None, :]).sum(axis=1)
        fold_full_scores["baseline_joint"][fid] = exp_of(base_all)

        for prefix, col_list in arm_specs:
            ext = (np.stack(col_list, axis=1) * 0.35).astype(np.float32)
            pg, pp = train_explain_away_head(
                np.concatenate([j_scaled, ext], axis=1), tiers_tr, event_tr, times_tr, fit_events, tourney_alpha=0.45
            )
            oof_probs[f"{prefix}_global"][held_m] = pg[held_m]
            oof_probs[f"{prefix}_prog10"][held_m] = pp[held_m]
            fold_full_scores[f"{prefix}_global"][fid] = exp_of(pg)
            fold_full_scores[f"{prefix}_prog10"][fid] = exp_of(pp)

        print(f"  finished fold {fid + 1}/3 in {time.monotonic() - started:.1f}s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "v2bal_branch_cache.npz", **v2bal_cache_out)
    np.savez(
        args.out / "oof_iter4_1_probs.npz",
        fingerprints=np.array(train_fps),
        oof_v2_bal=oof_v2_bal,
        oof_v2_bal_shuf=oof_v2_bal_shuf,
        **oof_probs,
    )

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
    shallow_aes_088 = aes_088 & (sharp_mean[w_088] < np.percentile(sharp_mean, 35)) & (bokeh_pop[w_088] > np.median(bokeh_pop))

    # 单分支 slot_v2_bal vs 旧 slot_full_190 与打乱对照
    it2b_old = np.load(TRAIN_PIPELINE_ROOT / "iter2b_soft_slot_comp_20261125/oof_soft_slot_scores.npz")["slot_full_mean"]
    branch_cmp = {}
    for bn, bsc in (("slot_full_190_iter2b", it2b_old), ("slot_v2_bal_198", oof_v2_bal), ("slot_v2_bal_shuffle", oof_v2_bal_shuf)):
        branch_cmp[bn] = {
            "sim088_all": macro_and_ci(score_margin_correct(bsc, w_088, l_088), ev_088),
            "sim088_aes_1to3": macro_and_ci(score_margin_correct(bsc, w_088[aes_088], l_088[aes_088]), ev_088[aes_088]),
            "shallow_aes_1to3": macro_and_ci(score_margin_correct(bsc, w_088[shallow_aes_088], l_088[shallow_aes_088]), ev_088[shallow_aes_088]),
            "golden_all": macro_and_ci(score_margin_correct(bsc, g_win, g_los), g_ev),
        }
    v2bal_spatial_diff = paired_event_diff(branch_cmp["slot_v2_bal_198"]["sim088_aes_1to3"], branch_cmp["slot_v2_bal_shuffle"]["sim088_aes_1to3"])

    abs_pairs_tr = load_train_abs_pairs(AUDIT_PIPELINE_ROOT / "abs_pairs_v2_sessions_20260924/pairs_train.csv", pos_of_fp)
    retouched_events = [ev for ev in train_events if np.any(retouched_tr[event_tr == ev] == 1)]

    results = {}
    for m_name in methods:
        p4 = oof_probs[m_name]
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
            rec4[ev] = float(np.mean([float((pc[t_ev == c] == c).mean()) for c in range(4) if np.any(t_ev == c)]))
        ret_ap_by_ev = {ev: binary_ranking(retouched_tr[event_tr == ev] == 1, p_ge3[event_tr == ev])["ap"] for ev in retouched_events}
        results[m_name] = {
            "ap_ge1": float(np.mean(list(ap[1].values()))),
            "ap_ge2": float(np.mean(list(ap[2].values()))),
            "ap_ge3": float(np.mean(list(ap[3].values()))),
            "ap3_gap_closure": float((np.mean(list(ap[3].values())) - np.mean(rand[3])) / (1.0 - np.mean(rand[3]))),
            "balanced_recall_4tier": float(np.mean(list(rec4.values()))),
            "between_segment_variance_share": between_segment_variance_share(p_ge3, event_tr, seg_tr, train_events),
            "sim088_all": macro_and_ci(score_margin_correct(exp_sc, w_088, l_088), ev_088),
            "sim088_aes_1to3": macro_and_ci(score_margin_correct(exp_sc, w_088[aes_088], l_088[aes_088]), ev_088[aes_088]),
            "shallow_aes_1to3": macro_and_ci(score_margin_correct(exp_sc, w_088[shallow_aes_088], l_088[shallow_aes_088]), ev_088[shallow_aes_088]),
            "golden_all": macro_and_ci(score_margin_correct(exp_sc, g_win, g_los), g_ev),
            "golden_gap1": macro_and_ci(score_margin_correct(exp_sc, g_win[g_gap == 1], g_los[g_gap == 1]), g_ev[g_gap == 1]),
            "golden_gap_ge3": macro_and_ci(score_margin_correct(exp_sc, g_win[g_gap >= 3], g_los[g_gap >= 3]), g_ev[g_gap >= 3]),
            "golden_p3_gap_ge3": macro_and_ci(score_margin_correct(p_ge3, g_win[g_gap >= 3], g_los[g_gap >= 3]), g_ev[g_gap >= 3]),
            "abs_heldout_dstar_ge2": eval_abs_heldout(fold_full_scores[m_name], folds, event_tr, abs_pairs_tr, min_dstar=2),
            "retouched_ap": float(np.mean(list(ret_ap_by_ev.values()))),
            "taohong_botanical_ap3": ap[3]["2026-3-29 桃红柳绿"],
            "by_event_ap3": ap[3],
        }

    paired_vs_base = {
        m: paired_event_diff({"by_event": results[m]["by_event_ap3"]}, {"by_event": results["baseline_joint"]["by_event_ap3"]})
        for m in methods[1:]
    }
    paired_vs_iter3 = {
        "v2bal_vs_iter3_global": paired_event_diff({"by_event": results["iter4_1_v2bal_global"]["by_event_ap3"]}, {"by_event": results["iter3_ea_clean_global"]["by_event_ap3"]}),
        "v2bal_vs_iter3_prog10": paired_event_diff({"by_event": results["iter4_1_v2bal_prog10"]["by_event_ap3"]}, {"by_event": results["iter3_ea_clean_prog10"]["by_event_ap3"]}),
        "v2both_vs_iter3_prog10": paired_event_diff({"by_event": results["iter4_1_v2both_prog10"]["by_event_ap3"]}, {"by_event": results["iter3_ea_clean_prog10"]["by_event_ap3"]}),
        "v2stance_vs_iter3_prog10": paired_event_diff({"by_event": results["iter4_1_v2stance_prog10"]["by_event_ap3"]}, {"by_event": results["iter3_ea_clean_prog10"]["by_event_ap3"]}),
    }

    write_json(
        args.out / "report.json",
        {
            "experiment": "iter4_1_bokeh_deconfound_20261126",
            "scope": "v2 train 14 events 3-fold OOF; val/test strictly untouched",
            "branch_comparison": branch_cmp,
            "v2bal_spatial_falsification_sim1to3": v2bal_spatial_diff,
            "methods": results,
            "paired_vs_baseline_ap3": paired_vs_base,
            "paired_vs_iter3_ap3": paired_vs_iter3,
            "provenance": {"script_sha256": digest(Path(__file__)), "elapsed_seconds": round(time.monotonic() - started, 2)},
        },
    )

    print("\n=== STANDALONE SLOT_V2_BAL (198-D BOKEH+SHARP-RIM) VS OLD SLOT_FULL (190-D) ===", flush=True)
    for bn, bd in branch_cmp.items():
        print(
            f"  {bn:24s} | SimAll={bd['sim088_all']['event_macro']:.4f} | Sim1-3={bd['sim088_aes_1to3']['event_macro']:.4f} "
            f"| Shallow1-3={bd['shallow_aes_1to3']['event_macro']:.4f} | Golden={bd['golden_all']['event_macro']:.4f}",
            flush=True,
        )
    print(f"  v2_bal - shuffle (Sim1-3): {v2bal_spatial_diff['mean']:+.4f} {v2bal_spatial_diff['event_bootstrap95']}", flush=True)

    print("\n=== ITERATION 4.1 SUMMARY (v2 train 14-event OOF) ===", flush=True)
    hdr = (
        f"{'Method':26s} | {'AP>=3':6s} | {'AP>=1':6s} | {'Rec4':6s} | {'SegVar':6s} "
        f"| {'Sim1-3':6s} | {'Shal13':6s} | {'Golden':6s} | {'P3_g3':6s} | {'TaoHong':7s} | {'AbsD2':6s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for m_name in methods:
        r = results[m_name]
        print(
            f"{m_name:26s} | {r['ap_ge3']:.4f} | {r['ap_ge1']:.4f} | {r['balanced_recall_4tier']:.4f} "
            f"| {r['between_segment_variance_share']:.4f} | {r['sim088_aes_1to3']['event_macro']:.4f} "
            f"| {r['shallow_aes_1to3']['event_macro']:.4f} | {r['golden_all']['event_macro']:.4f} "
            f"| {r['golden_p3_gap_ge3']['event_macro']:.4f} | {r['taohong_botanical_ap3']:.4f} | {r['abs_heldout_dstar_ge2']:.4f}",
            flush=True,
        )
    for k, dv in paired_vs_iter3.items():
        print(f"  {k:28s}: {dv['mean']:+.4f} {dv['event_bootstrap95']} ({dv['positive_events']}/14)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
