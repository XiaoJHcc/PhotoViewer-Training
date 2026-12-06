"""迭代 4.2：同段同网格真固定机位近重簇内的零跨团漂移物理/瞬态保簇重排（仅 v2 train 14 事件 OOF）。

预登记问题：仅在「同事件 + 同拍摄段 + 同原生网格 (Hp, Wp) + DINO cos >= tau_cos」的真固定机位近重连通簇
内部，用簇内局部计算的物理画质与 5x5 容差跨帧瞬态动体避让分数做保簇分布（零跨团漂移）的局部调整，能否
在不折损 iter4_1_v2bal 整场 Prog10 AP>=3 的前提下提升 golden 盲评与近重对准确率？

实现要点（严格无标签泄漏、绝不读取/触碰 val 与 test）：
1. 仅使用 v2 train 12894 张；外层 3 折按事件划分，内层在 fit_events 上再分两半事件做纯样本外头部预测；
2. 近重簇边不含任何 capture_time 先后顺序，只用同事件/同段/同网格/余弦阈值；
3. 物理单图底稿 raw_phys6 与瞬态 5x5 动体图的列标准差只在当前外折 fit_events 上统计；
4. 两种算子均只改簇内：burst_perm 精确置换四档概率向量（全事件多重集不变），burst_zeromean 在累计
   边界上加簇内零均值残差（簇内均值偏移严格为 0）；
5. 参数只在 fit_events 的内层样本外预测上网格搜索，锁定唯一一组后单次应用到本折 held_events；
6. 另出固定超参诊断表（tau_cos 阈值曲线、物理/动体单通道、软门控开/关）。

过闸判据（预登记口径）：
- 整场 Prog10 AP>=3 相对 iter4_1_v2bal_prog10 的配对事件差均值不低于 -0.002（0.2pt 非劣界）；
- golden_all 配对事件差均值 > 0；
- sim_cos >= 0.96 或 >= 0.97 跨档对准确率至少一项配对事件差均值 > 0。
三项同时满足才算过闸；报告同时给出 10000 次事件级 bootstrap 95% CI 供独立判读。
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
    between_segment_variance_share,
    build_clean_global_phys,
    eval_abs_heldout,
    load_train_abs_pairs,
)
from iter3_tournament_and_fusion import (
    apply_progressive_tournament_np,
    calibrate_survival_shifts,
    cum_logits_from_probs,
    probs_from_cum_logits,
    train_explain_away_head,
    zscore_by_event,
)
from scene_comparator import segments_of, similar_edges
from within_scene_audit import capture_seconds

TAUS = (0.96, 0.97, 0.98)
W_PS = (0.3, 0.5, 0.7)
LAMS = (0.15, 0.30, 0.50, 0.80)
BETAS = (0.08, 0.15, 0.25, 0.40)
TOURNEY_ALPHA = 0.45
FIXED_LAM = 0.35
FIXED_BETA = 0.20

# 与 iter1 audit_and_classify_pairs 的 phys_equivalent 判据完全同口径的微噪声带
PHYS_EQ_BANDS = (("sharp", 0.04), ("acuity", 0.035), ("shake", 0.15), ("tilt", 0.50))
AP3_NONINF_MARGIN = 0.002


def union_find_clusters(n: int, left: np.ndarray, right: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """由无向边求连通分量，仅返回 |C| >= 2 的簇并给出逐节点簇号（孤立点 -1）。"""
    parent = np.arange(n, dtype=np.int64)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    for a, b in zip(left.tolist(), right.tolist()):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra
    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    sizes = np.bincount(roots)
    clusters = [np.flatnonzero(roots == root) for root in np.flatnonzero(sizes >= 2)]
    cid = -np.ones(n, dtype=np.int32)
    for ci, members in enumerate(clusters):
        cid[members] = ci
    return clusters, cid


def cluster_gate(members: np.ndarray, sharp_p90: np.ndarray, acuity_p90: np.ndarray,
                 eff_shake: np.ndarray, tilt_abs: np.ndarray) -> float:
    """簇内非全等幅度软门控：逐对物理差除以 phys_equivalent 微噪声带后取最大值并截到 1。

    真像素几乎一致（所有对都落在微噪声带内）时 gate < 1，把局部重排强度按幅度等比压小；
    存在真实物理差异时为 1.0，不额外干预。只用无标签物理量，且与全等判据同一量纲。
    """
    idx = members
    d_sharp = np.abs(sharp_p90[idx][:, None] - sharp_p90[idx][None, :]) / PHYS_EQ_BANDS[0][1]
    d_acuity = np.abs(acuity_p90[idx][:, None] - acuity_p90[idx][None, :]) / PHYS_EQ_BANDS[1][1]
    d_shake = np.abs(eff_shake[idx][:, None] - eff_shake[idx][None, :]) / PHYS_EQ_BANDS[2][1]
    d_tilt = np.abs(tilt_abs[idx][:, None] - tilt_abs[idx][None, :]) / PHYS_EQ_BANDS[3][1]
    peak = max(float(d_sharp.max()), float(d_acuity.max()), float(d_shake.max()), float(d_tilt.max()))
    return min(1.0, peak)


def build_neighbor_lists(sim_l: np.ndarray, sim_r: np.ndarray, sim_cos: np.ndarray,
                         keep: np.ndarray, n: int, max_k: int = 6) -> list[list[tuple[int, float]]]:
    """按保留边构造每张照片最相似的最多 max_k 个同网格邻居（权重用 cos^4）。"""
    nb: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for a, b, c, ok in zip(sim_l.tolist(), sim_r.tolist(), sim_cos.tolist(), keep.tolist()):
        if ok:
            nb[int(a)].append((int(b), float(c)))
            nb[int(b)].append((int(a), float(c)))
    for i in range(n):
        if len(nb[i]) > max_k:
            nb[i] = sorted(nb[i], key=lambda item: -item[1])[:max_k]
    return nb


@torch.no_grad()
def compute_transient_features(
    nb: list[list[tuple[int, float]]],
    shapes_tr: np.ndarray,
    order_tr: np.ndarray,
    offsets_found: np.ndarray,
    patches_mm: np.ndarray,
    sp_cv_tr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """计算簇内邻居上的 5x5 位移容差跨帧瞬态动体图，提取 [t_p95, t_rim, t_out, t_sh_adv]。

    与 iter4_decoupled_and_burst.py 第 255-378 行的 5x5 最大余弦匹配完全同口径；只把邻居集合换成
    当前 tau_cos 的簇内邻居，且不读拍摄时间/星级。无邻居照片四列恒为精确 0.0。
    """
    n = len(shapes_tr)
    by_shape: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i in range(n):
        if nb[i]:
            by_shape[(int(shapes_tr[i, 0]), int(shapes_tr[i, 1]))].append(i)

    raw_tran = np.zeros((n, 4), dtype=np.float32)
    has_nb = np.zeros(n, dtype=bool)
    t0 = time.monotonic()
    for (hp, wp), rows in by_shape.items():
        involved = sorted(set(rows) | {j for i in rows for j, _ in nb[i]})
        loc_of = {idx: k for k, idx in enumerate(involved)}
        ntok = hp * wp
        tok_np = np.empty((len(involved), ntok, 384), dtype=np.float16)
        for k, idx in enumerate(involved):
            row_f = int(order_tr[idx])
            tok_np[k] = patches_mm[int(offsets_found[row_f]):int(offsets_found[row_f + 1])]
        u_all = F.normalize(torch.from_numpy(tok_np).cuda().float(), dim=-1).half().reshape(len(involved), hp, wp, 384)
        cv_all = F.interpolate(
            torch.from_numpy(sp_cv_tr[involved]).cuda(), size=(hp, wp), mode="bilinear", align_corners=False
        )

        ys = ((torch.arange(hp, device="cuda", dtype=torch.float32) + 0.5) / hp) - 0.5
        xs = ((torch.arange(wp, device="cuda", dtype=torch.float32) + 0.5) / wp) - 0.5
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        rim = torch.zeros((hp, wp), device="cuda")
        rim[0, :] = rim[-1, :] = rim[:, 0] = rim[:, -1] = 1.0
        outer2 = torch.zeros((hp, wp), device="cuda")
        outer2[:2, :] = outer2[-2:, :] = outer2[:, :2] = outer2[:, -2:] = 1.0

        max_k = 6
        for start in range(0, len(rows), 256):
            chunk = rows[start:start + 256]
            b = len(chunk)
            anch_k = torch.tensor([loc_of[i] for i in chunk], device="cuda", dtype=torch.long)
            nb_k = torch.zeros((b, max_k), device="cuda", dtype=torch.long)
            nb_w = torch.zeros((b, max_k), device="cuda", dtype=torch.float32)
            for bi, i in enumerate(chunk):
                for ni, (j, c) in enumerate(nb[i]):
                    nb_k[bi, ni] = loc_of[j]
                    nb_w[bi, ni] = c ** 4
            nb_wn = nb_w / nb_w.sum(dim=1, keepdim=True).clamp_min(1e-6)

            ua = u_all[anch_k].float()
            t_map = torch.zeros((b, hp, wp), device="cuda")
            for slot in range(max_k):
                active = nb_wn[:, slot] > 0
                if not torch.any(active):
                    continue
                unb_pad = F.pad(
                    u_all[nb_k[active, slot]].float().permute(0, 3, 1, 2), (2, 2, 2, 2), mode="replicate"
                ).permute(0, 2, 3, 1)
                ua_act = ua[active]
                best_sim = torch.full((int(active.sum()), hp, wp), -1.0, device="cuda")
                for dy in range(5):
                    for dx in range(5):
                        sim_cur = (ua_act * unb_pad[:, dy:dy + hp, dx:dx + wp, :]).sum(dim=-1)
                        best_sim = torch.maximum(best_sim, sim_cur)
                t_map[active] += nb_wn[active, slot][:, None, None] * (1.0 - best_sim).clamp_min(0.0)

            sharp = cv_all[anch_k, 0]
            t_p95 = torch.quantile(t_map.reshape(b, -1), 0.95, dim=1)
            t_rim = (t_map * rim[None]).sum(dim=(1, 2)) / rim.sum()
            t_out = (t_map * outer2[None]).sum(dim=(1, 2)) / outer2.sum()
            t_tot = t_map.sum(dim=(1, 2)) + 1e-3
            t_sh_adv = (t_map * (sharp - sharp.mean(dim=(1, 2), keepdim=True))).sum(dim=(1, 2)) / t_tot
            raw_tran[chunk] = torch.stack([t_p95, t_rim, t_out, t_sh_adv], dim=-1).cpu().numpy()
            has_nb[chunk] = True
        del u_all, cv_all
        torch.cuda.empty_cache()

    stats = {
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "photos_with_neighbor": int(has_nb.sum()),
        "neighbor_slots": int(sum(len(x) for x in nb)),
        "shape_groups": {f"{hp}x{wp}": int(len(rows)) for (hp, wp), rows in sorted(by_shape.items())},
    }
    return raw_tran, has_nb, stats


def center_by_clusters(values: np.ndarray, clusters: list[np.ndarray]) -> np.ndarray:
    """在每个 |C| >= 2 的簇内减去簇均值，簇内和恒等于 0（孤立点保持原值）。"""
    out = values.astype(np.float64).copy()
    for members in clusters:
        out[members] -= out[members].mean()
    return out


def residual_features(
    raw_phys6: np.ndarray,
    raw_tran4: np.ndarray,
    has_nb: np.ndarray,
    clusters: list[np.ndarray],
    fit_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """按当前外折 fit_events 标准化物理/瞬态列，再在簇内中心化，返回 r_phys 与 r_tran。"""
    mu_phys = raw_phys6[fit_mask].mean(axis=0)
    sd_phys = np.maximum(raw_phys6[fit_mask].std(axis=0), 1e-6)
    s_phys = ((raw_phys6 - mu_phys) / sd_phys).mean(axis=1)

    fit_nb = fit_mask & has_nb
    sd_tran = np.maximum(raw_tran4[fit_nb].std(axis=0), 1e-6)
    s_tran = np.zeros(len(raw_phys6), dtype=np.float64)
    idx = np.flatnonzero(has_nb)
    s_tran[idx] = (
        -raw_tran4[idx, 0] / sd_tran[0]
        - raw_tran4[idx, 1] / sd_tran[1]
        - 0.5 * raw_tran4[idx, 2] / sd_tran[2]
        + 0.5 * raw_tran4[idx, 3] / sd_tran[3]
    ) / 3.0

    r_phys = center_by_clusters(s_phys, clusters)
    r_tran = center_by_clusters(s_tran, clusters)
    stats = {
        "sd_phys": sd_phys.tolist(),
        "sd_tran": sd_tran.tolist(),
        "phys_mean": float(s_phys[fit_mask].mean()),
        "tran_mean_with_neighbor": float(s_tran[fit_nb].mean()),
        "fit_photos_with_neighbor": int(fit_nb.sum()),
    }
    return r_phys, r_tran, stats


def burst_perm(
    probs4: np.ndarray,
    mask: np.ndarray,
    clusters: list[np.ndarray],
    gate: np.ndarray,
    r_loc: np.ndarray,
    lam: float,
    use_gate: bool,
) -> tuple[np.ndarray, int]:
    """保簇分数多重集精确置换：簇内按 E_base 升序排列四档向量，再按 u_loc 升序一一放回。

    u_loc = z_C(E_base) + gate * lam * z_C(r_loc)。gate 只压缩扰动项，因此 gate=0 时严格退回恒等。
    只处理完全落在 mask 内的簇（事件整折划分保证簇不会跨折），孤立点与 mask 外行逐位不变。
    """
    out = probs4.copy()
    expectation = probs4 @ np.arange(4, dtype=np.float64)
    changed = 0
    for ci, members in enumerate(clusters):
        if not np.all(mask[members]):
            if np.any(mask[members]):
                raise AssertionError("簇跨越评估掩码，违反事件整折划分假设")
            continue
        e = expectation[members]
        r = r_loc[members]
        if np.all(e == e[0]) or np.all(r == 0.0):
            continue
        z_e = (e - e.mean()) / max(float(e.std()), 1e-6)
        z_r = (r - r.mean()) / max(float(r.std()), 1e-6)
        strength = lam * (float(gate[ci]) if use_gate else 1.0)
        u = z_e + strength * z_r
        rows = probs4[members][np.argsort(e, kind="stable")]
        dest = members[np.argsort(u, kind="stable")]
        out[dest] = rows
        changed += int(len(members))
    return out, changed


def burst_zeromean(
    probs4: np.ndarray,
    mask: np.ndarray,
    clusters: list[np.ndarray],
    r_loc: np.ndarray,
    beta: float,
) -> tuple[np.ndarray, float]:
    """簇内零均值累计 logit 残差：在 s1/s2/s3 上加 beta * (r_loc - mean_C)，簇内均值偏移严格为 0。"""
    s1, s2, s3 = cum_logits_from_probs(probs4)
    out = probs4.copy()
    selected = np.zeros(len(probs4), dtype=bool)
    max_shift_sum = 0.0
    for members in clusters:
        if not np.all(mask[members]):
            if np.any(mask[members]):
                raise AssertionError("簇跨越评估掩码，违反事件整折划分假设")
            continue
        delta = beta * (r_loc[members] - r_loc[members].mean())
        s1[members] += delta
        s2[members] += delta
        s3[members] += delta
        selected[members] = True
        max_shift_sum = max(max_shift_sum, abs(float(delta.sum())))
    out[selected] = probs_from_cum_logits(s1[selected], s2[selected], s3[selected])
    return out, max_shift_sum


def sorted_prob_rows(probs4: np.ndarray) -> np.ndarray:
    """按四列字典序排列行，用于验证四档概率向量多重集是否逐位一致。"""
    return probs4[np.lexsort(probs4.T[::-1])]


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
        "--iter4-dir", type=Path, default=TRAIN_PIPELINE_ROOT / "iter4_1_bokeh_deconfound_20261126"
    )
    parser.add_argument("--db", type=Path, default=PHOTOS_DB)
    parser.add_argument("--dataset", type=Path, default=ANNOTATION_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    started = time.monotonic()
    inputs = type("Inputs", (), {})()
    inputs.photos = AUDIT_PIPELINE_ROOT / "m3_pairs_v2_20260924b/photos.csv"
    inputs.split_json = ROOT / "data/split-v2-20260924.json"
    inputs.features = TRAIN_PIPELINE_ROOT / "recovery_work/corrected_features.npz"
    inputs.local = TRAIN_PIPELINE_ROOT / "recovery_work/rescored_lora_v2/scores.csv"
    inputs.global_scores = TRAIN_PIPELINE_ROOT / "recovery_work/corrected_rank/clip_scores.csv"
    metadata, fps_all, features, _ = rb.load_inputs(inputs)
    tiers_all = np.array([min(int(metadata[fp]["rating_raw"]), 3) for fp in fps_all])
    event_all = np.array([metadata[fp]["event"] for fp in fps_all])
    split_all = np.array([metadata[fp]["split"] for fp in fps_all])
    seg_all = np.array([metadata[fp]["event"] + "|" + metadata[fp]["seg_id"] for fp in fps_all])

    train_global_idx = np.flatnonzero(split_all == "train")
    assert len(train_global_idx) == 12894, f"expected 12894 train photos, got {len(train_global_idx)}"
    assert np.unique(split_all[train_global_idx]).tolist() == ["train"]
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

    with np.load(args.packed_cv, allow_pickle=False) as arc:
        spatial_cv32_found = arc["spatial_planes"].astype(np.float32)
        rigid_found = arc["rigid_features"].astype(np.float32)

    global_phys_found = build_clean_global_phys(rigid_found, geom_att_found)
    rigid_tr = rigid_found[order_tr]
    gphys_tr = global_phys_found[order_tr]
    geom_att_tr = geom_att_found[order_tr]
    shapes_tr = shapes_found[order_tr]
    sp_cv_tr = spatial_cv32_found[order_tr]
    del spatial_cv32_found, geom_att_found

    times_map = capture_seconds(args.db)
    times_tr = np.array([times_map[fp] for fp in train_fps], dtype=np.float64)

    conn = sqlite3.connect(f"file:{Path(args.db).as_posix()}?mode=ro", uri=True)
    ret_map = dict(conn.execute("SELECT fingerprint, COALESCE(is_retouched, 0) FROM photos").fetchall())
    conn.close()
    retouched_tr = np.array([int(ret_map.get(fp, 0)) for fp in train_fps], dtype=np.int32)

    # 8.5 万条同段相似边（cos >= 0.88）；簇边再叠加 tau_cos 与同原生网格约束
    sim_l, sim_r, sim_cos = similar_edges(segments_of(np.arange(n_tr), seg_tr), dino_tr)
    strata = audit_and_classify_pairs(sim_l, sim_r, sim_cos, tiers_tr, rigid_tr, geom_att_tr)
    assert np.all(event_tr[sim_l] == event_tr[sim_r])
    shape_key = shapes_tr[:, 0].astype(np.int64) * 100000 + shapes_tr[:, 1].astype(np.int64)
    same_shape_edge = shape_key[sim_l] == shape_key[sim_r]

    outer2_32 = np.zeros((32, 32), dtype=bool)
    outer2_32[:2, :] = outer2_32[-2:, :] = outer2_32[:, :2] = outer2_32[:, -2:] = True
    inner_32 = ~outer2_32
    sharp32 = sp_cv_tr[:, 0]
    drag32 = sp_cv_tr[:, 3]
    center_pop = sharp32[:, inner_32].mean(axis=1) - sharp32[:, outer2_32].mean(axis=1)
    drag_p90 = np.percentile(drag32.reshape(n_tr, -1), 90, axis=1).astype(np.float32)
    eff_shake = rigid_tr[:, 9] * np.hypot(rigid_tr[:, 7], rigid_tr[:, 8])
    tilt_abs = np.where(gphys_tr[:, 1] > 0.5, gphys_tr[:, 2], gphys_tr[:, 6])
    raw_phys6 = np.stack(
        [
            rigid_tr[:, 2],          # sharp_p90 (+)
            rigid_tr[:, 3],          # acuity_p90 (+)
            center_pop,              # center_sharp_pop (+)
            -eff_shake,              # -eff_shake (+)
            -drag_p90,               # -drag_p90 (+)
            -tilt_abs,               # -tilt (+)
        ],
        axis=1,
    ).astype(np.float32)
    assert np.isfinite(raw_phys6).all()

    # 每个 tau 的近重簇图、软门控、全等连拍噪声簇掩码，以及簇内瞬态动体图
    graphs: dict[float, dict] = {}
    for tau in TAUS:
        keep = (sim_cos >= tau) & same_shape_edge
        if tau < 0.98:
            assert not np.any(keep & (sim_cos < tau))
        clusters, cid = union_find_clusters(n_tr, sim_l[keep], sim_r[keep])
        gate = np.array(
            [cluster_gate(m, rigid_tr[:, 2], rigid_tr[:, 3], eff_shake, tilt_abs) for m in clusters],
            dtype=np.float64,
        )
        all_eq = np.ones(len(clusters), dtype=bool)
        for a, b, pe in zip(sim_l[keep].tolist(), sim_r[keep].tolist(), strata["phys_equivalent"][keep].tolist()):
            ci = int(cid[a])
            assert ci == int(cid[b]) and ci >= 0
            if not pe:
                all_eq[ci] = False
        all_eq_photo = np.zeros(n_tr, dtype=bool)
        for ci in np.flatnonzero(all_eq):
            all_eq_photo[clusters[ci]] = True
        nb = build_neighbor_lists(sim_l, sim_r, sim_cos, keep, n_tr)
        raw_tran4, has_nb, tran_stats = compute_transient_features(
            nb, shapes_tr, order_tr, offsets_found, patches_mm, sp_cv_tr
        )
        assert np.isfinite(raw_tran4).all()
        assert np.array_equal(has_nb, np.array([len(x) > 0 for x in nb]))
        graphs[tau] = {
            "clusters": clusters,
            "cid": cid,
            "gate": gate,
            "all_eq": all_eq,
            "all_eq_photo": all_eq_photo,
            "raw_tran4": raw_tran4,
            "has_nb": has_nb,
            "stats": {
                "edges": int(keep.sum()),
                "clusters": int(len(clusters)),
                "photos_in_clusters": int((cid >= 0).sum()),
                "cluster_size_max": int(max((len(c) for c in clusters), default=0)),
                "cluster_size_mean": float(np.mean([len(c) for c in clusters])) if clusters else 0.0,
                "all_equivalent_clusters": int(all_eq.sum()),
                "all_equivalent_photos": int(all_eq_photo.sum()),
                "gate_lt_one_clusters": int((gate < 1.0).sum()),
                "gate_min": float(gate.min()) if len(gate) else 1.0,
                **tran_stats,
            },
        }
        print(
            f"  tau={tau:.2f}: edges={keep.sum()} clusters={len(clusters)} photos={(cid >= 0).sum()} "
            f"all_eq_clusters={int(all_eq.sum())} transient={tran_stats['elapsed_seconds']}s",
            flush=True,
        )

    # 冻结的迭代 4.1 基准
    with np.load(args.iter4_dir / "oof_iter4_1_probs.npz", allow_pickle=False) as arc:
        frozen = {name: arc[name].astype(np.float64) for name in arc.files if name != "fingerprints"}
        frozen_fps = [str(x) for x in arc["fingerprints"].tolist()]
    assert frozen_fps == train_fps, "iter4.1 OOF fingerprint order mismatch"
    it3_cache = np.load(args.iter3_branch_cache, allow_pickle=False)
    it4_cache = np.load(args.iter4_dir / "v2bal_branch_cache.npz", allow_pickle=False)

    folds = [train_events[fold::3] for fold in range(3)]
    event_index = {ev: i for i, ev in enumerate(train_events)}
    event_fold = np.full(len(train_events), -1, dtype=np.int64)
    for fid, held_events in enumerate(folds):
        for ev in held_events:
            event_fold[event_index[ev]] = fid
    for tau, graph in graphs.items():
        for members in graph["clusters"]:
            assert len(np.unique(event_tr[members])) == 1, f"tau={tau} cluster straddles events"
            fold_ids = np.unique(event_fold[[event_index[ev] for ev in event_tr[members].tolist()]])
            assert len(fold_ids) == 1 and int(fold_ids[0]) >= 0, f"tau={tau} cluster straddles folds"

    features_tr_joint = features["joint"][train_global_idx]
    j_scaled = (features_tr_joint / math.sqrt(384.0)).astype(np.float32)

    # 评估所需的配对与盲评行（全部只来自 train 事件）
    pos_of_fp = {fp: idx for idx, fp in enumerate(train_fps)}
    golden_rows = pair_rows(read_groups(args.dataset), pos_of_fp, event_tr, set(train_events))
    g_win = np.array([row["winner"] for row in golden_rows], dtype=np.int64)
    g_los = np.array([row["loser"] for row in golden_rows], dtype=np.int64)
    g_gap = np.array([row["gap"] for row in golden_rows], dtype=np.int64)
    g_ev = np.array([row["event"] for row in golden_rows])

    cross = tiers_tr[sim_l] != tiers_tr[sim_r]
    sl_c, sr_c, cos_c = sim_l[cross], sim_r[cross], sim_cos[cross]
    w_pair = np.where(tiers_tr[sl_c] > tiers_tr[sr_c], sl_c, sr_c)
    l_pair = np.where(tiers_tr[sl_c] > tiers_tr[sr_c], sr_c, sl_c)
    ev_pair = event_tr[w_pair]
    aes_pair = tiers_tr[l_pair] >= 1
    sharp_mean_all = rigid_tr[:, 1]
    bokeh_pop_all = rigid_tr[:, 2] - rigid_tr[:, 1]
    shallow_pair = (
        aes_pair
        & (sharp_mean_all[w_pair] < np.percentile(sharp_mean_all, 35))
        & (bokeh_pop_all[w_pair] > np.median(bokeh_pop_all))
    )
    pair_sets = {
        "sim088_all": np.ones(len(cos_c), dtype=bool),
        "sim088_aes_1to3": aes_pair,
        "sim096_all": cos_c >= 0.96,
        "sim096_aes_1to3": (cos_c >= 0.96) & aes_pair,
        "sim097_all": cos_c >= 0.97,
        "sim097_aes_1to3": (cos_c >= 0.97) & aes_pair,
        "shallow_aes_1to3": shallow_pair,
    }
    abs_pairs_tr = load_train_abs_pairs(AUDIT_PIPELINE_ROOT / "abs_pairs_v2_sessions_20260924/pairs_train.csv", pos_of_fp)
    retouched_events = [ev for ev in train_events if np.any(retouched_tr[event_tr == ev] == 1)]

    eval_ctx = {
        "tiers_tr": tiers_tr,
        "event_tr": event_tr,
        "seg_tr": seg_tr,
        "train_events": train_events,
        "fold_scores": None,
        "pair_sets": pair_sets,
        "w_pair": w_pair,
        "l_pair": l_pair,
        "ev_pair": ev_pair,
        "g_win": g_win,
        "g_los": g_los,
        "g_gap": g_gap,
        "g_ev": g_ev,
        "abs_pairs_tr": abs_pairs_tr,
        "folds": folds,
        "retouched_tr": retouched_tr,
        "retouched_events": retouched_events,
    }

    def evaluate(probs4: np.ndarray, fold_scores: dict[int, np.ndarray]) -> dict:
        """按迭代 4.1 的完全相同口径计算整场/分段/近重/盲评/横评全部指标。"""
        expectation = (probs4 * np.arange(4, dtype=np.float64)[None, :]).sum(axis=1)
        p_ge3 = probs4[:, 3]
        ap = {1: {}, 2: {}, 3: {}}
        rand = {1: [], 3: []}
        rec4 = {}
        for ev in train_events:
            em = event_tr == ev
            t_ev, pv = tiers_tr[em], probs4[em]
            for thr in (1, 2, 3):
                rk = binary_ranking(t_ev >= thr, pv[:, thr:].sum(axis=1))
                if rk["ap"] is None:
                    raise AssertionError(f"event {ev} has no positives at >= {thr}")
                ap[thr][ev] = rk["ap"]
                if thr in rand:
                    rand[thr].append(rk["random_ap"])
            pc = np.argmax(pv, axis=1)
            rec4[ev] = float(np.mean([float((pc[t_ev == c] == c).mean()) for c in range(4) if np.any(t_ev == c)]))
        ret_ap_by_ev = {
            ev: binary_ranking(retouched_tr[event_tr == ev] == 1, p_ge3[event_tr == ev])["ap"]
            for ev in retouched_events
        }
        pair_metrics = {}
        for name, sel in pair_sets.items():
            pair_metrics[name] = macro_and_ci(
                score_margin_correct(expectation, w_pair[sel], l_pair[sel]), ev_pair[sel]
            )
        golden_all = macro_and_ci(score_margin_correct(expectation, g_win, g_los), g_ev)
        golden_gap1 = macro_and_ci(
            score_margin_correct(expectation, g_win[g_gap == 1], g_los[g_gap == 1]), g_ev[g_gap == 1]
        )
        golden_gap_ge3 = macro_and_ci(
            score_margin_correct(expectation, g_win[g_gap >= 3], g_los[g_gap >= 3]), g_ev[g_gap >= 3]
        )
        golden_p3_gap_ge3 = macro_and_ci(
            score_margin_correct(p_ge3, g_win[g_gap >= 3], g_los[g_gap >= 3]), g_ev[g_gap >= 3]
        )
        result = {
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
            "golden_all": golden_all,
            "golden_gap1": golden_gap1,
            "golden_gap_ge3": golden_gap_ge3,
            "golden_p3_gap_ge3": golden_p3_gap_ge3,
            "abs_heldout_dstar_ge2": eval_abs_heldout(
                fold_scores, folds, event_tr, abs_pairs_tr, min_dstar=2
            ),
            "retouched_ap": float(np.mean(list(ret_ap_by_ev.values()))),
            "by_event_ap3": ap[3],
        }
        result.update(pair_metrics)
        return result

    methods = (
        "baseline_joint",
        "iter3_ea_clean_global",
        "iter3_ea_clean_prog10",
        "iter4_1_v2bal_global",
        "iter4_1_v2bal_prog10",
        "iter4_2_burst_perm_global",
        "iter4_2_burst_perm_prog10",
        "iter4_2_burst_zeromean_global",
        "iter4_2_burst_zeromean_prog10",
    )
    oof = {name: frozen[name].copy() for name in (
        "baseline_joint",
        "iter3_ea_clean_global",
        "iter3_ea_clean_prog10",
        "iter4_1_v2bal_global",
        "iter4_1_v2bal_prog10",
    )}
    for name in methods:
        oof.setdefault(name, np.zeros((n_tr, 4), dtype=np.float64))

    # 固定超参诊断方案（tau 阈值曲线 + 物理/动体单通道 + 软门控开关）
    fixed_specs = []
    for tau in TAUS:
        tag = f"t{int(round(tau * 100)):03d}"
        fixed_specs.extend(
            [
                (f"{tag}_perm_gated", "perm", tau, {"w_p": 0.5, "lam": FIXED_LAM, "use_gate": True}),
                (f"{tag}_perm_ungated", "perm", tau, {"w_p": 0.5, "lam": FIXED_LAM, "use_gate": False}),
                (f"{tag}_perm_physonly", "perm", tau, {"w_p": 1.0, "lam": FIXED_LAM, "use_gate": True}),
                (f"{tag}_perm_tranonly", "perm", tau, {"w_p": 0.0, "lam": FIXED_LAM, "use_gate": True}),
                (f"{tag}_zeromean", "zeromean", tau, {"w_p": 0.5, "beta": FIXED_BETA}),
                (f"{tag}_zeromean_physonly", "zeromean", tau, {"w_p": 1.0, "beta": FIXED_BETA}),
                (f"{tag}_zeromean_tranonly", "zeromean", tau, {"w_p": 0.0, "beta": FIXED_BETA}),
            ]
        )
    fixed_oof = {}
    for name, op_name, tau, spec in fixed_specs:
        fixed_oof[name] = {
            "global": np.zeros((n_tr, 4)),
            "prog10": np.zeros((n_tr, 4)),
        }
        if op_name == "perm":
            fixed_oof[name]["prog10_direct"] = np.zeros((n_tr, 4))

    selection: list[dict] = []
    fit_diag: list[dict] = []
    fit_oof_global: dict[int, np.ndarray] = {}
    fit_oof_prog10: dict[int, np.ndarray] = {}
    reproduction_gate: list[dict] = []
    invariant = {
        "perm_multiset_preserved": True,
        "perm_isolated_rows_unchanged": True,
        "zeromean_max_abs_cluster_shift_sum": 0.0,
        "cluster_event_contained": True,
        "cluster_single_fold": True,
    }

    for fid, held_events in enumerate(folds):
        fit_events = [ev for ev in train_events if ev not in held_events]
        fit_m = np.isin(event_tr, fit_events)
        held_m = np.isin(event_tr, held_events)
        inner_halves = [fit_events[::2], fit_events[1::2]]

        def mix_z(inner_values: np.ndarray, outer_values: np.ndarray) -> np.ndarray:
            values = zscore_by_event(outer_values, event_tr)
            values[fit_m] = zscore_by_event(inner_values, event_tr)[fit_m]
            return values.astype(np.float32)

        b_lin = mix_z(it3_cache[f"f{fid}_inner_slot_lin"], it3_cache[f"f{fid}_full_sl_l"])
        b_v2bal = mix_z(it4_cache[f"f{fid}_in_v2bal"], it4_cache[f"f{fid}_out_v2bal"])
        b_tnt = mix_z(it3_cache[f"f{fid}_inner_tech_nt"], it3_cache[f"f{fid}_full_t_nt"])
        ext = (np.stack([b_lin, b_v2bal, b_tnt], axis=1) * 0.35).astype(np.float32)
        x_all = np.concatenate([j_scaled, ext], axis=1).astype(np.float32)

        pg, pp = train_explain_away_head(
            x_all, tiers_tr, event_tr, times_tr, fit_events, tourney_alpha=TOURNEY_ALPHA
        )
        diff_g = float(np.abs(pg[held_m] - frozen["iter4_1_v2bal_global"][held_m]).max())
        diff_p = float(np.abs(pp[held_m] - frozen["iter4_1_v2bal_prog10"][held_m]).max())
        reproduction_gate.append({"fold": fid, "max_abs_global": diff_g, "max_abs_prog10": diff_p})
        assert diff_g < 1e-9 and diff_p < 1e-9, "iter4.1 v2bal reproduction gate failed"

        # 本折内层样本外头部预测：两半事件互为训练/留出
        inner_heads = []
        fit_base_global = np.zeros((n_tr, 4), dtype=np.float64)
        fit_base_prog10 = np.zeros((n_tr, 4), dtype=np.float64)
        for val_half in inner_halves:
            sub_fit = [ev for ev in fit_events if ev not in val_half]
            sub_m = np.isin(event_tr, sub_fit)
            val_m = np.isin(event_tr, val_half)
            pg_sub, pp_sub = train_explain_away_head(
                x_all, tiers_tr, event_tr, times_tr, sub_fit, tourney_alpha=TOURNEY_ALPHA
            )
            shifts = calibrate_survival_shifts(pg_sub, tiers_tr, sub_m)
            inner_heads.append((pg_sub, pp_sub, val_m, shifts))
            fit_base_global[val_m] = pg_sub[val_m]
            fit_base_prog10[val_m] = pp_sub[val_m]
        fit_oof_global[fid] = fit_base_global
        fit_oof_prog10[fid] = fit_base_prog10

        # 本折两半 OOS 残差（标准化只用本外折 fit_events，标签不参与）
        residuals = {}
        for tau in TAUS:
            r_phys, r_tran, rstats = residual_features(
                raw_phys6, graphs[tau]["raw_tran4"], graphs[tau]["has_nb"], graphs[tau]["clusters"], fit_m
            )
            residuals[tau] = (r_phys, r_tran, rstats)

        rloc_cache = {
            (tau, w_p): w_p * residuals[tau][0] + (1.0 - w_p) * residuals[tau][1]
            for tau in TAUS
            for w_p in W_PS
        }

        # 网格只在 fit_events 的内层样本外头部预测上评估
        grid_keys = []
        grid_prog = {}
        for tau in TAUS:
            for w_p in W_PS:
                for lam in LAMS:
                    for use_gate in (True, False):
                        key = ("perm", tau, w_p, lam, use_gate)
                        grid_keys.append(key)
                        grid_prog[key] = np.zeros((n_tr, 4), dtype=np.float64)
                for beta in BETAS:
                    key = ("zeromean", tau, w_p, beta)
                    grid_keys.append(key)
                    grid_prog[key] = np.zeros((n_tr, 4), dtype=np.float64)

        for pg_sub, _pp_sub, val_m, shifts in inner_heads:
            for tau in TAUS:
                graph = graphs[tau]
                for w_p in W_PS:
                    r_loc = rloc_cache[(tau, w_p)]
                    for lam in LAMS:
                        for use_gate in (True, False):
                            key = ("perm", tau, w_p, lam, use_gate)
                            modified, _ = burst_perm(pg_sub, val_m, graph["clusters"], graph["gate"], r_loc, lam, use_gate)
                            tour = apply_progressive_tournament_np(
                                modified[val_m], event_tr[val_m], times_tr[val_m],
                                (TOURNEY_ALPHA, TOURNEY_ALPHA, TOURNEY_ALPHA), shifts, progressive=True,
                            )
                            grid_prog[key][val_m] = tour
                    for beta in BETAS:
                        key = ("zeromean", tau, w_p, beta)
                        modified, shift_sum = burst_zeromean(pg_sub, val_m, graph["clusters"], r_loc, beta)
                        invariant["zeromean_max_abs_cluster_shift_sum"] = max(
                            invariant["zeromean_max_abs_cluster_shift_sum"], shift_sum
                        )
                        tour = apply_progressive_tournament_np(
                            modified[val_m], event_tr[val_m], times_tr[val_m],
                            (TOURNEY_ALPHA, TOURNEY_ALPHA, TOURNEY_ALPHA), shifts, progressive=True,
                        )
                        grid_prog[key][val_m] = tour

        def objective(probs4: np.ndarray) -> dict:
            expectation = (probs4 * np.arange(4, dtype=np.float64)[None, :]).sum(axis=1)
            ap_vals = []
            for ev in fit_events:
                em = event_tr == ev
                ap_vals.append(binary_ranking(tiers_tr[em] >= 3, probs4[em, 3])["ap"])
            sel = pair_sets["sim096_all"]
            sim = macro_and_ci(
                score_margin_correct(expectation, w_pair[sel], l_pair[sel]), ev_pair[sel]
            )["event_macro"]
            ap3 = float(np.mean(ap_vals))
            return {"fit_ap_ge3": ap3, "fit_sim096_all": float(sim),
                    "objective": float(ap3 + 0.15 * sim)}

        best = {}
        for op_name in ("perm", "zeromean"):
            best_obj = -np.inf
            best_key = None
            best_parts = None
            for key in grid_keys:
                if key[0] != op_name:
                    continue
                parts = objective(grid_prog[key])
                if parts["objective"] > best_obj:
                    best_obj = parts["objective"]
                    best_key = key
                    best_parts = parts
            assert best_key is not None
            best[op_name] = (best_key, best_parts)

        # 用锁定参数在 fit_events 上重跑一次，留下所选方案的样本外 global/prog 读数
        fit_sel = {}
        for op_name, (key, parts) in best.items():
            sel_global = np.zeros((n_tr, 4), dtype=np.float64)
            if op_name == "perm":
                _, tau, w_p, lam, use_gate = key
                graph = graphs[tau]
                r_loc = rloc_cache[(tau, w_p)]
                for pg_sub, _pp_sub, val_m, _shifts in inner_heads:
                    modified, _ = burst_perm(pg_sub, val_m, graph["clusters"], graph["gate"], r_loc, lam, use_gate)
                    sel_global[val_m] = modified[val_m]
            else:
                _, tau, w_p, beta = key
                graph = graphs[tau]
                r_loc = rloc_cache[(tau, w_p)]
                for pg_sub, _pp_sub, val_m, _shifts in inner_heads:
                    modified, _ = burst_zeromean(pg_sub, val_m, graph["clusters"], r_loc, beta)
                    sel_global[val_m] = modified[val_m]
            fit_sel[op_name] = (key, parts, sel_global, grid_prog[key])

        # 单次应用到本折 held_events
        outer_shifts = calibrate_survival_shifts(pg, tiers_tr, fit_m)
        for op_name, (key, _parts, _sel_global, _sel_prog) in fit_sel.items():
            if op_name == "perm":
                _, tau, w_p, lam, use_gate = key
                graph = graphs[tau]
                r_loc = rloc_cache[(tau, w_p)]
                modified, changed = burst_perm(pg, held_m, graph["clusters"], graph["gate"], r_loc, lam, use_gate)
                # 保簇多重集不变 + 孤立点不变（在整张外折矩阵上核验）
                assert np.array_equal(sorted_prob_rows(modified), sorted_prob_rows(pg))
                assert np.array_equal(modified[graph["cid"] < 0], pg[graph["cid"] < 0])
                for members in graph["clusters"]:
                    assert np.array_equal(
                        sorted_prob_rows(modified[members]), sorted_prob_rows(pg[members])
                    )
                invariant["perm_multiset_preserved"] &= True
                invariant["perm_isolated_rows_unchanged"] &= True
            else:
                _, tau, w_p, beta = key
                graph = graphs[tau]
                r_loc = rloc_cache[(tau, w_p)]
                modified, shift_sum = burst_zeromean(pg, held_m, graph["clusters"], r_loc, beta)
                invariant["zeromean_max_abs_cluster_shift_sum"] = max(
                    invariant["zeromean_max_abs_cluster_shift_sum"], shift_sum
                )
                changed = int(held_m.sum())
            tour = apply_progressive_tournament_np(
                modified[held_m], event_tr[held_m], times_tr[held_m],
                (TOURNEY_ALPHA, TOURNEY_ALPHA, TOURNEY_ALPHA), outer_shifts, progressive=True,
            )
            oof[f"iter4_2_burst_{op_name}_global"][held_m] = modified[held_m]
            oof[f"iter4_2_burst_{op_name}_prog10"][held_m] = tour

        # 固定超参诊断：每折只在其 held_events 上应用一次
        for name, op_name, tau, spec in fixed_specs:
            graph = graphs[tau]
            r_loc = spec["w_p"] * residuals[tau][0] + (1.0 - spec["w_p"]) * residuals[tau][1]
            if op_name == "perm":
                modified, _ = burst_perm(
                    pg, held_m, graph["clusters"], graph["gate"], r_loc, spec["lam"], spec["use_gate"]
                )
            else:
                modified, _ = burst_zeromean(pg, held_m, graph["clusters"], r_loc, spec["beta"])
            tour = apply_progressive_tournament_np(
                modified[held_m], event_tr[held_m], times_tr[held_m],
                (TOURNEY_ALPHA, TOURNEY_ALPHA, TOURNEY_ALPHA), outer_shifts, progressive=True,
            )
            fixed_oof[name]["global"][held_m] = modified[held_m]
            fixed_oof[name]["prog10"][held_m] = tour
            if op_name == "perm":
                direct, _ = burst_perm(
                    pp, held_m, graph["clusters"], graph["gate"], r_loc, spec["lam"], spec["use_gate"]
                )
                fixed_oof[name]["prog10_direct"][held_m] = direct[held_m]

        selection.append(
            {
                "fold": fid,
                "held_events": held_events,
                "fit_events": fit_events,
                "fit_photos": int(fit_m.sum()),
                "held_photos": int(held_m.sum()),
                "residual_stats": {f"{tau:.2f}": residuals[tau][2] for tau in TAUS},
                "burst_perm": {
                    "tau_cos": best["perm"][0][1],
                    "w_p": best["perm"][0][2],
                    "lam": best["perm"][0][3],
                    "soft_gate": bool(best["perm"][0][4]),
                    **best["perm"][1],
                },
                "burst_zeromean": {
                    "tau_cos": best["zeromean"][0][1],
                    "w_p": best["zeromean"][0][2],
                    "beta": best["zeromean"][0][3],
                    **best["zeromean"][1],
                },
            }
        )
        fit_diag.append(
            {
                "fold": fid,
                "fit_base": objective(fit_base_prog10),
                "selected": {
                    op_name: {
                        "params": list(key[1:]),
                        **parts,
                    }
                    for op_name, (key, parts, _g, _p) in fit_sel.items()
                },
            }
        )
        print(
            f"  fold {fid + 1}/3: perm={best['perm'][0][1:]}, zeromean={best['zeromean'][0][1:]} in "
            f"{time.monotonic() - started:.1f}s",
            flush=True,
        )

    # 全量 OOF 指标
    for name in methods:
        if name.startswith("iter4_2_"):
            assert np.all(oof[name].sum(axis=1) > 0.0), f"unfilled OOF rows in {name}"
    for name, modes in fixed_oof.items():
        for mode, p4 in modes.items():
            assert np.all(p4.sum(axis=1) > 0.0), f"unfilled fixed diagnostic rows in {name}/{mode}"

    results = {}
    for name in methods:
        p4 = oof[name]
        assert np.isfinite(p4).all()
        fold_scores = {fid: (p4 * np.arange(4, dtype=np.float64)[None, :]).sum(axis=1) for fid in range(3)}
        results[name] = evaluate(p4, fold_scores)

    refs = ("baseline_joint", "iter3_ea_clean_prog10", "iter4_1_v2bal_prog10", "iter4_1_v2bal_global")
    paired = {}
    for name in methods:
        if name in refs:
            continue
        paired[name] = {}
        for metric in ("ap_ge3", "golden_all", "golden_gap_ge3", "sim088_aes_1to3", "sim096_all", "sim097_all"):
            if metric == "ap_ge3":
                cand = {"by_event": results[name]["by_event_ap3"]}
            else:
                cand = results[name][metric]
            paired[name][metric] = {}
            for ref in refs:
                if metric == "ap_ge3":
                    base = {"by_event": results[ref]["by_event_ap3"]}
                else:
                    base = results[ref][metric]
                paired[name][metric][f"vs_{ref}"] = paired_event_diff(cand, base)

    def verdict(name: str) -> dict:
        d_ap = paired[name]["ap_ge3"]["vs_iter4_1_v2bal_prog10"]
        d_gold = paired[name]["golden_all"]["vs_iter4_1_v2bal_prog10"]
        d96 = paired[name]["sim096_all"]["vs_iter4_1_v2bal_prog10"]
        d97 = paired[name]["sim097_all"]["vs_iter4_1_v2bal_prog10"]
        ap_ok = d_ap["mean"] >= -AP3_NONINF_MARGIN
        golden_ok = d_gold["mean"] > 0.0
        near_ok = (d96["mean"] > 0.0) or (d97["mean"] > 0.0)
        return {
            "ap3_non_inferior_margin": AP3_NONINF_MARGIN,
            "ap3_mean_diff": d_ap["mean"],
            "ap3_ci95": d_ap["event_bootstrap95"],
            "ap3_non_inferior": bool(ap_ok),
            "golden_mean_diff": d_gold["mean"],
            "golden_ci95": d_gold["event_bootstrap95"],
            "golden_improved": bool(golden_ok),
            "sim096_mean_diff": d96["mean"],
            "sim097_mean_diff": d97["mean"],
            "near_dual_improved": bool(near_ok),
            "passed": bool(ap_ok and golden_ok and near_ok),
        }

    gate_verdict = {
        name: verdict(name)
        for name in (
            "iter4_2_burst_perm_global",
            "iter4_2_burst_perm_prog10",
            "iter4_2_burst_zeromean_global",
            "iter4_2_burst_zeromean_prog10",
        )
    }

    fixed_results = {}
    for name, modes in fixed_oof.items():
        fixed_results[name] = {}
        for mode, p4 in modes.items():
            assert np.isfinite(p4).all()
            fold_scores = {fid: (p4 * np.arange(4, dtype=np.float64)[None, :]).sum(axis=1) for fid in range(3)}
            full = evaluate(p4, fold_scores)
            fixed_results[name][mode] = {
                key: full[key]
                for key in (
                    "ap_ge1", "ap_ge2", "ap_ge3", "balanced_recall_4tier",
                    "between_segment_variance_share", "sim088_all", "sim088_aes_1to3",
                    "sim096_all", "sim096_aes_1to3", "sim097_all", "sim097_aes_1to3",
                    "shallow_aes_1to3", "golden_all", "golden_gap1", "golden_gap_ge3",
                    "abs_heldout_dstar_ge2", "retouched_ap",
                )
            }

    fixed_verdict = {}
    for name in fixed_results:
        row = fixed_results[name]["prog10"]
        entry = {
            "prog10_ap_ge3": row["ap_ge3"],
            "prog10_sim096_all": row["sim096_all"]["event_macro"],
            "prog10_sim097_all": row["sim097_all"]["event_macro"],
            "prog10_golden_all": row["golden_all"]["event_macro"],
            "global_ap_ge3": fixed_results[name]["global"]["ap_ge3"],
            "global_sim096_all": fixed_results[name]["global"]["sim096_all"]["event_macro"],
            "global_sim097_all": fixed_results[name]["global"]["sim097_all"]["event_macro"],
            "global_golden_all": fixed_results[name]["global"]["golden_all"]["event_macro"],
        }
        if "prog10_direct" in fixed_results[name]:
            direct = fixed_results[name]["prog10_direct"]
            entry.update(
                {
                    "prog10_direct_ap_ge3": direct["ap_ge3"],
                    "prog10_direct_sim096_all": direct["sim096_all"]["event_macro"],
                    "prog10_direct_sim097_all": direct["sim097_all"]["event_macro"],
                    "prog10_direct_golden_all": direct["golden_all"]["event_macro"],
                }
            )
        fixed_verdict[name] = entry

    args.out.mkdir(parents=True, exist_ok=True)
    save_payload = {"fingerprints": np.array(train_fps)}
    for name in (
        "iter4_2_burst_perm_global",
        "iter4_2_burst_perm_prog10",
        "iter4_2_burst_zeromean_global",
        "iter4_2_burst_zeromean_prog10",
    ):
        save_payload[name] = oof[name]
    primary_fixed = []
    for tau in TAUS:
        tag = f"t{int(round(tau * 100)):03d}"
        primary_fixed.extend([f"{tag}_perm_gated", f"{tag}_perm_ungated", f"{tag}_zeromean"])
    for name in primary_fixed:
        for mode in ("global", "prog10"):
            save_payload[f"fixed_{name}_{mode}"] = fixed_oof[name][mode]
        if "prog10_direct" in fixed_oof[name]:
            save_payload[f"fixed_{name}_prog10_direct"] = fixed_oof[name]["prog10_direct"]
    for fid in range(3):
        save_payload[f"fit_oof_global_f{fid}"] = fit_oof_global[fid]
        save_payload[f"fit_oof_prog10_f{fid}"] = fit_oof_prog10[fid]
    for tau in TAUS:
        tag = f"t{int(round(tau * 100)):03d}"
        save_payload[f"cluster_id_{tag}"] = graphs[tau]["cid"]
        save_payload[f"cluster_gate_{tag}"] = graphs[tau]["gate"]
        save_payload[f"cluster_all_equiv_photo_{tag}"] = graphs[tau]["all_eq_photo"]
    np.savez(args.out / "oof_iter4_2_probs.npz", **save_payload)

    report = {
        "experiment": "iter4_2_burst_tiebreak_20261127",
        "scope": "v2 train 14 events 3-fold OOF; val/test strictly untouched",
        "data": {
            "n_train": n_tr,
            "n_train_events": len(train_events),
            "train_events": train_events,
            "folds": folds,
            "similar_edges_cos088": int(len(sim_l)),
            "similar_edges_same_shape": int(same_shape_edge.sum()),
            "cross_tier_pairs": {name: int(sel.sum()) for name, sel in pair_sets.items()},
            "golden_pairs": int(len(golden_rows)),
            "abs_pairs_dstar_ge2": int(sum(1 for _w, _l, d, _s in abs_pairs_tr if d >= 2)),
            "retouched_events": len(retouched_events),
            "graphs": {f"{tau:.2f}": graphs[tau]["stats"] for tau in TAUS},
        },
        "reproduction_gate_iter4_1_v2bal": reproduction_gate,
        "nested_selection": selection,
        "fit_inner_oos_diagnostics": fit_diag,
        "methods": results,
        "paired_event_diff": paired,
        "gate_verdict": gate_verdict,
        "fixed_hyperparameter_diagnostics": fixed_results,
        "fixed_hyperparameter_summary": fixed_verdict,
        "invariants": invariant,
        "provenance": {"script_sha256": digest(Path(__file__)), "elapsed_seconds": round(time.monotonic() - started, 2)},
    }
    write_json(args.out / "report.json", report)

    print("\n=== REPRODUCTION GATE (iter4.1 v2bal) ===", flush=True)
    for row in reproduction_gate:
        print(f"  fold {row['fold']}: global {row['max_abs_global']:.2e} prog10 {row['max_abs_prog10']:.2e}", flush=True)

    print("\n=== NESTED SELECTION (fit_events inner-OOS) ===", flush=True)
    for row in selection:
        bp, bz = row["burst_perm"], row["burst_zeromean"]
        print(
            f"  fold {row['fold']}: perm tau={bp['tau_cos']:.2f} w_p={bp['w_p']:.1f} lam={bp['lam']:.2f} gate={bp['soft_gate']} "
            f"fit_obj={bp['objective']:.4f} | zeromean tau={bz['tau_cos']:.2f} w_p={bz['w_p']:.1f} beta={bz['beta']:.2f} "
            f"fit_obj={bz['objective']:.4f}",
            flush=True,
        )

    print("\n=== ITERATION 4.2 SUMMARY (v2 train 14-event OOF) ===", flush=True)
    header = (
        f"{'Method':32s} | {'AP>=3':6s} | {'AP>=1':6s} | {'Rec4':6s} | {'SegVar':6s} "
        f"| {'Sim1-3':6s} | {'Sim96':6s} | {'Sim97':6s} | {'Golden':6s} | {'G_gap3':6s} | {'AbsD2':6s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for name in methods:
        row = results[name]
        print(
            f"{name:32s} | {row['ap_ge3']:.4f} | {row['ap_ge1']:.4f} | {row['balanced_recall_4tier']:.4f} "
            f"| {row['between_segment_variance_share']:.4f} | {row['sim088_aes_1to3']['event_macro']:.4f} "
            f"| {row['sim096_all']['event_macro']:.4f} | {row['sim097_all']['event_macro']:.4f} "
            f"| {row['golden_all']['event_macro']:.4f} | {row['golden_gap_ge3']['event_macro']:.4f} "
            f"| {row['abs_heldout_dstar_ge2']:.4f}",
            flush=True,
        )

    print("\n=== PAIRED VS iter4_1_v2bal_prog10 (AP>=3 / Golden / Sim96 / Sim97) ===", flush=True)
    for name in gate_verdict:
        d = paired[name]
        print(
            f"  {name:30s}: AP3 {d['ap_ge3']['vs_iter4_1_v2bal_prog10']['mean']:+.4f} "
            f"{d['ap_ge3']['vs_iter4_1_v2bal_prog10']['event_bootstrap95']} | "
            f"Golden {d['golden_all']['vs_iter4_1_v2bal_prog10']['mean']:+.4f} "
            f"{d['golden_all']['vs_iter4_1_v2bal_prog10']['event_bootstrap95']} | "
            f"Sim96 {d['sim096_all']['vs_iter4_1_v2bal_prog10']['mean']:+.4f} | "
            f"Sim97 {d['sim097_all']['vs_iter4_1_v2bal_prog10']['mean']:+.4f}",
            flush=True,
        )
        v = gate_verdict[name]
        print(
            f"    gate: ap3_non_inferior={v['ap3_non_inferior']} golden_improved={v['golden_improved']} "
            f"near_dual_improved={v['near_dual_improved']} => passed={v['passed']}",
            flush=True,
        )

    print("\n=== FIXED HYPERPARAMETER DIAGNOSTICS (prog10) ===", flush=True)
    for name, row in fixed_verdict.items():
        direct = ""
        if "prog10_direct_ap_ge3" in row:
            direct = (
                f" | direct AP3={row['prog10_direct_ap_ge3']:.4f} Sim96={row['prog10_direct_sim096_all']:.4f} "
                f"Sim97={row['prog10_direct_sim097_all']:.4f} Golden={row['prog10_direct_golden_all']:.4f}"
            )
        print(
            f"  {name:28s} AP3={row['prog10_ap_ge3']:.4f} Sim96={row['prog10_sim096_all']:.4f} "
            f"Sim97={row['prog10_sim097_all']:.4f} Golden={row['prog10_golden_all']:.4f} "
            f"| global AP3={row['global_ap_ge3']:.4f} Golden={row['global_golden_all']:.4f}{direct}",
            flush=True,
        )

    print(
        f"\n  invariants: multiset={invariant['perm_multiset_preserved']} "
        f"isolated={invariant['perm_isolated_rows_unchanged']} "
        f"zeromean_shift_sum={invariant['zeromean_max_abs_cluster_shift_sum']:.2e}",
        flush=True,
    )
    print(f"  done in {time.monotonic() - started:.1f}s -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
