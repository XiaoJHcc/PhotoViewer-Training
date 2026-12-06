"""迭代 4：非对称底线否决门控 + 题材软门控 1–3★ 构图 + 同机位容差动体/物理残差（仅 v2 train 14 事件 OOF）。

预登记见 EXECUTION-LOG.md 2026-11-26「迭代 4」。严格遵循 METHODOLOGY.md §4“一次只动一个前提”，在相同的
外层 3 折 × 内层两半事件嵌套互评框架上做四臂受控消融（严禁触碰 val 与 test）：
- 对照锚点：baseline_joint 与复现的迭代 3 最优臂（iter3_ea_clean_global / iter3_ea_clean_prog10）；
- Arm 1 (iter4a_asym_decoupled)：仅启用支柱 1+3（198 维含景深虚化与合焦边缘截断不变量的软槽特征；将混合构图头
  拆为纯 0v1 底线头 slot_floor 与纯 1–3★ 3 潜在题材软门控镜像头 slot_aes_1to3；序贯延续比链式概率 P(>=k)=∏σ(rel_r)
  配非正软铰链底线否决 -β*softplus(τ - q_floor) <= 0 与独立正则尺度）；
- Arm 2 (iter4b_burst_only)：在迭代 3 对称架构上仅加入支柱 2（无序同段 cos>=0.90 同机位相对物理残差 + 5x5 位移容差
  跨帧瞬态动体图 Transient Change-Map 训练的低容量 burst_floor / burst_aes）；
- Arm 3 (iter4c_full)：支柱 1+2+3 完整联立（输出脱窗单图 global 与套 [-10,+10] 渐进存活锦标赛 prog10 双读数）。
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
from iter2b_soft_slot_comp import PROTO_K, extract_soft_slot_batch, fit_patch_kmeans
from iter3_tournament_and_fusion import (
    KAPPA_WIN,
    WINDOW_HALF,
    apply_progressive_tournament_np,
    calibrate_survival_shifts,
    fit_predict_joint_subset,
    train_explain_away_head,
    zscore_by_event,
)
from scene_comparator import segments_of, similar_edges
from within_scene_audit import capture_seconds

SHUFFLE_SEED = 20261126
BOOTSTRAP_SEED = 20261126

# 198 维软槽特征中严格镜像不变的 26 个题材上下文索引（供 3 潜在题材软门控读取，不含左右方向量）
GENRE_CTX_IDX = (
    list(range(0, 16))  # K=16 通用原型画面占比 mass_k
    + [
        165,  # horizon_strength (天际线/水平分界强度)
        168,  # vsplit_strength (垂直结构分界)
        176,  # is_portrait (画幅横竖)
        181,  # h_line_w (长水平线总权重)
        183,  # v_line_w (长垂直建筑线总权重)
        190,  # bokeh_pop (sharp_p90 - sharp_mean)
        191,  # bokeh_ratio (sharp_p90 / (sharp_mean + 0.05))
        193,  # sharp_focus_area (合焦面积占比)
        194,  # border_soft_bokeh (外圈柔焦虚化度)
        197,  # top_third_texture (上三分之一纹理密度：开阔天空 vs 枝叶满幅特写)
    ]
)


@torch.no_grad()
def extract_soft_slot_v2_batch(
    u_hw: torch.Tensor, cv_hw: torch.Tensor, global_phys: torch.Tensor, centers: torch.Tensor
) -> torch.Tensor:
    """在迭代 2B 的 190 维软槽特征基础上增补 8 维景深虚化与合焦边缘截断不变量，输出 [B, 198]。"""
    base190 = extract_soft_slot_batch(u_hw, cv_hw, global_phys, centers)
    b, h, w, _ = u_hw.shape
    device = u_hw.device

    rim_mask = torch.zeros((h, w), device=device, dtype=torch.float32)
    rim_mask[0, :] = rim_mask[-1, :] = rim_mask[:, 0] = rim_mask[:, -1] = 1.0
    outer2_mask = torch.zeros((h, w), device=device, dtype=torch.float32)
    outer2_mask[:2, :] = outer2_mask[-2:, :] = outer2_mask[:, :2] = outer2_mask[:, -2:] = 1.0
    inner_mask = 1.0 - outer2_mask

    sharp_map = cv_hw[:, 0, :, :]  # [B, H, W]
    sharp_flat = sharp_map.reshape(b, -1)
    sharp_p90 = torch.quantile(sharp_flat, 0.90, dim=1)
    sharp_mean = sharp_map.mean(dim=(1, 2))

    bokeh_pop = sharp_p90 - sharp_mean
    bokeh_ratio = sharp_p90 / (sharp_mean + 0.05)

    inner_bool = inner_mask > 0.5
    outer_bool = outer2_mask > 0.5
    sharp_in_p90 = torch.quantile(sharp_map[:, inner_bool], 0.90, dim=1)
    sharp_out_med = torch.quantile(sharp_map[:, outer_bool], 0.50, dim=1)
    inner_vs_outer = sharp_in_p90 - sharp_out_med

    sharp_focus_area = (sharp_map > (0.5 * sharp_p90[:, None, None])).float().mean(dim=(1, 2))
    rel_sharp = (sharp_map / (sharp_p90[:, None, None] + 0.04)).clamp(0.0, 1.5)
    border_soft_bokeh = ((1.0 - rel_sharp.clamp(0.0, 1.0)) * outer2_mask[None]).sum(dim=(1, 2)) / outer2_mask.sum()

    # 局部语义反差 × 相对锐度加权的边缘截断：仅惩罚合焦实体的贴边腰斩，放行散景虚化枝叶贴边
    perm = u_hw.permute(0, 3, 1, 2)
    loc_mean = F.normalize(F.avg_pool2d(F.pad(perm, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1), dim=1)
    local_anom = (1.0 - (u_hw * loc_mean.permute(0, 2, 3, 1)).sum(dim=-1)).clamp_min(0.0)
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
    cnt[:, :-1, :] += 1.0
    cnt[:, 1:, :] += 1.0
    bnd = bnd / cnt.clamp_min(1.0)

    sharp_rim_trunc = ((0.25 + local_anom + bnd) * rel_sharp * rim_mask[None]).sum(dim=(1, 2)) / rim_mask.sum()

    mean_u = F.normalize(u_hw.mean(dim=(1, 2), keepdim=True), dim=-1)
    rar = (1.0 - (u_hw * mean_u).sum(dim=-1)).clamp_min(0.0)
    fg_dominance = (rar > 0.25).float().mean(dim=(1, 2))
    top_third_texture = bnd[:, : max(1, h // 3), :].mean(dim=(1, 2))

    extra8 = torch.stack(
        [
            bokeh_pop,
            bokeh_ratio,
            inner_vs_outer,
            sharp_focus_area,
            border_soft_bokeh,
            sharp_rim_trunc,
            fg_dominance,
            top_third_texture,
        ],
        dim=-1,
    )
    return torch.cat([base190, extra8], dim=-1)


@torch.no_grad()
def compute_fold_views_v2(
    patches_mm: np.ndarray,
    shapes: np.ndarray,
    offsets: np.ndarray,
    spatial_cv32: np.ndarray,
    global_phys: np.ndarray,
    centers: torch.Tensor,
    with_shuffle: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """提取全量照片的 (z_orig, z_mirror, 可选 z_shuffle_pos) 198 维连续特征矩阵。"""
    n = len(shapes)
    by_shape: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (hp, wp) in enumerate(shapes.tolist()):
        by_shape[(int(hp), int(wp))].append(idx)

    z_orig = np.empty((n, 198), dtype=np.float32)
    z_mirror = np.empty((n, 198), dtype=np.float32)
    z_shuf = np.empty((n, 198), dtype=np.float32) if with_shuffle else None
    cv32_t = torch.from_numpy(spatial_cv32)

    for (hp, wp), rows in by_shape.items():
        ntok = hp * wp
        for start in range(0, len(rows), 256):
            chunk = rows[start : start + 256]
            bsz = len(chunk)
            tok_np = np.empty((bsz, ntok, 384), dtype=np.float16)
            shuf_perms = np.empty((bsz, ntok), dtype=np.int64) if with_shuffle else None
            for s_idx, r_idx in enumerate(chunk):
                tok_np[s_idx] = patches_mm[int(offsets[r_idx]) : int(offsets[r_idx + 1])]
                if with_shuffle and shuf_perms is not None:
                    shuf_perms[s_idx] = np.random.default_rng([SHUFFLE_SEED, r_idx]).permutation(ntok)

            u_flat = F.normalize(torch.from_numpy(tok_np).cuda().float(), dim=-1)
            u_hw = u_flat.reshape(bsz, hp, wp, 384)
            cv_hw = F.interpolate(cv32_t[chunk].cuda(), size=(hp, wp), mode="bilinear", align_corners=False)
            gp = torch.from_numpy(global_phys[chunk]).cuda()

            z_orig[chunk] = extract_soft_slot_v2_batch(u_hw, cv_hw, gp, centers).cpu().numpy()
            z_mirror[chunk] = (
                extract_soft_slot_v2_batch(torch.flip(u_hw, dims=[2]), torch.flip(cv_hw, dims=[3]), gp, centers)
                .cpu()
                .numpy()
            )
            if with_shuffle and z_shuf is not None and shuf_perms is not None:
                perm_t = torch.from_numpy(shuf_perms).cuda()
                u_s = torch.gather(u_flat, 1, perm_t.unsqueeze(-1).expand(-1, -1, 384)).reshape(bsz, hp, wp, 384)
                cv_s = torch.gather(cv_hw.reshape(bsz, 7, ntok), 2, perm_t.unsqueeze(1).expand(-1, 7, -1)).reshape(
                    bsz, 7, hp, wp
                )
                z_shuf[chunk] = extract_soft_slot_v2_batch(u_s, cv_s, gp, centers).cpu().numpy()

    return z_orig, z_mirror, z_shuf


@torch.no_grad()
def load_or_compute_stance_features(
    cache_path: Path,
    train_fps: list[str],
    seg_tr: np.ndarray,
    dino_tr: np.ndarray,
    order_tr: np.ndarray,
    shapes_tr: np.ndarray,
    offsets_found: np.ndarray,
    patches_mm: np.ndarray,
    sp_cv_tr: np.ndarray,
    rigid_tr: np.ndarray,
    geom_tr: np.ndarray,
) -> np.ndarray:
    """提取或读取 18 维无序同机位（同段 cos>=0.90）相对物理残差 + 5x5 位移容差跨帧瞬态动体特征。

    严格遵守防泄漏与防伪规则契约：
    1. 邻居图仅限同一事件、同一拍摄段内部 DINO cos >= 0.90 的无向对称图，100% 不读任何星级标签、不跨事件；
    2. 完全对称无序（不读 capture_time 先后顺序，严守 SUPERVISION §0.2 #28）；
    3. 所有特征均对本机位邻居做 cos^4 加权中心化残差，孤立照恒为精确 0.0，天然零段间方差。
    """
    fp_hash = hashlib.sha256("\n".join(train_fps).encode("utf-8")).hexdigest()
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as arc:
            if str(arc["fp_sha256"]) == fp_hash and arc["stance_features"].shape == (len(train_fps), 18):
                return arc["stance_features"].astype(np.float32)

    t0 = time.monotonic()
    n_tr = len(train_fps)
    gphys = build_clean_global_phys(rigid_tr, geom_tr)
    sim_l, sim_r, sim_cos = similar_edges(segments_of(np.arange(n_tr), seg_tr), dino_tr)

    nb_all: list[list[tuple[int, float]]] = [[] for _ in range(n_tr)]
    nb_same_shape: list[list[tuple[int, float]]] = [[] for _ in range(n_tr)]
    for a, b, c in zip(sim_l.tolist(), sim_r.tolist(), sim_cos.tolist()):
        if c >= 0.90:
            nb_all[a].append((b, c))
            nb_all[b].append((a, c))
            if tuple(shapes_tr[a]) == tuple(shapes_tr[b]):
                nb_same_shape[a].append((b, c))
                nb_same_shape[b].append((a, c))

    for i in range(n_tr):
        if len(nb_all[i]) > 8:
            nb_all[i] = sorted(nb_all[i], key=lambda x: -x[1])[:8]
        if len(nb_same_shape[i]) > 6:
            nb_same_shape[i] = sorted(nb_same_shape[i], key=lambda x: -x[1])[:6]

    # Part A: 8 维单图关键清晰/虚实/抖动/倾角量 -> 算同机位残差
    # sp_cv_tr: [N, 7, 32, 32] -> ch0=sharp, ch1=acuity, ch3=drag
    outer2_32 = np.zeros((32, 32), dtype=bool)
    outer2_32[:2, :] = outer2_32[-2:, :] = outer2_32[:, :2] = outer2_32[:, -2:] = True
    inner_32 = ~outer2_32
    sharp32 = sp_cv_tr[:, 0]
    drag32 = sp_cv_tr[:, 3]
    center_pop = sharp32[:, inner_32].mean(axis=1) - sharp32[:, outer2_32].mean(axis=1)
    sharp_p95 = np.percentile(sharp32.reshape(n_tr, -1), 95, axis=1).astype(np.float32)
    drag_p90 = np.percentile(drag32.reshape(n_tr, -1), 90, axis=1).astype(np.float32)

    raw_phys8 = np.stack(
        [
            rigid_tr[:, 2],  # sharp_p90 (+)
            rigid_tr[:, 3],  # acuity_p90 (+)
            sharp_p95 - rigid_tr[:, 1],  # bokeh_peak_pop (+)
            center_pop.astype(np.float32),  # center_sharp_pop (+)
            -gphys[:, 11],  # -eff_shake (+)
            -drag_p90,  # -drag_p90 (+)
            -gphys[:, 2] * gphys[:, 1],  # -has_accel * frame_roll_abs (+)
            -gphys[:, 6],  # -h_tilt_abs (+)
        ],
        axis=1,
    ).astype(np.float32)

    rel_phys8 = np.zeros_like(raw_phys8)
    for i in range(n_tr):
        if nb_all[i]:
            w = np.array([c**4 for _, c in nb_all[i]], dtype=np.float32)
            idx_nb = [j for j, _ in nb_all[i]]
            conf = float(w.sum() / (w.sum() + 0.5))
            rel_phys8[i] = conf * (raw_phys8[i] - (w[:, None] * raw_phys8[idx_nb]).sum(axis=0) / w.sum())

    # Part B: 10 维 5x5 位移容差跨帧瞬态动体图特征 -> 算同机位残差
    by_shape: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, (hp, wp) in enumerate(shapes_tr.tolist()):
        if nb_same_shape[i]:
            by_shape[(int(hp), int(wp))].append(i)

    raw_trans10 = np.zeros((n_tr, 10), dtype=np.float32)
    for (hp, wp), rows in by_shape.items():
        involved = sorted(set(rows) | {j for i in rows for j, _ in nb_same_shape[i]})
        loc_of = {idx: k for k, idx in enumerate(involved)}
        ntok = hp * wp
        tok_np = np.empty((len(involved), ntok, 384), dtype=np.float16)
        for k, idx in enumerate(involved):
            r_f = int(order_tr[idx])
            tok_np[k] = patches_mm[int(offsets_found[r_f]) : int(offsets_found[r_f + 1])]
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
        inner = 1.0 - outer2
        thirds = torch.exp(-(((xx.abs() - 1.0 / 6.0) ** 2 + (yy.abs() - 1.0 / 6.0) ** 2) / 0.03))

        max_k = 6
        for st in range(0, len(rows), 256):
            ch = rows[st : st + 256]
            b = len(ch)
            anch_k = torch.tensor([loc_of[i] for i in ch], device="cuda", dtype=torch.long)
            nb_k = torch.zeros((b, max_k), device="cuda", dtype=torch.long)
            nb_w = torch.zeros((b, max_k), device="cuda", dtype=torch.float32)
            for bi, i in enumerate(ch):
                for ni, (j, c) in enumerate(nb_same_shape[i]):
                    nb_k[bi, ni] = loc_of[j]
                    nb_w[bi, ni] = c**4
            w_sum = nb_w.sum(dim=1, keepdim=True).clamp_min(1e-6)
            nb_wn = nb_w / w_sum

            ua = u_all[anch_k].float()
            t_map = torch.zeros((b, hp, wp), device="cuda")
            for m_slot in range(max_k):
                active = nb_wn[:, m_slot] > 0
                if not torch.any(active):
                    continue
                unb_pad = F.pad(
                    u_all[nb_k[active, m_slot]].float().permute(0, 3, 1, 2), (2, 2, 2, 2), mode="replicate"
                ).permute(0, 2, 3, 1)
                ua_act = ua[active]
                best_sim = torch.full((int(active.sum()), hp, wp), -1.0, device="cuda")
                for dy in range(5):
                    for dx in range(5):
                        sim_cur = (ua_act * unb_pad[:, dy : dy + hp, dx : dx + wp, :]).sum(dim=-1)
                        best_sim = torch.maximum(best_sim, sim_cur)
                t_map[active] += nb_wn[active, m_slot][:, None, None] * (1.0 - best_sim).clamp_min(0.0)

            sharp = cv_all[anch_k, 0]
            drag = cv_all[anch_k, 3]
            t_mean = t_map.mean(dim=(1, 2))
            t_p95 = torch.quantile(t_map.reshape(b, -1), 0.95, dim=1)
            t_rim = (t_map * rim[None]).sum(dim=(1, 2)) / rim.sum()
            t_out = (t_map * outer2[None]).sum(dim=(1, 2)) / outer2.sum()
            t_in = (t_map * inner[None]).sum(dim=(1, 2)) / inner.sum()
            t_th = (t_map * thirds[None]).sum(dim=(1, 2)) / thirds.sum()
            t_rim_ratio = t_rim / (t_mean + 0.01)
            t_tot = t_map.sum(dim=(1, 2)) + 1e-3
            t_sh_adv = (t_map * (sharp - sharp.mean(dim=(1, 2), keepdim=True))).sum(dim=(1, 2)) / t_tot
            t_drag = (t_map * drag).sum(dim=(1, 2)) / t_tot
            t_lr_asym = (t_map * xx[None]).sum(dim=(1, 2)).abs() / t_tot

            raw_trans10[ch] = (
                torch.stack(
                    [t_mean, t_p95, t_rim, t_out, t_in, t_th, t_rim_ratio, t_sh_adv, t_drag, t_lr_asym], dim=-1
                )
                .cpu()
                .numpy()
            )

    rel_trans10 = np.zeros_like(raw_trans10)
    for i in range(n_tr):
        if nb_same_shape[i]:
            w = np.array([c**4 for _, c in nb_same_shape[i]], dtype=np.float32)
            idx_nb = [j for j, _ in nb_same_shape[i]]
            conf = float(w.sum() / (w.sum() + 0.5))
            rel_trans10[i] = conf * (raw_trans10[i] - (w[:, None] * raw_trans10[idx_nb]).sum(axis=0) / w.sum())

    stance_18 = np.concatenate([rel_phys8, rel_trans10], axis=1).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, stance_features=stance_18, fp_sha256=np.array(fp_hash))
    print(f"  computed & cached 18-d stance transient+physics features in {time.monotonic() - t0:.1f}s", flush=True)
    return stance_18


class TaskPureSegmentSampler:
    """按成因严格隔离的 100% 同段成对抽样器：floor_0v1 仅抽 0★ vs >=1★，aes_1to3 仅抽 >=1★ 之间审美对比。"""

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
        mode: str,
        sim_only: bool = False,
    ):
        self.subpools: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        sources = [(sim_l, sim_r, ~phys_eq & (tiers[sim_l] != tiers[sim_r]))]
        if not sim_only:
            sources.append((win_l, win_r, tiers[win_l] != tiers[win_r]))

        for l_arr, r_arr, mask_valid in sources:
            in_fit = mask_valid & np.isin(event_of[l_arr], fit_events) & (event_of[l_arr] == event_of[r_arr])
            la, ra = l_arr[in_fit], r_arr[in_fit]
            pos = np.where(tiers[la] > tiers[ra], la, ra)
            neg = np.where(tiers[la] > tiers[ra], ra, la)
            gap = np.abs(tiers[pos] - tiers[neg])

            if mode == "floor_0v1":
                keep = tiers[neg] == 0
            elif mode == "aes_1to3":
                keep = tiers[neg] >= 1
            else:
                raise ValueError(f"Unknown sampler mode: {mode}")

            p_sub, n_sub, g_sub = pos[keep], neg[keep], gap[keep]
            if len(p_sub) == 0:
                continue
            deg = np.bincount(np.concatenate([p_sub, n_sub]), minlength=len(tiers)).astype(np.float64)
            raw_w = np.where(g_sub >= 2, 1.5, 1.0) / np.sqrt(np.maximum(deg[p_sub] * deg[n_sub], 1.0))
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


class GenreGatedMirrorScorer(nn.Module):
    """水平镜像严格不变的 3 潜在题材软门控低容量评分器（~873 参数，零查表背题风险）。"""

    def __init__(self, dim: int, genre_idx: list[int], n_genres: int = 3):
        super().__init__()
        self.register_buffer("genre_idx", torch.tensor(genre_idx, dtype=torch.long))
        self.gate = nn.Linear(len(genre_idx), n_genres)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

        self.base_lin = nn.Linear(dim, 1, bias=False)
        self.drop = nn.Dropout(0.35)
        self.expert_lin = nn.Linear(dim, n_genres, bias=False)
        nn.init.zeros_(self.expert_lin.weight)

    def _branch(self, z: torch.Tensor, g_weights: torch.Tensor) -> torch.Tensor:
        if self.training:
            z = z + 0.08 * torch.randn_like(z)
        base = self.base_lin(z).squeeze(-1)
        exp_out = self.expert_lin(self.drop(z))  # [B, M]
        return base + 0.5 * (g_weights * exp_out).sum(dim=-1)

    def forward(self, z_orig: torch.Tensor, z_mirror: torch.Tensor) -> torch.Tensor:
        z_sym = 0.5 * (z_orig + z_mirror)
        c_genre = z_sym[:, self.genre_idx]
        g_weights = torch.softmax(self.gate(c_genre), dim=-1)
        return 0.5 * (self._branch(z_orig, g_weights) + self._branch(z_mirror, g_weights))


class StanceRefinerNet(nn.Module):
    """基于 18 维同机位残差的极低容量精炼器（孤立照输入全 0 时恒输出精确 0.0，零段间偏置）。"""

    def __init__(self, dim: int = 18):
        super().__init__()
        self.lin = nn.Linear(dim, 1, bias=False)
        self.res = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(dim, 8, bias=False),
            nn.Tanh(),
            nn.Linear(8, 1, bias=False),
        )
        nn.init.zeros_(self.res[-1].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            # 仅对非零（有同机位邻居）样本施加微抖动，保持孤立照恒为 0
            has_nb = (x.abs().sum(dim=-1, keepdim=True) > 1e-7).float()
            x = x + has_nb * 0.05 * torch.randn_like(x)
        return (self.lin(x) + 0.4 * self.res(x)).squeeze(-1)


def train_decoupled_slot_subset(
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
    eval_shuffle: bool = False,
) -> dict[str, np.ndarray]:
    """在指定 fit_events 上分别用纯 0v1 训 slot_floor、用纯 1–3★ 训题材软门控 slot_aes_1to3（及可选打乱对照）。"""
    fit_mask = np.isin(event_tr, fit_events)
    centers = fit_patch_kmeans(patches_mm, offsets_found, order_tr[fit_mask], PROTO_K, seed=seed_base)
    zo_f, zm_f, zs_f = compute_fold_views_v2(
        patches_mm, shapes_found, offsets_found, spatial_cv32_found, global_phys_found, centers, with_shuffle=eval_shuffle
    )
    zo_raw, zm_raw = zo_f[order_tr], zm_f[order_tr]
    fit_cat = np.concatenate([zo_raw[fit_mask], zm_raw[fit_mask]], axis=0)
    mu = fit_cat.mean(axis=0, keepdims=True)
    sd = np.maximum(fit_cat.std(axis=0, keepdims=True), 1e-5)
    zo_gpu = torch.from_numpy(((zo_raw - mu) / sd).clip(-8.0, 8.0).astype(np.float32)).cuda()
    zm_gpu = torch.from_numpy(((zm_raw - mu) / sd).clip(-8.0, 8.0).astype(np.float32)).cuda()

    sampler_floor = TaskPureSegmentSampler(
        sim_l, sim_r, phys_eq, win_l, win_r, tiers_tr, event_tr, fit_events, mode="floor_0v1"
    )
    sampler_aes = TaskPureSegmentSampler(
        sim_l, sim_r, phys_eq, win_l, win_r, tiers_tr, event_tr, fit_events, mode="aes_1to3"
    )

    n_tr = len(order_tr)
    n_seeds = 3 if eval_shuffle else 2
    steps = 850

    def run_task(sampler: TaskPureSegmentSampler, o_t: torch.Tensor, m_t: torch.Tensor, offset: int, wd: float) -> np.ndarray:
        preds = np.zeros((n_seeds, n_tr), dtype=np.float32)
        for s_i in range(n_seeds):
            torch.manual_seed(seed_base + offset + 37 * s_i)
            rng = np.random.default_rng(seed_base + offset + 37 * s_i)
            net = GenreGatedMirrorScorer(o_t.shape[1], GENRE_CTX_IDX, n_genres=3).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=wd)
            net.train()
            for _ in range(steps):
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

    out = {
        "slot_floor": run_task(sampler_floor, zo_gpu, zm_gpu, offset=100, wd=0.30),
        "slot_aes": run_task(sampler_aes, zo_gpu, zm_gpu, offset=300, wd=0.38),
    }
    if eval_shuffle and zs_f is not None:
        zs_raw = zs_f[order_tr]
        s_mu = zs_raw[fit_mask].mean(axis=0, keepdims=True)
        s_sd = np.maximum(zs_raw[fit_mask].std(axis=0, keepdims=True), 1e-5)
        zs_gpu = torch.from_numpy(((zs_raw - s_mu) / s_sd).clip(-8.0, 8.0).astype(np.float32)).cuda()
        out["slot_aes_shuffle_pos"] = run_task(sampler_aes, zs_gpu, zs_gpu, offset=500, wd=0.38)
    return out


def train_stance_subset(
    stance_raw: np.ndarray,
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
    """在指定 fit_events 上训练同机位底线精炼头 burst_floor 与同机位审美/动体精炼头 burst_aes。"""
    fit_mask = np.isin(event_tr, fit_events)
    active_fit = fit_mask & (np.abs(stance_raw).sum(axis=1) > 1e-7)
    # 仅除以拟合折有邻居样本的标准差，不减均值，确保无邻居孤立照恒保持精确 0.0！
    sd = np.maximum(np.sqrt(np.mean(stance_raw[active_fit] ** 2, axis=0, keepdims=True)), 1e-4)
    st_gpu = torch.from_numpy((stance_raw / sd).clip(-6.0, 6.0).astype(np.float32)).cuda()

    sam_fl = TaskPureSegmentSampler(
        sim_l, sim_r, phys_eq, win_l, win_r, tiers_tr, event_tr, fit_events, mode="floor_0v1", sim_only=True
    )
    sam_ae = TaskPureSegmentSampler(
        sim_l, sim_r, phys_eq, win_l, win_r, tiers_tr, event_tr, fit_events, mode="aes_1to3", sim_only=True
    )

    def run_one(sampler: TaskPureSegmentSampler, offset: int) -> np.ndarray:
        preds = np.zeros((3, len(stance_raw)), dtype=np.float32)
        for s_i in range(3):
            torch.manual_seed(seed_base + offset + 41 * s_i)
            rng = np.random.default_rng(seed_base + offset + 41 * s_i)
            net = StanceRefinerNet(stance_raw.shape[1]).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.45)
            net.train()
            for _ in range(650):
                p_i, n_i = sampler.draw(rng, 256)
                idx_b = torch.as_tensor(np.concatenate([p_i, n_i]), device="cuda", dtype=torch.long)
                u_b = net(st_gpu[idx_b])
                loss = F.softplus(-(u_b[: len(p_i)] - u_b[len(p_i) :])).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                preds[s_i] = net(st_gpu).cpu().numpy()
        return preds.mean(axis=0)

    return run_one(sam_fl, 11), run_one(sam_ae, 97)


def probs_from_continuation_logits(s1: np.ndarray, h2: np.ndarray, h3: np.ndarray) -> np.ndarray:
    """序贯延续比链式法则还原合法四档概率：P(>=1)=σ(s1), P(>=2)=c1*σ(h2), P(>=3)=c2*σ(h3)。"""
    sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    c1 = sig(s1)
    c2 = c1 * sig(h2)
    c3 = c2 * sig(h3)
    out = np.stack([1.0 - c1, c1 - c2, c2 - c3, c3], axis=1)
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)


def apply_continuation_tournament_np(
    s1_all: np.ndarray,
    h2_all: np.ndarray,
    h3_all: np.ndarray,
    event_of: np.ndarray,
    times_sec: np.ndarray,
    tourney_alpha: float,
    surv_shifts: tuple[float, float],
) -> np.ndarray:
    """在每个事件内部按三轮累积存活坐标执行序贯延续比 [-10,+10] 渐进锦标赛算子。"""
    sh1, sh2 = surv_shifts
    out = np.empty((len(s1_all), 4), dtype=np.float64)
    sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    for ev in np.unique(event_of):
        idx = np.flatnonzero(event_of == ev)
        seq = idx[np.argsort(times_sec[idx], kind="stable")]
        m = len(seq)
        if m <= 1:
            out[seq] = probs_from_continuation_logits(s1_all[seq], h2_all[seq], h3_all[seq])
            continue

        s1 = s1_all[seq].astype(np.float64)
        h2 = h2_all[seq].astype(np.float64)
        h3 = h3_all[seq].astype(np.float64)
        pos = np.arange(m, dtype=np.float64)
        not_self = 1.0 - np.eye(m, dtype=np.float64)

        w1 = (np.abs(pos[:, None] - pos[None, :]) <= WINDOW_HALF).astype(np.float64) * not_self
        mu1 = (w1 @ s1) / np.maximum(w1.sum(axis=1), 1.0)
        rel1 = s1 - tourney_alpha * (mu1 - float(s1.mean()))

        q1 = sig(rel1 + sh1)
        c1 = np.cumsum(q1)
        w2 = (q1[None, :] * sig(KAPPA_WIN * (WINDOW_HALF + 0.5 - np.abs(c1[:, None] - c1[None, :])))) * not_self
        mu2 = (w2 @ h2) / np.maximum(w2.sum(axis=1), 1e-5)
        rel2 = h2 - tourney_alpha * (mu2 - float(h2.mean()))

        q2 = q1 * sig(rel2 + sh2)
        c2 = np.cumsum(q2)
        w3 = (q2[None, :] * sig(KAPPA_WIN * (WINDOW_HALF + 0.5 - np.abs(c2[:, None] - c2[None, :])))) * not_self
        mu3 = (w3 @ h3) / np.maximum(w3.sum(axis=1), 1e-5)
        rel3 = h3 - tourney_alpha * (mu3 - float(h3.mean()))

        out[seq] = probs_from_continuation_logits(rel1, rel2, rel3)
    return out


class AsymConditionalHead(nn.Module):
    """非对称底线软铰链否决 + 序贯延续比分类头。

    - Stage 1 (0 -> >=1★): s1 = W_j1 j + b1 + w_fl1 f_floor + w_ae1 f_aes
    - 非正底线软铰链否决: v_veto = -softplus(beta) * softplus(tau - softplus(u_fl) @ f_floor) <= 0
      (过底线照片 v_veto -> 0，绝不给高锐度开阔风光叠加虚假高星奖励；未过底线废片/糊片被单向扣分！)
    - Stage 2 & 3 (1->2★, 2->3★): h_k = W_jk j + b_k + w_aek f_aes + gamma_k * v_veto
    """

    def __init__(self, j_dim: int, fl_dim: int, ae_dim: int):
        super().__init__()
        self.j_lin = nn.Linear(j_dim, 3)
        nn.init.zeros_(self.j_lin.weight)
        nn.init.constant_(self.j_lin.bias, 0.0)

        self.fl_s1 = nn.Linear(fl_dim, 1, bias=False)
        self.ae_all = nn.Linear(ae_dim, 3, bias=False)
        nn.init.zeros_(self.fl_s1.weight)
        nn.init.zeros_(self.ae_all.weight)

        # 非对称底线软铰链参数：初始化在温和下分位 τ = -0.5，仅拦底线以下硬伤片
        self.u_veto_raw = nn.Parameter(torch.zeros(fl_dim))
        self.tau_veto = nn.Parameter(torch.tensor(-0.5))
        self.beta_veto2_raw = nn.Parameter(torch.tensor(-1.2))
        self.beta_veto3_raw = nn.Parameter(torch.tensor(-1.2))

    def forward(self, j_x: torch.Tensor, f_fl: torch.Tensor, f_ae: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        j_out = self.j_lin(j_x)
        ae_out = self.ae_all(f_ae)

        s1 = j_out[:, 0] + self.fl_s1(f_fl).squeeze(-1) + ae_out[:, 0]

        u_pos = F.softplus(self.u_veto_raw)
        q_floor = f_fl @ u_pos
        hinge = F.softplus(self.tau_veto - q_floor)  # 远高于 tau_veto 时指数趋近 0
        v2 = -F.softplus(self.beta_veto2_raw) * hinge
        v3 = -F.softplus(self.beta_veto3_raw) * hinge

        h2 = j_out[:, 1] + ae_out[:, 1] + v2
        h3 = j_out[:, 2] + ae_out[:, 2] + v3
        return s1, h2, h3


def train_asym_explain_away(
    j_all: np.ndarray,
    fl_all: np.ndarray,
    ae_all: np.ndarray,
    tiers: np.ndarray,
    event_of: np.ndarray,
    times_sec: np.ndarray,
    fit_events: list[str],
    tourney_alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """在可微三轮渐进锦标赛算子下训练非对称底线否决 + 序贯延续比头，返回脱窗 global 与套窗 prog10 概率。"""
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
        r1_tgt = float((y_ev >= 1).mean())
        r2_cond = float((y_ev[y_ev >= 1] >= 2).mean()) if np.any(y_ev >= 1) else 0.5
        fit_evs_data.append(
            (
                torch.from_numpy(j_all[idx]).cuda(),
                torch.from_numpy(fl_all[idx]).cuda(),
                torch.from_numpy(ae_all[idx]).cuda(),
                torch.from_numpy(y_ev).cuda().long(),
                torch.from_numpy(w_ev).cuda(),
                torch.from_numpy(raw_d).cuda(),
                r1_tgt,
                r2_cond,
            )
        )

    torch.manual_seed(20261126)
    head = AsymConditionalHead(j_all.shape[1], fl_all.shape[1], ae_all.shape[1]).cuda()
    opt = torch.optim.AdamW(
        [
            {"params": [head.j_lin.weight], "weight_decay": 0.12 * 30.0},
            {"params": [head.fl_s1.weight, head.ae_all.weight, head.u_veto_raw, head.beta_veto2_raw, head.beta_veto3_raw], "weight_decay": 0.06},
            {"params": [head.j_lin.bias, head.tau_veto], "weight_decay": 0.01},
        ],
        lr=8e-3,
    )

    for _ in range(380):
        total_loss = torch.tensor(0.0, device="cuda")
        for j_ev, fl_ev, ae_ev, y_ev, w_ev, w1_mat, r1_tgt, r2_cond in fit_evs_data:
            s1, h2, h3 = head(j_ev, fl_ev, ae_ev)
            m = len(j_ev)
            not_self = 1.0 - torch.eye(m, device="cuda")

            mu1 = (w1_mat @ s1) / w1_mat.sum(dim=1).clamp_min(1.0)
            rel1 = s1 - tourney_alpha * (mu1 - s1.mean())

            with torch.no_grad():
                sh1 = math.log(max(r1_tgt, 0.05) / max(1.0 - r1_tgt, 0.05)) - float(rel1.mean().item())
            q1 = torch.sigmoid(rel1 + sh1)
            c1_pos = torch.cumsum(q1, dim=0)
            w2_mat = (q1[None, :] * torch.sigmoid(KAPPA_WIN * (WINDOW_HALF + 0.5 - torch.abs(c1_pos[:, None] - c1_pos[None, :])))) * not_self
            mu2 = (w2_mat @ h2) / w2_mat.sum(dim=1).clamp_min(1e-5)
            rel2 = h2 - tourney_alpha * (mu2 - h2.mean())

            with torch.no_grad():
                sh2 = math.log(max(r2_cond, 0.05) / max(1.0 - r2_cond, 0.05)) - float(rel2.mean().item())
            q2 = q1 * torch.sigmoid(rel2 + sh2)
            c2_pos = torch.cumsum(q2, dim=0)
            w3_mat = (q2[None, :] * torch.sigmoid(KAPPA_WIN * (WINDOW_HALF + 0.5 - torch.abs(c2_pos[:, None] - c2_pos[None, :])))) * not_self
            mu3 = (w3_mat @ h3) / w3_mat.sum(dim=1).clamp_min(1e-5)
            rel3 = h3 - tourney_alpha * (mu3 - h3.mean())

            # 精确链式四档对数似然 + 累计边界辅助监督（使每一轮边界与最终四档分档同时校准）
            c1 = torch.sigmoid(rel1)
            c2 = c1 * torch.sigmoid(rel2)
            c3 = c2 * torch.sigmoid(rel3)
            p4 = torch.stack([1.0 - c1, c1 - c2, c2 - c3, c3], dim=1).clamp_min(1e-8)
            nll4 = -torch.log(p4[torch.arange(m, device="cuda"), y_ev])

            eps = 1e-6
            b1 = F.binary_cross_entropy(c1.clamp(eps, 1.0 - eps), (y_ev >= 1).float(), reduction="none")
            b2 = F.binary_cross_entropy(c2.clamp(eps, 1.0 - eps), (y_ev >= 2).float(), reduction="none")
            b3 = F.binary_cross_entropy(c3.clamp(eps, 1.0 - eps), (y_ev >= 3).float(), reduction="none")
            total_loss = total_loss + ((0.5 * nll4 + 0.5 * (b1 + b2 + b3)) * w_ev).sum()

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        s1_np, h2_np, h3_np = [
            t.cpu().numpy().astype(np.float64)
            for t in head(
                torch.from_numpy(j_all).cuda(),
                torch.from_numpy(fl_all).cuda(),
                torch.from_numpy(ae_all).cuda(),
            )
        ]
        veto_diag = {
            "tau_veto": round(float(head.tau_veto.item()), 4),
            "beta_veto2": round(float(F.softplus(head.beta_veto2_raw).item()), 4),
            "beta_veto3": round(float(F.softplus(head.beta_veto3_raw).item()), 4),
            "u_veto": [round(float(v), 4) for v in F.softplus(head.u_veto_raw).cpu().tolist()],
        }

    fit_m = np.isin(event_of, fit_events)
    r1_fit = float((tiers[fit_m] >= 1).mean())
    r2_cond_fit = float((tiers[fit_m & (tiers >= 1)] >= 2).mean())
    sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    def solve_shift(vals: np.ndarray, tgt: float) -> float:
        lo, hi = -5.0, 5.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if float(sig(vals + mid).mean()) < tgt:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    sh1_f = solve_shift(s1_np[fit_m], r1_fit)
    sh2_f = solve_shift(h2_np[fit_m], r2_cond_fit)

    global_probs = probs_from_continuation_logits(s1_np, h2_np, h3_np)
    tourney_probs = apply_continuation_tournament_np(
        s1_np, h2_np, h3_np, event_of, times_sec, tourney_alpha=tourney_alpha, surv_shifts=(sh1_f, sh2_f)
    )
    return global_probs, tourney_probs, veto_diag


def scale_zero_preserving(values: np.ndarray, fit_mask: np.ndarray) -> np.ndarray:
    """对孤立照恒为 0 的同机位残差按拟合折均方根缩放，严保 0 点不漂移、零标签读取。"""
    rms = max(float(np.sqrt(np.mean(values[fit_mask].astype(np.float64) ** 2))), 1e-5)
    return (values.astype(np.float64) / rms).clip(-5.0, 5.0)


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
    parser.add_argument("--db", type=Path, default=PHOTOS_DB)
    parser.add_argument("--dataset", type=Path, default=ANNOTATION_ROOT)
    parser.add_argument("--branch-cache", type=Path, default=None, help="可选复用迭代 4 分支缓存")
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

    # 硬隔离断言：全程仅允许抽取 split == 'train' 的 14 个事件，严禁触碰 val 与 test！
    train_global_idx = np.flatnonzero(split_all == "train")
    if np.any(split_all[train_global_idx] != "train"):
        raise AssertionError("禁止触碰非 train 数据")
    train_fps = [fps_all[g] for g in train_global_idx]
    n_tr = len(train_fps)
    train_events = sorted(
        set(event_all[train_global_idx].tolist()),
        key=lambda ev: hashlib.sha256(("20260926:" + ev).encode()).hexdigest(),
    )
    assert len(train_events) == 14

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
    shapes_tr = shapes_found[order_tr]
    sp_cv_tr = spatial_cv32_found[order_tr]

    times_map = capture_seconds(args.db)
    times_tr = np.array([times_map[fp] for fp in train_fps], dtype=np.float64)

    conn = sqlite3.connect(f"file:{Path(args.db).as_posix()}?mode=ro", uri=True)
    ret_map = dict(conn.execute("SELECT fingerprint, COALESCE(is_retouched, 0) FROM photos").fetchall())
    conn.close()
    retouched_tr = np.array([int(ret_map.get(fp, 0)) for fp in train_fps], dtype=np.int32)

    sim_l, sim_r, sim_cos = similar_edges(segments_of(np.arange(n_tr), seg_tr), dino_tr)
    strata = audit_and_classify_pairs(sim_l, sim_r, sim_cos, tiers_tr, rigid_tr, geom_att_tr)
    win_l, win_r, _ = build_within_segment_window_pairs(seg_tr, times_tr, dino_tr, tiers_tr, window_radius=10)

    args.out.mkdir(parents=True, exist_ok=True)
    stance_features = load_or_compute_stance_features(
        args.out / "stance_transient_train.npz",
        train_fps,
        seg_tr,
        dino_tr,
        order_tr,
        shapes_tr,
        offsets_found,
        patches_mm,
        sp_cv_tr,
        rigid_tr,
        geom_att_tr,
    )

    if not args.iter3_branch_cache.exists():
        raise FileNotFoundError(f"缺少迭代 3 嵌套缓存: {args.iter3_branch_cache}")
    it3_cache = np.load(args.iter3_branch_cache, allow_pickle=False)
    it4_cache = np.load(args.branch_cache, allow_pickle=False) if (args.branch_cache and args.branch_cache.exists()) else None
    it4_cache_out: dict[str, np.ndarray] = {}

    folds = [train_events[fold::3] for fold in range(3)]
    features_tr = {"joint": features["joint"][train_global_idx]}

    methods = (
        "baseline_joint",
        "iter3_ea_clean_global",
        "iter3_ea_clean_prog10",
        "iter4a_asym_global",
        "iter4a_asym_prog10",
        "iter4b_burst_sym_global",
        "iter4b_burst_sym_prog10",
        "iter4c_full_global",
        "iter4c_full_prog10",
    )
    oof_probs = {m: np.zeros((n_tr, 4), dtype=np.float64) for m in methods}
    fold_full_scores = {m: {} for m in methods}

    # 收集独立单分支三折 OOF 预测供纯空间置换检验与细粒度归因
    oof_slot_floor = np.zeros(n_tr, dtype=np.float32)
    oof_slot_aes = np.zeros(n_tr, dtype=np.float32)
    oof_slot_aes_shuf = np.zeros(n_tr, dtype=np.float32)
    oof_burst_floor = np.zeros(n_tr, dtype=np.float32)
    oof_burst_aes = np.zeros(n_tr, dtype=np.float32)
    veto_params_log = []

    for fid, held_events in enumerate(folds):
        fit_events = [e for e in train_events if e not in held_events]
        fit_m = np.isin(event_tr, fit_events)
        held_m = np.isin(event_tr, held_events)
        all_m = np.ones(n_tr, dtype=bool)
        inner_halves = [fit_events[::2], fit_events[1::2]]

        # 0) 复用迭代 3 已严格验证的嵌套 tech_no_tie 与旧对称 slot 分支
        base_all = fit_predict_joint_subset(features_tr, native_cls_tr, tiers_tr, event_tr, fit_events, all_m, use_native_cls=False)
        oof_probs["baseline_joint"][held_m] = base_all[held_m]

        inner_slot_lin = it3_cache[f"f{fid}_inner_slot_lin"]
        inner_slot_full = it3_cache[f"f{fid}_inner_slot_full"]
        inner_tech_nt = it3_cache[f"f{fid}_inner_tech_nt"]
        full_sl_l = it3_cache[f"f{fid}_full_sl_l"]
        full_sl_f = it3_cache[f"f{fid}_full_sl_f"]
        full_t_nt = it3_cache[f"f{fid}_full_t_nt"]

        # 1) 训练或读取迭代 4 的解耦软槽分支 (slot_floor / slot_aes) 与同机位残差分支 (burst_floor / burst_aes)
        if it4_cache is not None:
            in_sl_fl = it4_cache[f"f{fid}_in_sl_fl"]
            in_sl_ae = it4_cache[f"f{fid}_in_sl_ae"]
            in_bu_fl = it4_cache[f"f{fid}_in_bu_fl"]
            in_bu_ae = it4_cache[f"f{fid}_in_bu_ae"]
            out_sl_fl = it4_cache[f"f{fid}_out_sl_fl"]
            out_sl_ae = it4_cache[f"f{fid}_out_sl_ae"]
            out_sl_ae_shuf = it4_cache[f"f{fid}_out_sl_ae_shuf"]
            out_bu_fl = it4_cache[f"f{fid}_out_bu_fl"]
            out_bu_ae = it4_cache[f"f{fid}_out_bu_ae"]
        else:
            in_sl_fl = np.zeros(n_tr, dtype=np.float32)
            in_sl_ae = np.zeros(n_tr, dtype=np.float32)
            in_bu_fl = np.zeros(n_tr, dtype=np.float32)
            in_bu_ae = np.zeros(n_tr, dtype=np.float32)
            for hid, val_half in enumerate(inner_halves):
                sub_fit = [e for e in fit_events if e not in val_half]
                val_hm = np.isin(event_tr, val_half)
                sl_sub = train_decoupled_slot_subset(
                    patches_mm, shapes_found, offsets_found, spatial_cv32_found, global_phys_found,
                    order_tr, sim_l, sim_r, strata["phys_equivalent"], win_l, win_r,
                    tiers_tr, event_tr, sub_fit, seed_base=11000 + 100 * fid + 10 * hid, eval_shuffle=False,
                )
                in_sl_fl[val_hm] = sl_sub["slot_floor"][val_hm]
                in_sl_ae[val_hm] = sl_sub["slot_aes"][val_hm]

                b_fl, b_ae = train_stance_subset(
                    stance_features, sim_l, sim_r, strata["phys_equivalent"], win_l, win_r,
                    tiers_tr, event_tr, sub_fit, seed_base=12000 + 100 * fid + 10 * hid,
                )
                in_bu_fl[val_hm] = b_fl[val_hm]
                in_bu_ae[val_hm] = b_ae[val_hm]

            sl_outer = train_decoupled_slot_subset(
                patches_mm, shapes_found, offsets_found, spatial_cv32_found, global_phys_found,
                order_tr, sim_l, sim_r, strata["phys_equivalent"], win_l, win_r,
                tiers_tr, event_tr, fit_events, seed_base=13000 + 100 * fid, eval_shuffle=True,
            )
            out_sl_fl = sl_outer["slot_floor"]
            out_sl_ae = sl_outer["slot_aes"]
            out_sl_ae_shuf = sl_outer["slot_aes_shuffle_pos"]

            out_bu_fl, out_bu_ae = train_stance_subset(
                stance_features, sim_l, sim_r, strata["phys_equivalent"], win_l, win_r,
                tiers_tr, event_tr, fit_events, seed_base=14000 + 100 * fid,
            )

        it4_cache_out[f"f{fid}_in_sl_fl"] = in_sl_fl
        it4_cache_out[f"f{fid}_in_sl_ae"] = in_sl_ae
        it4_cache_out[f"f{fid}_in_bu_fl"] = in_bu_fl
        it4_cache_out[f"f{fid}_in_bu_ae"] = in_bu_ae
        it4_cache_out[f"f{fid}_out_sl_fl"] = out_sl_fl
        it4_cache_out[f"f{fid}_out_sl_ae"] = out_sl_ae
        it4_cache_out[f"f{fid}_out_sl_ae_shuf"] = out_sl_ae_shuf
        it4_cache_out[f"f{fid}_out_bu_fl"] = out_bu_fl
        it4_cache_out[f"f{fid}_out_bu_ae"] = out_bu_ae

        oof_slot_floor[held_m] = out_sl_fl[held_m]
        oof_slot_aes[held_m] = out_sl_ae[held_m]
        oof_slot_aes_shuf[held_m] = out_sl_ae_shuf[held_m]
        oof_burst_floor[held_m] = out_bu_fl[held_m]
        oof_burst_aes[held_m] = out_bu_ae[held_m]

        # 2) 构建严格样本外的内层特征与外层推断特征
        j_scaled = (features_tr["joint"] / math.sqrt(384.0)).astype(np.float32)

        def mix_in_out_z(in_vec: np.ndarray, out_vec: np.ndarray) -> np.ndarray:
            v = zscore_by_event(out_vec, event_tr)
            v[fit_m] = zscore_by_event(in_vec, event_tr)[fit_m]
            return v.astype(np.float32)

        def mix_in_out_zero_pres(in_vec: np.ndarray, out_vec: np.ndarray) -> np.ndarray:
            v = scale_zero_preserving(out_vec, fit_m)
            v[fit_m] = scale_zero_preserving(in_vec, fit_m)[fit_m]
            return v.astype(np.float32)

        # 对照臂：复现迭代 3 explain_away_clean
        it3_extra = np.stack(
            [
                mix_in_out_z(inner_slot_lin, full_sl_l),
                mix_in_out_z(inner_slot_full, full_sl_f),
                mix_in_out_z(inner_tech_nt, full_t_nt),
            ],
            axis=1,
        )
        it3_g, it3_p = train_explain_away_head(
            np.concatenate([j_scaled, (it3_extra * 0.35).astype(np.float32)], axis=1),
            tiers_tr,
            event_tr,
            times_tr,
            fit_events,
            tourney_alpha=0.45,
        )
        oof_probs["iter3_ea_clean_global"][held_m] = it3_g[held_m]
        oof_probs["iter3_ea_clean_prog10"][held_m] = it3_p[held_m]

        # Arm 1 (iter4a_asym): 仅支柱 1+3（解耦底线 slot_floor + tech_nt 软铰链否决，纯 1–3★ slot_aes 进高星头，不含同机位分支）
        fl_4a = np.stack(
            [
                mix_in_out_z(inner_tech_nt, full_t_nt),
                mix_in_out_z(in_sl_fl, out_sl_fl),
            ],
            axis=1,
        )
        ae_4a = np.stack(
            [
                mix_in_out_z(in_sl_ae, out_sl_ae),
                mix_in_out_z(inner_slot_lin, full_sl_l),
            ],
            axis=1,
        )
        g_4a, p_4a, vdiag_4a = train_asym_explain_away(
            j_scaled, fl_4a, ae_4a, tiers_tr, event_tr, times_tr, fit_events, tourney_alpha=0.45
        )
        oof_probs["iter4a_asym_global"][held_m] = g_4a[held_m]
        oof_probs["iter4a_asym_prog10"][held_m] = p_4a[held_m]

        # Arm 2 (iter4b_burst_sym): 在迭代 3 对称架构上仅加入支柱 2 同机位分支（隔离检验支柱 2）
        bu_pair = np.stack(
            [
                mix_in_out_zero_pres(in_bu_fl, out_bu_fl),
                mix_in_out_zero_pres(in_bu_ae, out_bu_ae),
            ],
            axis=1,
        )
        it4b_extra = np.concatenate([it3_extra, bu_pair], axis=1)
        g_4b, p_4b = train_explain_away_head(
            np.concatenate([j_scaled, (it4b_extra * 0.35).astype(np.float32)], axis=1),
            tiers_tr,
            event_tr,
            times_tr,
            fit_events,
            tourney_alpha=0.45,
        )
        oof_probs["iter4b_burst_sym_global"][held_m] = g_4b[held_m]
        oof_probs["iter4b_burst_sym_prog10"][held_m] = p_4b[held_m]

        # Arm 3 (iter4c_full): 支柱 1+2+3 完整联立
        fl_4c = np.concatenate([fl_4a, bu_pair[:, 0:1]], axis=1)
        ae_4c = np.concatenate([ae_4a, bu_pair[:, 1:2]], axis=1)
        g_4c, p_4c, vdiag_4c = train_asym_explain_away(
            j_scaled, fl_4c, ae_4c, tiers_tr, event_tr, times_tr, fit_events, tourney_alpha=0.45
        )
        oof_probs["iter4c_full_global"][held_m] = g_4c[held_m]
        oof_probs["iter4c_full_prog10"][held_m] = p_4c[held_m]
        veto_params_log.append({"fold": fid, "iter4a": vdiag_4a, "iter4c": vdiag_4c})

        exp_of = lambda p4: (p4 * np.arange(4)[None, :]).sum(axis=1)
        fold_full_scores["baseline_joint"][fid] = exp_of(base_all)
        fold_full_scores["iter3_ea_clean_global"][fid] = exp_of(it3_g)
        fold_full_scores["iter3_ea_clean_prog10"][fid] = exp_of(it3_p)
        fold_full_scores["iter4a_asym_global"][fid] = exp_of(g_4a)
        fold_full_scores["iter4a_asym_prog10"][fid] = exp_of(p_4a)
        fold_full_scores["iter4b_burst_sym_global"][fid] = exp_of(g_4b)
        fold_full_scores["iter4b_burst_sym_prog10"][fid] = exp_of(p_4b)
        fold_full_scores["iter4c_full_global"][fid] = exp_of(g_4c)
        fold_full_scores["iter4c_full_prog10"][fid] = exp_of(p_4c)

        print(f"  finished outer fold {fid + 1}/3 in {time.monotonic() - started:.1f}s (veto_4c={vdiag_4c})", flush=True)

    if it4_cache is None:
        np.savez(args.out / "iter4_branch_cache.npz", **it4_cache_out)
    np.savez(
        args.out / "oof_iter4_probs.npz",
        fingerprints=np.array(train_fps),
        oof_slot_floor=oof_slot_floor,
        oof_slot_aes=oof_slot_aes,
        oof_slot_aes_shuf=oof_slot_aes_shuf,
        oof_burst_floor=oof_burst_floor,
        oof_burst_aes=oof_burst_aes,
        **oof_probs,
    )

    # ==================== 全量多标尺与误差切片审计 ====================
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

    # 浅景深特写切片：全图平均锐度低位 (<35% 分位) 但局部峰值突出 (bokeh_pop > 中位数)
    sharp_mean = rigid_tr[:, 1]
    bokeh_pop = rigid_tr[:, 2] - rigid_tr[:, 1]
    shallow_photo = (sharp_mean < np.percentile(sharp_mean, 35)) & (bokeh_pop > np.median(bokeh_pop))
    shallow_aes_088 = aes_088 & shallow_photo[w_088]

    w_win = np.where(tiers_tr[win_l] > tiers_tr[win_r], win_l, win_r)
    l_win = np.where(tiers_tr[win_l] > tiers_tr[win_r], win_r, win_l)
    ev_win = event_tr[w_win]
    aes_win = tiers_tr[l_win] >= 1

    # 1) 单分支纯空间置换与定位检验
    standalone_branches = {}
    for b_name, b_sc in (
        ("slot_floor", oof_slot_floor),
        ("slot_aes_1to3", oof_slot_aes),
        ("slot_aes_shuffle_pos", oof_slot_aes_shuf),
        ("burst_floor", oof_burst_floor),
        ("burst_aes", oof_burst_aes),
    ):
        standalone_branches[b_name] = {
            "sim088_all": macro_and_ci(score_margin_correct(b_sc, w_088, l_088), ev_088),
            "sim088_aes_1to3": macro_and_ci(score_margin_correct(b_sc, w_088[aes_088], l_088[aes_088]), ev_088[aes_088]),
            "shallow_aes_1to3": macro_and_ci(
                score_margin_correct(b_sc, w_088[shallow_aes_088], l_088[shallow_aes_088]), ev_088[shallow_aes_088]
            ),
            "win_aes_1to3": macro_and_ci(score_margin_correct(b_sc, w_win[aes_win], l_win[aes_win]), ev_win[aes_win]),
            "golden_all": macro_and_ci(score_margin_correct(b_sc, g_win, g_los), g_ev),
            "golden_gap1": macro_and_ci(score_margin_correct(b_sc, g_win[g_gap == 1], g_los[g_gap == 1]), g_ev[g_gap == 1]),
            "golden_gap_ge3": macro_and_ci(
                score_margin_correct(b_sc, g_win[g_gap >= 3], g_los[g_gap >= 3]), g_ev[g_gap >= 3]
            ),
        }
    spatial_falsification = {
        "slot_aes_minus_shuffle_sim1to3": paired_event_diff(
            standalone_branches["slot_aes_1to3"]["sim088_aes_1to3"],
            standalone_branches["slot_aes_shuffle_pos"]["sim088_aes_1to3"],
        ),
        "slot_aes_minus_shuffle_win1to3": paired_event_diff(
            standalone_branches["slot_aes_1to3"]["win_aes_1to3"],
            standalone_branches["slot_aes_shuffle_pos"]["win_aes_1to3"],
        ),
    }

    # 2) 四臂正式候选全面评估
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
        rec4 = {}
        for ev in train_events:
            em = event_tr == ev
            t_ev, pv = tiers_tr[em], p4[em]
            for thr in (1, 2, 3):
                rk = binary_ranking(t_ev >= thr, pv[:, thr:].sum(axis=1))
                ap[thr][ev] = rk["ap"]
                rand[thr].append(rk["random_ap"])
            pred_c = np.argmax(pv, axis=1)
            rec4[ev] = float(np.mean([float((pred_c[t_ev == c] == c).mean()) for c in range(4) if np.any(t_ev == c)]))

        ret_ap_by_ev = {
            ev: binary_ranking(retouched_tr[event_tr == ev] == 1, p_ge3[event_tr == ev])["ap"]
            for ev in retouched_events
        }

        results[m_name] = {
            "ap_ge1": float(np.mean(list(ap[1].values()))),
            "ap_ge2": float(np.mean(list(ap[2].values()))),
            "ap_ge3": float(np.mean(list(ap[3].values()))),
            "random_ap_ge1": float(np.mean(rand[1])),
            "random_ap_ge3": float(np.mean(rand[3])),
            "ap3_gap_closure": float((np.mean(list(ap[3].values())) - np.mean(rand[3])) / (1.0 - np.mean(rand[3]))),
            "ap1_gap_closure": float((np.mean(list(ap[1].values())) - np.mean(rand[1])) / (1.0 - np.mean(rand[1]))),
            "balanced_recall_4tier": float(np.mean(list(rec4.values()))),
            "between_segment_variance_share": between_segment_variance_share(p_ge3, event_tr, seg_tr, train_events),
            "sim088_all": macro_and_ci(score_margin_correct(exp_sc, w_088, l_088), ev_088),
            "sim088_aes_1to3": macro_and_ci(score_margin_correct(exp_sc, w_088[aes_088], l_088[aes_088]), ev_088[aes_088]),
            "shallow_aes_1to3": macro_and_ci(
                score_margin_correct(exp_sc, w_088[shallow_aes_088], l_088[shallow_aes_088]), ev_088[shallow_aes_088]
            ),
            "golden_all": macro_and_ci(score_margin_correct(exp_sc, g_win, g_los), g_ev),
            "golden_gap1": macro_and_ci(score_margin_correct(exp_sc, g_win[g_gap == 1], g_los[g_gap == 1]), g_ev[g_gap == 1]),
            "golden_gap2": macro_and_ci(score_margin_correct(exp_sc, g_win[g_gap == 2], g_los[g_gap == 2]), g_ev[g_gap == 2]),
            "golden_gap_ge3": macro_and_ci(
                score_margin_correct(exp_sc, g_win[g_gap >= 3], g_los[g_gap >= 3]), g_ev[g_gap >= 3]
            ),
            "abs_heldout_dstar_ge2": eval_abs_heldout(
                fold_full_scores[m_name], folds, event_tr, abs_pairs_tr, min_dstar=2
            ),
            "retouched_ap": float(np.mean(list(ret_ap_by_ev.values()))),
            "by_event_ap3": ap[3],
            "by_event_ap1": ap[1],
            "by_event_rec4": rec4,
            "taohong_botanical_ap3": ap[3].get("2026-3-29 桃红柳绿"),
        }

    def diff_pair(cand: str, ref: str) -> dict[str, object]:
        c_r, r_r = results[cand], results[ref]
        return {
            "ap_ge3": paired_event_diff({"by_event": c_r["by_event_ap3"]}, {"by_event": r_r["by_event_ap3"]}),
            "ap_ge1": paired_event_diff({"by_event": c_r["by_event_ap1"]}, {"by_event": r_r["by_event_ap1"]}),
            "rec4": paired_event_diff({"by_event": c_r["by_event_rec4"]}, {"by_event": r_r["by_event_rec4"]}),
            "sim088_all": paired_event_diff(c_r["sim088_all"], r_r["sim088_all"]),
            "sim088_aes_1to3": paired_event_diff(c_r["sim088_aes_1to3"], r_r["sim088_aes_1to3"]),
            "golden_all": paired_event_diff(c_r["golden_all"], r_r["golden_all"]),
            "golden_gap_ge3": paired_event_diff(c_r["golden_gap_ge3"], r_r["golden_gap_ge3"]),
        }

    paired_vs_baseline = {m: diff_pair(m, "baseline_joint") for m in methods[1:]}
    stepwise_attribution = {
        "pillar13_asym_vs_iter3_global": diff_pair("iter4a_asym_global", "iter3_ea_clean_global"),
        "pillar13_asym_vs_iter3_prog10": diff_pair("iter4a_asym_prog10", "iter3_ea_clean_prog10"),
        "pillar2_burst_vs_iter3_global": diff_pair("iter4b_burst_sym_global", "iter3_ea_clean_global"),
        "pillar2_burst_vs_iter4a_global": diff_pair("iter4c_full_global", "iter4a_asym_global"),
        "pillar2_burst_vs_iter4a_prog10": diff_pair("iter4c_full_prog10", "iter4a_asym_prog10"),
        "full_iter4c_vs_iter3_global": diff_pair("iter4c_full_global", "iter3_ea_clean_global"),
        "full_iter4c_vs_iter3_prog10": diff_pair("iter4c_full_prog10", "iter3_ea_clean_prog10"),
    }

    report = {
        "experiment": "iter4_decoupled_and_burst_20261126",
        "scope": "v2 train 14 events 3-fold OOF with nested inner-2-fold event CV; val and test strictly untouched",
        "veto_params": veto_params_log,
        "spatial_falsification": spatial_falsification,
        "standalone_branches": standalone_branches,
        "methods": results,
        "paired_vs_baseline": paired_vs_baseline,
        "stepwise_attribution": stepwise_attribution,
        "provenance": {
            "foundation_identity_sha256": digest(args.foundation / "identity.json"),
            "iter3_branch_cache_sha256": digest(args.iter3_branch_cache),
            "script_sha256": digest(Path(__file__)),
            "elapsed_seconds": round(time.monotonic() - started, 2),
        },
    }
    write_json(args.out / "report.json", report)

    print("\n=== STANDALONE BRANCHES & SPATIAL FALSIFICATION (v2 train OOF) ===", flush=True)
    for b_name, bd in standalone_branches.items():
        print(
            f"  {b_name:22s} | SimAll={bd['sim088_all']['event_macro']:.4f} | Sim1-3={bd['sim088_aes_1to3']['event_macro']:.4f} "
            f"| Shallow1-3={bd['shallow_aes_1to3']['event_macro']:.4f} | Win1-3={bd['win_aes_1to3']['event_macro']:.4f} "
            f"| Golden={bd['golden_all']['event_macro']:.4f} (g1={bd['golden_gap1']['event_macro']:.4f}, g3={bd['golden_gap_ge3']['event_macro']:.4f})",
            flush=True,
        )
    sf1 = spatial_falsification["slot_aes_minus_shuffle_sim1to3"]
    sf2 = spatial_falsification["slot_aes_minus_shuffle_win1to3"]
    print(
        f"  Spatial Falsification (slot_aes - shuffle): Sim1-3={sf1['mean']:+.4f} {sf1['event_bootstrap95']}, "
        f"Win1-3={sf2['mean']:+.4f} {sf2['event_bootstrap95']}",
        flush=True,
    )

    print("\n=== ITERATION 4 CONTROLLED ABLATION SUMMARY (v2 train 14-event OOF) ===", flush=True)
    hdr = (
        f"{'Method':26s} | {'AP>=3':6s} | {'AP>=1':6s} | {'Rec4':6s} | {'SegVar':6s} | {'SimAll':6s} "
        f"| {'Sim1-3':6s} | {'Shal13':6s} | {'Golden':6s} | {'G_gap3':6s} | {'TaoHong':7s} | {'AbsD2':6s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for m_name in methods:
        r = results[m_name]
        print(
            f"{m_name:26s} | {r['ap_ge3']:.4f} | {r['ap_ge1']:.4f} | {r['balanced_recall_4tier']:.4f} "
            f"| {r['between_segment_variance_share']:.4f} | {r['sim088_all']['event_macro']:.4f} "
            f"| {r['sim088_aes_1to3']['event_macro']:.4f} | {r['shallow_aes_1to3']['event_macro']:.4f} "
            f"| {r['golden_all']['event_macro']:.4f} | {r['golden_gap_ge3']['event_macro']:.4f} "
            f"| {r['taohong_botanical_ap3']:.4f} | {r['abs_heldout_dstar_ge2']:.4f}",
            flush=True,
        )

    print("\n=== STEPWISE ATTRIBUTION (95% Event Bootstrap CI) ===", flush=True)
    for k, dv in stepwise_attribution.items():
        d3, dg, ds = dv["ap_ge3"], dv["golden_all"], dv["sim088_all"]
        print(
            f"  {k:32s} | dAP>=3={d3['mean']:+.4f} [{d3['event_bootstrap95'][0]:+.4f},{d3['event_bootstrap95'][1]:+.4f}] "
            f"| dSimAll={ds['mean']:+.4f} [{ds['event_bootstrap95'][0]:+.4f},{ds['event_bootstrap95'][1]:+.4f}] "
            f"| dGolden={dg['mean']:+.4f} [{dg['event_bootstrap95'][0]:+.4f},{dg['event_bootstrap95'][1]:+.4f}]",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
