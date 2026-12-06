"""迭代 6B：原生多视野镜像 CLIP 特征的单变量与融合嵌套 OOF 验证（仅 v2 train 14 事件）。

回答三个问题（外层 3 折 × 内层两半事件互评，val/test 严格不碰）：
1. 单图四档底盘：旧压方无镜像 CLIP 与原生 `clip_center_sym` / `clip_3crop_sym` / `clip_3crop_plus_pad`
   的直接对比，以及 `baseline_joint` / `joint_native_clip3` / `joint_full_native` 的联合对比；
2. 100% 同段去物理平局均衡对训练的低容量光影/氛围评分器 `clip_seg_aes`（Linear(768,1,bias=False)，
   AdamW lr=1e-3 wd=1.0，800 步 × 256 对，2/3 种子均值），检验其能否剥离 CLIP 的段间记景点偏置；
3. 联立 `iter4_1_v2bal` + ExplainAway：原融合与迭代 6A 选出表现最好的对等样本外融合各跑一版，
   并各自再叠加 `clip_seg_aes` 分支。

输出完整面板、逐事件 AP>=3 与相对 `baseline_joint`、`iter3_ea_clean_prog10`、`iter4_1_v2bal_prog10`
的 `paired_event_diff`（95% CI），保存 `iter6b_branch_cache.npz` 与 `report.json`。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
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
from photodb_paths import ANNOTATION_ROOT, CACHE_ROOT, PHOTOS_DB, TRAIN_PIPELINE_ROOT  # noqa: E402
from evaluation_protocol import digest, write_json
from golden_label_check import pair_rows, read_groups
from iter1_tech_factor import macro_and_ci, paired_event_diff, score_margin_correct
from iter2_partition_comp import BalancedSegmentSampler, between_segment_variance_share
from iter3_tournament_and_fusion import (
    apply_combiner,
    apply_progressive_tournament_np,
    calibrate_survival_shifts,
    cum_logits_from_probs,
    fit_calibrated_combiner,
    zscore_by_event,
)
from iter6a_oos_fusion import (
    REFERENCE_WD,
    TOURNEY_ALPHA,
    WD_GRID,
    evaluate_methods,
    fit_four_tier,
    fold_scalar_branches,
    load_train_context,
    select_lowdim_wd,
    train_explain_away_cum,
)

EQ_ARMS = ("oos_sym6", "oos_sym9_dc", "decoupled_wd", "oos_combiner")


def mix_z(in_values: np.ndarray, out_values: np.ndarray, event_of: np.ndarray, fit_m: np.ndarray) -> np.ndarray:
    """按迭代 3/4.1 口径把内层样本外与外层全拟合分支拼成逐事件 z 分数。"""
    values = zscore_by_event(out_values, event_of)
    values[fit_m] = zscore_by_event(in_values, event_of)[fit_m]
    return values.astype(np.float32)


def nested_probs_with_full(
    feature_blocks: dict[str, np.ndarray],
    tiers: np.ndarray,
    event_of: np.ndarray,
    fit_events: list[str],
    inner_halves: list[list[str]],
    held_events: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """两半事件互评 OOF 概率 + 同折全 fit_events 拟合的全集期望档分（供双留出 abs_pairs）。"""
    held_m = np.isin(event_of, held_events)
    all_m = np.ones(len(tiers), dtype=bool)
    oof: dict[str, np.ndarray] = {}
    full_scores: dict[str, np.ndarray] = {}
    for name, feature in feature_blocks.items():
        # L-BFGS 的 float64 目标在高维特征上必须走 float64 BLAS 快路径，float32 输入会每次迭代隐式升格
        feature = np.asarray(feature, dtype=np.float64)
        probs4 = np.zeros((len(tiers), 4), dtype=np.float64)
        for val_half in inner_halves:
            sub_fit = [e for e in fit_events if e not in val_half]
            val_hm = np.isin(event_of, val_half)
            probs4[val_hm] = fit_four_tier(feature, tiers, event_of, sub_fit, val_hm)
        full_probs = fit_four_tier(feature, tiers, event_of, fit_events, all_m)
        probs4[held_m] = full_probs[held_m]
        if not np.isfinite(probs4).all():
            raise ValueError(f"{name} 的样本外概率含非有限值")
        oof[name] = probs4
        full_scores[name] = (full_probs * np.arange(4)[None, :]).sum(axis=1)
    return oof, full_scores


def train_segment_aes(
    feature: np.ndarray,
    sampler: BalancedSegmentSampler,
    n_seeds: int,
    seed_base: int,
    steps: int = 800,
    batch: int = 256,
) -> np.ndarray:
    """在同段均衡对上训练强 L2 正则低容量线性评分器（多种子均值，返回全 train 打分）。"""
    values = torch.from_numpy(np.ascontiguousarray(feature.astype(np.float32))).cuda()
    preds = np.zeros((n_seeds, len(feature)), dtype=np.float32)
    for seed_index in range(n_seeds):
        torch.manual_seed(seed_base + 31 * seed_index)
        rng = np.random.default_rng(seed_base + 31 * seed_index)
        net = nn.Linear(values.shape[1], 1, bias=False).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1.0)
        net.train()
        for _ in range(steps):
            pos_idx, neg_idx = sampler.draw(rng, batch)
            batch_idx = torch.as_tensor(
                np.concatenate([pos_idx, neg_idx]), device="cuda", dtype=torch.long
            )
            scores = net(values[batch_idx]).squeeze(1)
            loss = F.softplus(-(scores[: len(pos_idx)] - scores[len(pos_idx) :])).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            preds[seed_index] = net(values).squeeze(1).cpu().numpy()
    return preds.mean(axis=0)


def pair_rulers(ctx: dict, dataset: Path) -> dict:
    """构造 sim088 / shallow / golden 三把破窗标尺的逐对索引。"""
    tiers_tr, event_tr = ctx["tiers_tr"], ctx["event_tr"]
    sim_l, sim_r, rigid_tr = ctx["sim_l"], ctx["sim_r"], ctx["rigid_tr"]
    pos_of_fp = {fp: idx for idx, fp in enumerate(ctx["train_fps"])}
    golden_rows = pair_rows(read_groups(dataset), pos_of_fp, event_tr, set(ctx["train_events"]))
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
    return {
        "w_088": w_088,
        "l_088": l_088,
        "ev_088": ev_088,
        "aes_088": aes_088,
        "shallow_aes_088": shallow_aes_088,
        "g_win": np.array([r["winner"] for r in golden_rows], dtype=np.int64),
        "g_los": np.array([r["loser"] for r in golden_rows], dtype=np.int64),
        "g_gap": np.array([r["gap"] for r in golden_rows], dtype=np.int64),
        "g_ev": np.array([r["event"] for r in golden_rows]),
    }


def branch_metrics(scores: np.ndarray, rulers: dict) -> dict:
    """在三条破窗标尺上评价单调打分（胜者分高记 1）。"""
    return {
        "sim088_all": macro_and_ci(
            score_margin_correct(scores, rulers["w_088"], rulers["l_088"]), rulers["ev_088"]
        ),
        "sim088_aes_1to3": macro_and_ci(
            score_margin_correct(
                scores, rulers["w_088"][rulers["aes_088"]], rulers["l_088"][rulers["aes_088"]]
            ),
            rulers["ev_088"][rulers["aes_088"]],
        ),
        "shallow_aes_1to3": macro_and_ci(
            score_margin_correct(
                scores,
                rulers["w_088"][rulers["shallow_aes_088"]],
                rulers["l_088"][rulers["shallow_aes_088"]],
            ),
            rulers["ev_088"][rulers["shallow_aes_088"]],
        ),
        "golden_all": macro_and_ci(
            score_margin_correct(scores, rulers["g_win"], rulers["g_los"]), rulers["g_ev"]
        ),
        "golden_gap_ge3": macro_and_ci(
            score_margin_correct(
                scores, rulers["g_win"][rulers["g_gap"] >= 3], rulers["g_los"][rulers["g_gap"] >= 3]
            ),
            rulers["g_ev"][rulers["g_gap"] >= 3],
        ),
    }


def main() -> int:
    """执行原生镜像 CLIP 单变量、同段光影评分器与融合嵌套互评。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--foundation", type=Path, default=CACHE_ROOT / "native-foundation-v1-train-20261125"
    )
    parser.add_argument(
        "--native-clip",
        type=Path,
        default=CACHE_ROOT / "native-clip-vitl14-v1-train-20261127",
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
    parser.add_argument(
        "--iter6a-dir",
        type=Path,
        default=TRAIN_PIPELINE_ROOT / "iter6a_oos_fusion_20261127",
    )
    parser.add_argument("--db", type=Path, default=PHOTOS_DB)
    parser.add_argument("--dataset", type=Path, default=ANNOTATION_ROOT)
    parser.add_argument(
        "--out",
        type=Path,
        default=TRAIN_PIPELINE_ROOT / "iter6b_native_clip_20261127",
    )
    args = parser.parse_args()

    started = time.monotonic()
    threadpool_limits(2)
    ctx = load_train_context(args)
    n_tr = ctx["n_tr"]
    tiers_tr, event_tr, times_tr = ctx["tiers_tr"], ctx["event_tr"], ctx["times_tr"]
    folds = ctx["folds"]
    dino_unit = ctx["features"]["dino"] / math.sqrt(384.0)
    old_clip_unit = ctx["features"]["clip"] / math.sqrt(768.0)

    native_complete = json.loads((args.native_clip / "complete.json").read_text(encoding="utf-8"))
    if native_complete["completed"] != native_complete["requested"] or native_complete["requested"] != n_tr:
        raise ValueError("原生 CLIP 缓存完成闸或张数不合法")
    native_fps = json.loads((args.native_clip / "fingerprints.json").read_text(encoding="utf-8"))
    if len(native_fps) != n_tr or len(set(native_fps)) != n_tr:
        raise ValueError("原生 CLIP 指纹清单不完整")
    native_row_of = {fp: idx for idx, fp in enumerate(native_fps)}
    if set(native_row_of) != set(ctx["train_fps"]):
        raise ValueError("原生 CLIP 指纹集合与 v2 train 清单不一致")
    # 缓存按 native-foundation 指纹顺序落盘，这里重排到 v2 train 上下文顺序
    order_native = np.array([native_row_of[fp] for fp in ctx["train_fps"]], dtype=np.int64)
    clip_center = np.load(args.native_clip / "clip_center_sym.f32.npy")[order_native]
    clip_3crop = np.load(args.native_clip / "clip_3crop_sym.f32.npy")[order_native]
    clip_pad = np.load(args.native_clip / "clip_pad_sym.f32.npy")[order_native]
    for name, array in (("center", clip_center), ("3crop", clip_3crop), ("pad", clip_pad)):
        if array.shape != (n_tr, 768) or not np.isfinite(array).all():
            raise ValueError(f"原生 CLIP {name} 特征形状或有限性错误")
        if not np.allclose(np.linalg.norm(array, axis=1), 1.0, atol=1e-4):
            raise ValueError(f"原生 CLIP {name} 特征不是逐张 L2 归一化")

    single_blocks = {
        "old_clip_only": old_clip_unit * math.sqrt(768.0),
        "native_clip_center_sym": clip_center * math.sqrt(768.0),
        "native_clip_3crop_sym": clip_3crop * math.sqrt(768.0),
        "native_clip_3crop_plus_pad": np.concatenate([clip_3crop, clip_pad], axis=1)
        * math.sqrt(768.0)
        / math.sqrt(2.0),
        "baseline_joint": ctx["features"]["joint"],
        "joint_native_clip3": np.concatenate([dino_unit * math.sqrt(384.0), clip_3crop * math.sqrt(768.0)], axis=1)
        / math.sqrt(2.0),
        "joint_full_native": np.concatenate(
            [dino_unit * math.sqrt(384.0), clip_3crop * math.sqrt(768.0), clip_pad * math.sqrt(768.0)], axis=1
        )
        / math.sqrt(3.0),
    }
    j_native = single_blocks["joint_native_clip3"]
    j_native_scaled = (j_native / math.sqrt(384.0)).astype(np.float32)

    it3_cache = np.load(args.iter3_branch_cache, allow_pickle=False)
    it4_cache = np.load(args.iter4_dir / "v2bal_branch_cache.npz", allow_pickle=False)
    cached_oof = np.load(args.iter4_dir / "oof_iter4_1_probs.npz", allow_pickle=False)
    if [str(v) for v in cached_oof["fingerprints"].tolist()] != ctx["train_fps"]:
        raise ValueError("迭代 4.1 OOF 指纹顺序与当前 train 清单不一致")

    eq_report = json.loads((args.iter6a_dir / "report.json").read_text(encoding="utf-8"))
    eq_scores = {arm: eq_report["methods"][f"{arm}_prog10"]["ap_ge3"] for arm in EQ_ARMS}
    best_arm = max(EQ_ARMS, key=lambda arm: eq_scores[arm])
    print(f"Equal-footing recipe selected from iter6a: {best_arm} (prog10 AP>=3={eq_scores[best_arm]:.4f})", flush=True)

    single_methods = tuple(single_blocks)
    reference_methods = (
        "iter3_ea_clean_global",
        "iter3_ea_clean_prog10",
        "iter4_1_v2bal_global",
        "iter4_1_v2bal_prog10",
    )
    fusion_methods = (
        "iter6b_natclip_v2bal_global",
        "iter6b_natclip_v2bal_prog10",
        "iter6b_natclip_segaes_v2bal_global",
        "iter6b_natclip_segaes_v2bal_prog10",
        "iter6b_natclip_eo_global",
        "iter6b_natclip_eo_prog10",
        "iter6b_natclip_segaes_eo_global",
        "iter6b_natclip_segaes_eo_prog10",
    )
    methods = single_methods + reference_methods + fusion_methods
    oof_probs = {name: np.zeros((n_tr, 4), dtype=np.float64) for name in methods}
    fold_full_scores: dict[str, dict[int, np.ndarray]] = {name: {} for name in methods}
    branch_cache: dict[str, np.ndarray] = {}
    repro_errors: dict[str, float] = {}
    selection_log: dict[str, dict] = {}

    exp_of = lambda p4: (p4 * np.arange(4)[None, :]).sum(axis=1)

    for fid, held_events in enumerate(folds):
        fit_events = [e for e in ctx["train_events"] if e not in held_events]
        fit_m = np.isin(event_tr, fit_events)
        held_m = np.isin(event_tr, held_events)
        inner_halves = [fit_events[::2], fit_events[1::2]]
        print(f"[fold {fid}] fit_events={len(fit_events)} held_events={len(held_events)}", flush=True)

        # 1) 单图四档底盘与原生联合特征的严格样本外概率
        modal_probs, modal_full = nested_probs_with_full(
            single_blocks, tiers_tr, event_tr, fit_events, inner_halves, held_events
        )
        for name, probs4 in modal_probs.items():
            oof_probs[name][held_m] = probs4[held_m]
            fold_full_scores[name][fid] = modal_full[name]
            branch_cache[f"f{fid}_probs_{name}"] = probs4.astype(np.float32)
        logits = {name: np.stack(cum_logits_from_probs(probs4), axis=1) for name, probs4 in modal_probs.items()}
        for name, values in logits.items():
            branch_cache[f"f{fid}_L_{name}"] = values

        # 2) 复现迭代 4.1 两条 ExplainAway 参照臂（同时提供同折全预测供双留出评估）
        repro_errors[f"baseline_joint_f{fid}"] = float(
            np.abs(modal_probs["baseline_joint"][held_m] - cached_oof["baseline_joint"][held_m]).max()
        )
        scalars = fold_scalar_branches(fid, it3_cache, it4_cache, event_tr, fit_m)
        b_lin, b_v2bal, b_tnt = scalars["b_lin"], scalars["b_v2bal"], scalars["b_tnt"]
        ref_predictions = {}
        for prefix, cols in (
            ("iter3_ea_clean", [b_lin, scalars["b_ful_old"], b_tnt]),
            ("iter4_1_v2bal", [b_lin, b_v2bal, b_tnt]),
        ):
            pg, pp = train_explain_away_cum(
                np.concatenate([ctx["features"]["joint"] / math.sqrt(384.0), np.stack(cols, axis=1) * 0.35], axis=1).astype(np.float32),
                tiers_tr,
                event_tr,
                times_tr,
                fit_events,
            )
            ref_predictions[f"{prefix}_global"] = pg
            ref_predictions[f"{prefix}_prog10"] = pp
        for name, probs4 in ref_predictions.items():
            oof_probs[name][held_m] = probs4[held_m]
            fold_full_scores[name][fid] = exp_of(probs4)
            repro_errors[f"{name}_f{fid}"] = float(np.abs(probs4[held_m] - cached_oof[name][held_m]).max())

        # 3) 100% 同段光影/氛围评分器 clip_seg_aes
        in_segaes = np.zeros(n_tr, dtype=np.float32)
        for hid, val_half in enumerate(inner_halves):
            sub_fit = [e for e in fit_events if e not in val_half]
            val_hm = np.isin(event_tr, val_half)
            sampler = BalancedSegmentSampler(
                ctx["sim_l"],
                ctx["sim_r"],
                ctx["strata"]["phys_equivalent"],
                ctx["win_l"],
                ctx["win_r"],
                tiers_tr,
                event_tr,
                sub_fit,
            )
            pred = train_segment_aes(
                clip_3crop, sampler, n_seeds=2, seed_base=31000 + 100 * fid + 10 * hid
            )
            in_segaes[val_hm] = pred[val_hm]
        sampler = BalancedSegmentSampler(
            ctx["sim_l"],
            ctx["sim_r"],
            ctx["strata"]["phys_equivalent"],
            ctx["win_l"],
            ctx["win_r"],
            tiers_tr,
            event_tr,
            fit_events,
        )
        out_segaes = train_segment_aes(clip_3crop, sampler, n_seeds=3, seed_base=32000 + 100 * fid)
        b_segaes = mix_z(in_segaes, out_segaes, event_tr, fit_m)
        branch_cache[f"f{fid}_in_segaes"] = in_segaes
        branch_cache[f"f{fid}_out_segaes"] = out_segaes
        branch_cache[f"f{fid}_b_segaes"] = b_segaes
        held_segaes = out_segaes[held_m].copy()

        # 4) 联立 iter4_1_v2bal + ExplainAway：原融合 vs 迭代 6A 最优对等融合，各 ± seg_aes
        # 对等融合的低维 wd 每折只选一次（用不含 seg_aes 的标量列），两条臂共用同一正则以隔离 seg_aes 单变量
        eo_wd: float | None = None
        if best_arm in ("oos_sym6", "oos_sym9_dc"):
            scalar_base = np.stack([b_lin, b_v2bal, b_tnt], axis=1).astype(np.float32)
            if best_arm == "oos_sym6":
                x_wd = np.concatenate([logits["joint_native_clip3"], scalar_base], axis=1)
            else:
                x_wd = np.concatenate(
                    [logits["dino"], logits["native_clip_3crop_sym"], scalar_base], axis=1
                )
            eo_wd, record = select_lowdim_wd(
                x_wd.astype(np.float32), tiers_tr, event_tr, times_tr, fit_events, inner_halves, WD_GRID
            )
            selection_log[f"f{fid}_eo"] = {"selected_wd": eo_wd, **record}

        for with_segaes in (False, True):
            cols = [b_lin, b_v2bal, b_segaes, b_tnt] if with_segaes else [b_lin, b_v2bal, b_tnt]
            scalar_matrix = np.stack(cols, axis=1).astype(np.float32)
            suffix = "segaes_v2bal" if with_segaes else "v2bal"

            x_orig = np.concatenate([j_native_scaled, scalar_matrix * 0.35], axis=1).astype(np.float32)
            pg, pp = train_explain_away_cum(x_orig, tiers_tr, event_tr, times_tr, fit_events)
            oof_probs[f"iter6b_natclip_{suffix}_global"][held_m] = pg[held_m]
            oof_probs[f"iter6b_natclip_{suffix}_prog10"][held_m] = pp[held_m]
            fold_full_scores[f"iter6b_natclip_{suffix}_global"][fid] = exp_of(pg)
            fold_full_scores[f"iter6b_natclip_{suffix}_prog10"][fid] = exp_of(pp)

            eq_suffix = "segaes_eo" if with_segaes else "eo"
            if best_arm == "oos_combiner":
                comb_params = fit_calibrated_combiner(
                    modal_probs["joint_native_clip3"], scalar_matrix, tiers_tr, event_tr, fit_events
                )
                comb_all = apply_combiner(modal_probs["joint_native_clip3"], scalar_matrix, comb_params)
                sh1, sh2 = calibrate_survival_shifts(comb_all, tiers_tr, fit_m)
                comb_prog = apply_progressive_tournament_np(
                    comb_all,
                    event_tr,
                    times_tr,
                    (TOURNEY_ALPHA, TOURNEY_ALPHA, TOURNEY_ALPHA),
                    (sh1, sh2),
                    progressive=True,
                )
                pg, pp = comb_all, comb_prog
                branch_cache[f"f{fid}_combiner_params_{eq_suffix}"] = comb_params.astype(np.float32)
            elif best_arm == "decoupled_wd":
                x_dec = np.concatenate([j_native_scaled, scalar_matrix], axis=1).astype(np.float32)
                pg, pp = train_explain_away_cum(
                    x_dec,
                    tiers_tr,
                    event_tr,
                    times_tr,
                    fit_events,
                    weight_decay=REFERENCE_WD,
                    split_dim=1152,
                    weight_decay_low=0.15,
                )
            else:
                if best_arm == "oos_sym6":
                    x_low = np.concatenate([logits["joint_native_clip3"], scalar_matrix], axis=1).astype(np.float32)
                elif best_arm == "oos_sym9_dc":
                    x_low = np.concatenate(
                        [logits["dino"], logits["native_clip_3crop_sym"], scalar_matrix], axis=1
                    ).astype(np.float32)
                else:
                    raise ValueError(f"未知对等融合臂: {best_arm}")
                if eo_wd is None:
                    raise ValueError("对等融合低维头缺少本折 wd")
                pg, pp = train_explain_away_cum(
                    x_low, tiers_tr, event_tr, times_tr, fit_events, weight_decay=eo_wd
                )
            oof_probs[f"iter6b_natclip_{eq_suffix}_global"][held_m] = pg[held_m]
            oof_probs[f"iter6b_natclip_{eq_suffix}_prog10"][held_m] = pp[held_m]
            fold_full_scores[f"iter6b_natclip_{eq_suffix}_global"][fid] = exp_of(pg)
            fold_full_scores[f"iter6b_natclip_{eq_suffix}_prog10"][fid] = exp_of(pp)

        branch_cache[f"f{fid}_held_segaes"] = held_segaes
        print(f"  fold {fid} done at {time.monotonic() - started:.1f}s", flush=True)

    bad = {name: err for name, err in repro_errors.items() if err >= 1e-6}
    print("\n=== REPRODUCTION GATE (max abs error vs iter4.1 OOF) ===", flush=True)
    print(f"  max over all reference arms/folds: {max(repro_errors.values()):.3e}", flush=True)
    if bad:
        raise AssertionError(f"复现闸失败: {bad}")

    # 5) 单图底盘与三把破窗标尺
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "iter6b_branch_cache.npz", **branch_cache, fingerprints=np.array(ctx["train_fps"]))
    np.savez(args.out / "oof_iter6b_probs.npz", fingerprints=np.array(ctx["train_fps"]), **oof_probs)

    results = evaluate_methods(oof_probs, fold_full_scores, ctx, args)

    rulers = pair_rulers(ctx, args.dataset)
    single_cmp = {}
    for name in single_methods:
        p4 = oof_probs[name]
        single_cmp[name] = {
            "ap_ge1": results[name]["ap_ge1"],
            "ap_ge2": results[name]["ap_ge2"],
            "ap_ge3": results[name]["ap_ge3"],
            "balanced_recall_4tier": results[name]["balanced_recall_4tier"],
            "between_segment_variance_share": results[name]["between_segment_variance_share"],
            "sim088_aes_1to3": results[name]["sim088_aes_1to3"]["event_macro"],
            "golden_all": results[name]["golden_all"]["event_macro"],
        }
    single_paired = {
        name: {
            "vs_baseline_joint_ap3": paired_event_diff(
                {"by_event": results[name]["by_event_ap3"]},
                {"by_event": results["baseline_joint"]["by_event_ap3"]},
            ),
            "vs_old_clip_only_ap3": paired_event_diff(
                {"by_event": results[name]["by_event_ap3"]},
                {"by_event": results["old_clip_only"]["by_event_ap3"]},
            ),
        }
        for name in single_methods
        if name != "baseline_joint"
    }

    seg_scores = np.zeros(n_tr, dtype=np.float32)
    for fid, held_events in enumerate(folds):
        held_m = np.isin(event_tr, held_events)
        seg_scores[held_m] = branch_cache[f"f{fid}_held_segaes"]
    seg_panel = branch_metrics(seg_scores, rulers)
    single_clip_panel = branch_metrics(
        (oof_probs["native_clip_3crop_sym"] * np.arange(4)[None, :]).sum(axis=1), rulers
    )
    seg_vs_single = {
        key: paired_event_diff(seg_panel[key], single_clip_panel[key])
        for key in ("sim088_aes_1to3", "golden_all", "sim088_all", "shallow_aes_1to3")
    }
    seg_report = {
        "metrics": seg_panel,
        "single_head_native_clip_3crop_sym": single_clip_panel,
        "paired_vs_single_head": seg_vs_single,
        "between_segment_variance_share": between_segment_variance_share(
            seg_scores, event_tr, ctx["seg_tr"], ctx["train_events"]
        ),
        "single_head_between_segment_variance_share": results["native_clip_3crop_sym"][
            "between_segment_variance_share"
        ],
        "spec": "BalancedSegmentSampler; Linear(768,1,bias=False); AdamW lr=1e-3 wd=1.0; 800 steps x 256 pairs; 2/3 seeds",
    }

    refs = ("baseline_joint", "iter3_ea_clean_prog10", "iter4_1_v2bal_prog10")
    paired_vs = {}
    for name in fusion_methods:
        paired_vs[name] = {
            f"vs_{ref}": {
                "ap_ge3": paired_event_diff(
                    {"by_event": results[name]["by_event_ap3"]}, {"by_event": results[ref]["by_event_ap3"]}
                ),
                "sim088_aes_1to3": paired_event_diff(results[name]["sim088_aes_1to3"], results[ref]["sim088_aes_1to3"]),
                "golden_all": paired_event_diff(results[name]["golden_all"], results[ref]["golden_all"]),
            }
            for ref in refs
        }

    write_json(
        args.out / "report.json",
        {
            "experiment": "iter6b_native_clip_20261127",
            "scope": "v2 train 14 events 3-fold OOF with inner-2-fold event CV; val/test strictly untouched",
            "native_clip_identity_sha256": digest(args.native_clip / "identity.json"),
            "equal_footing_recipe": {"selected": best_arm, "iter6a_prog10_ap3": eq_scores},
            "reproduction_gate": {"max_abs_error": repro_errors, "threshold": 1e-6},
            "single_image_comparison": single_cmp,
            "single_image_paired": single_paired,
            "clip_seg_aes": seg_report,
            "methods": results,
            "fusion_paired_vs_references": paired_vs,
            "wd_selection": selection_log,
            "provenance": {
                "iter4_oof_sha256": digest(args.iter4_dir / "oof_iter4_1_probs.npz"),
                "iter6a_report_sha256": digest(args.iter6a_dir / "report.json"),
                "script_sha256": digest(Path(__file__)),
                "elapsed_seconds": round(time.monotonic() - started, 2),
            },
        },
    )

    print("\n=== SINGLE-IMAGE FOUR-TIER BACKBONE (v2 train 14-event OOF) ===", flush=True)
    for name, row in single_cmp.items():
        print(
            f"  {name:28s} AP>=3={row['ap_ge3']:.4f} AP>=1={row['ap_ge1']:.4f} Rec4={row['balanced_recall_4tier']:.4f} "
            f"Sim1-3={row['sim088_aes_1to3']:.4f} Golden={row['golden_all']:.4f}",
            flush=True,
        )
    print("\n=== CLIP SEGMENT AES vs SINGLE-IMAGE CLIP HEAD ===", flush=True)
    print(
        f"  seg_aes      Sim1-3={seg_panel['sim088_aes_1to3']['event_macro']:.4f} "
        f"Golden={seg_panel['golden_all']['event_macro']:.4f} "
        f"SegVar={seg_report['between_segment_variance_share']:.4f}",
        flush=True,
    )
    print(
        f"  single_head  Sim1-3={single_clip_panel['sim088_aes_1to3']['event_macro']:.4f} "
        f"Golden={single_clip_panel['golden_all']['event_macro']:.4f} "
        f"SegVar={seg_report['single_head_between_segment_variance_share']:.4f}",
        flush=True,
    )
    for key, dv in seg_vs_single.items():
        print(f"  seg_aes - single_head {key:18s}: {dv['mean']:+.4f} {dv['event_bootstrap95']}", flush=True)

    print("\n=== ITERATION 6B FUSION SUMMARY ===", flush=True)
    hdr = f"{'Method':34s} | {'AP>=3':6s} | {'AP>=1':6s} | {'Rec4':6s} | {'Sim1-3':6s} | {'Golden':6s} | {'P3_g3':6s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for name in fusion_methods:
        r = results[name]
        print(
            f"{name:34s} | {r['ap_ge3']:.4f} | {r['ap_ge1']:.4f} | {r['balanced_recall_4tier']:.4f} "
            f"| {r['sim088_aes_1to3']['event_macro']:.4f} | {r['golden_all']['event_macro']:.4f} "
            f"| {r['golden_p3_gap_ge3']['event_macro']:.4f}",
            flush=True,
        )
    for name in fusion_methods:
        dv = paired_vs[name]["vs_iter4_1_v2bal_prog10"]["ap_ge3"]
        print(f"  {name:34s} vs iter4.1: {dv['mean']:+.4f} {dv['event_bootstrap95']} ({dv['positive_events']}/14)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
