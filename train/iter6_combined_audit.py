"""迭代 6 正交组合审计：零重训消费已保存分支缓存的严格样本外融合对照（仅 v2 train 14 事件）。

不重训任何局部头，只读取 `iter3`、`iter4.1`、`iter6b`、`iter6c` 已落盘的严格样本外分支缓存与紧凑全局
特征，在外层 3 折 × 内层两半事件互评（`threadpool_limits(2)`，`allow_tf32=False` 纯 fp32）下检验四组
正交信号组合能否突破预登记开 `val` 硬门槛：

- 参照复现：`baseline_joint`、`iter3_ea_clean_{global,prog10}`、`iter4_1_v2bal_{global,prog10}`，
  与 `oof_iter4_1_probs.npz` 逐位复现（最大误差 < `1e-6`）；
- 单图四档头对照：`joint_full_native`（ViT-S CLS + 三视野/补边镜像 CLIP，复验 6B 的 `0.2091`）、
  `joint_vitl_full_native`（1024 维镜像对称 ViT-L CLS + 三视野/补边镜像 CLIP）；
- 四组正交 `ExplainAway` 候选，每组各测原融合（`ext*0.35`，`wd=3.6`）与解耦正则
  （`split_dim=D_global`，高维 `wd=3.6`、低维 `wd=0.15`）两版，各输出 `global` 与 `prog10`：
  `c1` 旧全局底盘 + `b_segaes`、`c2` 全画幅原生 CLIP 底盘 + `b_segaes`、
  `c3` 旧全局底盘 + ViT-S/ViT-L 三支等权系综、`c4` 全画幅原生 CLIP + ViT-L 底盘 + 全部系综。

所有分支缓存的指纹顺序先对齐到 `ctx["train_fps"]`；`val` 与 `test` 全程不读。额外按统一协议输出各方法
整场固定预算 `@12.5% / @25% / @50%` 的 `≥3★` 精度与召回事件宏平均。
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import psutil
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "audit"))
sys.path.insert(0, str(ROOT))
from photodb_paths import ANNOTATION_ROOT, CACHE_ROOT, PHOTOS_DB, TRAIN_PIPELINE_ROOT  # noqa: E402
from evaluation_protocol import budget_metrics, digest, write_json
from iter6a_oos_fusion import (
    REFERENCE_WD,
    evaluate_methods,
    fold_scalar_branches,
    load_train_context,
    paired_event_diff,
    train_explain_away_cum,
)
from iter6b_native_clip import nested_probs_with_full
from iter3_tournament_and_fusion import fit_predict_joint_subset, zscore_by_event
from split_eval import summarize_budget

AP3_UPGRADE_THRESHOLD = 0.235
ITER3_AP3 = 0.2265
ITER41_AP3 = 0.2244
REFERENCES = ("baseline_joint", "iter3_ea_clean_prog10", "iter4_1_v2bal_prog10")
GATE_REFERENCES = ("iter3_ea_clean_prog10", "iter4_1_v2bal_prog10")
PAIRED_PANELS = ("sim088_aes_1to3", "shallow_aes_1to3", "golden_all")


def mix_z(in_values: np.ndarray, out_values: np.ndarray, event_of: np.ndarray, fit_m: np.ndarray) -> np.ndarray:
    """按迭代 3/4.1 口径把内层样本外与外层全拟合分支拼成逐事件 z 分数。"""
    values = zscore_by_event(out_values, event_of)
    values[fit_m] = zscore_by_event(in_values, event_of)[fit_m]
    return values.astype(np.float32)


def reorder_by_fingerprints(
    values: np.ndarray, cached_fps: list[str], train_fps: list[str], name: str
) -> np.ndarray:
    """把按缓存指纹顺序落盘的逐行特征重排到 `ctx["train_fps"]` 顺序并校验覆盖。"""
    if len(cached_fps) != len(set(cached_fps)):
        raise ValueError(f"{name} 指纹清单存在重复")
    row_of = {fp: idx for idx, fp in enumerate(cached_fps)}
    if set(row_of) != set(train_fps):
        raise ValueError(f"{name} 指纹集合与 v2 train 清单不一致")
    order = np.array([row_of[fp] for fp in train_fps], dtype=np.int64)
    out = np.ascontiguousarray(values[order])
    if out.shape[0] != len(train_fps) or not np.isfinite(out).all():
        raise ValueError(f"{name} 重排后形状或有限性错误: {out.shape}")
    return out


def load_feature_file(path: Path, train_fps: list[str], name: str) -> np.ndarray:
    """读取带 `fingerprints.json` 的二维特征缓存并重排到训练上下文顺序。"""
    values = np.load(path, allow_pickle=False)
    cached_fps = json.loads((path.parent / "fingerprints.json").read_text(encoding="utf-8"))
    if values.ndim != 2:
        raise ValueError(f"{name} 不是二维特征: {values.shape}")
    return reorder_by_fingerprints(values.astype(np.float32), cached_fps, train_fps, name)


def unit_block(values: np.ndarray, block_norm: float) -> np.ndarray:
    """逐行单位化后放大到指定块范数，供不同维度骨干在联合底盘里等尺度拼接。"""
    norm = np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-6)
    return (values / norm * block_norm).astype(np.float32)


def sanitize_json(value):
    """把 NaN/无穷递归替换为 null，保证报告只含有限可追溯数字。"""
    if isinstance(value, dict):
        return {k: sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.floating):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def main() -> int:
    """执行零重训正交组合审计并输出自动闸门判定。"""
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
        "--iter4-dir", type=Path, default=TRAIN_PIPELINE_ROOT / "iter4_1_bokeh_deconfound_20261126"
    )
    parser.add_argument(
        "--iter6b-dir", type=Path, default=TRAIN_PIPELINE_ROOT / "iter6b_native_clip_20261127"
    )
    parser.add_argument(
        "--iter6c-dir", type=Path, default=TRAIN_PIPELINE_ROOT / "iter6c_vitl_soft_slot_20261128"
    )
    parser.add_argument("--db", type=Path, default=PHOTOS_DB)
    parser.add_argument("--dataset", type=Path, default=ANNOTATION_ROOT)
    parser.add_argument(
        "--out", type=Path, default=TRAIN_PIPELINE_ROOT / "iter6_combined_audit_20261128"
    )
    args = parser.parse_args()

    started = time.monotonic()
    threadpool_limits(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()

    ctx = load_train_context(args)
    n_tr = ctx["n_tr"]
    train_fps = ctx["train_fps"]
    train_events = ctx["train_events"]
    tiers_tr, event_tr, times_tr = ctx["tiers_tr"], ctx["event_tr"], ctx["times_tr"]
    folds = ctx["folds"]

    clip_3crop = load_feature_file(args.native_clip / "clip_3crop_sym.f32.npy", train_fps, "clip_3crop_sym")
    clip_pad = load_feature_file(args.native_clip / "clip_pad_sym.f32.npy", train_fps, "clip_pad_sym")
    vitl_cls = load_feature_file(
        args.iter6c_dir / "cls_cache/native_cls_sym.f32.npy", train_fps, "native_cls_sym_vitl"
    )
    for name, array, dim in (("clip_3crop_sym", clip_3crop, 768), ("clip_pad_sym", clip_pad, 768), ("native_cls_sym_vitl", vitl_cls, 1024)):
        if array.shape != (n_tr, dim):
            raise ValueError(f"{name} 维度错误: {array.shape} != ({n_tr}, {dim})")

    it3_cache = np.load(args.iter3_branch_cache, allow_pickle=False)
    it4_cache = np.load(args.iter4_dir / "v2bal_branch_cache.npz", allow_pickle=False)
    it4_oof = np.load(args.iter4_dir / "oof_iter4_1_probs.npz", allow_pickle=False)
    if [str(v) for v in it4_oof["fingerprints"].tolist()] != train_fps:
        raise ValueError("迭代 4.1 OOF 指纹顺序与训练上下文不一致")
    it6b_cache = np.load(args.iter6b_dir / "iter6b_branch_cache.npz", allow_pickle=False)
    if [str(v) for v in it6b_cache["fingerprints"].tolist()] != train_fps:
        raise ValueError("迭代 6B 分支缓存指纹顺序与训练上下文不一致")
    it6b_oof = np.load(args.iter6b_dir / "oof_iter6b_probs.npz", allow_pickle=False)
    if [str(v) for v in it6b_oof["fingerprints"].tolist()] != train_fps:
        raise ValueError("迭代 6B OOF 指纹顺序与训练上下文不一致")
    it6c_cache = np.load(args.iter6c_dir / "iter6c_vitl_branch_cache.npz", allow_pickle=False)
    it6c_oof = np.load(args.iter6c_dir / "oof_iter6c_probs.npz", allow_pickle=False)
    if [str(v) for v in it6c_oof["fingerprints"].tolist()] != train_fps:
        raise ValueError("迭代 6C OOF 指纹顺序与训练上下文不一致")

    features = ctx["features"]
    dino_block = unit_block(features["dino"], math.sqrt(384.0))
    vitl_block = unit_block(vitl_cls, math.sqrt(384.0))
    clip_3crop_block = unit_block(clip_3crop, math.sqrt(768.0))
    clip_pad_block = unit_block(clip_pad, math.sqrt(768.0))

    j_scaled = (features["joint"].astype(np.float64) / math.sqrt(384.0)).astype(np.float32)
    joint_full_native = (
        np.concatenate([dino_block, clip_3crop_block, clip_pad_block], axis=1) / math.sqrt(3.0)
    ).astype(np.float32)
    joint_vitl_full_native = (
        np.concatenate([vitl_block, clip_3crop_block, clip_pad_block], axis=1) / math.sqrt(3.0)
    ).astype(np.float32)
    if not np.isfinite(joint_vitl_full_native).all():
        raise ValueError("ViT-L 全画幅联合底盘含非有限值")

    single_blocks = {
        "joint_full_native": joint_full_native,
        "joint_vitl_full_native": joint_vitl_full_native,
    }
    single_method_names = tuple(single_blocks)
    single_dims = {name: int(block.shape[1]) for name, block in single_blocks.items()}
    j_scaled_dim = int(j_scaled.shape[1])
    # 构建期的短命特征立即释放，只保留联合底盘与标量矩阵，避免与逐折高维头叠加。
    features.pop("dino", None)
    features.pop("clip", None)
    features.pop("rank_sum", None)
    del dino_block, vitl_block, clip_3crop_block, clip_pad_block
    del clip_3crop, clip_pad, vitl_cls
    gc.collect()
    candidate_groups = (
        "c1_origjoint_segaes",
        "c2_fullnatclip_segaes",
        "c3_vitl_s_ens_origjoint",
        "c4_vitl_fullnatclip_all",
    )
    candidate_methods = tuple(
        f"{group}_{variant}_{output}"
        for group in candidate_groups
        for variant in ("orig", "dec")
        for output in ("global", "prog10")
    )
    reference_methods = (
        "iter3_ea_clean_global",
        "iter3_ea_clean_prog10",
        "iter4_1_v2bal_global",
        "iter4_1_v2bal_prog10",
    )
    methods = ("baseline_joint",) + single_method_names + reference_methods + candidate_methods
    oof_probs = {name: np.zeros((n_tr, 4), dtype=np.float64) for name in methods}
    fold_full_scores: dict[str, dict[int, np.ndarray]] = {name: {} for name in methods}
    repro_errors: dict[str, float] = {}

    exp_of = lambda p4: (p4 * np.arange(4)[None, :]).sum(axis=1)

    def record_repro(name: str, observed: np.ndarray, mask: np.ndarray) -> None:
        repro_errors[name] = float(np.abs(observed[mask] - it4_oof[name][mask]).max())

    for fid, held_events in enumerate(folds):
        fit_events = [e for e in train_events if e not in held_events]
        fit_m = np.isin(event_tr, fit_events)
        held_m = np.isin(event_tr, held_events)
        print(f"[fold {fid}] fit_events={len(fit_events)} held_events={len(held_events)}", flush=True)

        # 1) 复现 baseline_joint 与两条 ExplainAway 参照臂（严格对照 oof_iter4_1_probs.npz）
        all_m = np.ones(n_tr, dtype=bool)
        base_all = fit_predict_joint_subset(
            {"joint": features["joint"]},
            ctx["native_cls_tr"],
            tiers_tr,
            event_tr,
            fit_events,
            all_m,
            use_native_cls=False,
        )
        oof_probs["baseline_joint"][held_m] = base_all[held_m]
        fold_full_scores["baseline_joint"][fid] = exp_of(base_all)
        record_repro("baseline_joint", base_all, held_m)

        scalars = fold_scalar_branches(fid, it3_cache, it4_cache, event_tr, fit_m)
        b_lin_s, b_bal_s, b_tnt_s = scalars["b_lin"], scalars["b_v2bal"], scalars["b_tnt"]
        for prefix, cols in (
            ("iter3_ea_clean", [b_lin_s, scalars["b_ful_old"], b_tnt_s]),
            ("iter4_1_v2bal", [b_lin_s, b_bal_s, b_tnt_s]),
        ):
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

        # 2) 已保存的严格样本外分支：b_segaes 与 ViT-L 三支；外层折内/外按逐事件 z 混合
        b_segaes = np.asarray(it6b_cache[f"f{fid}_b_segaes"], dtype=np.float32)
        b_lin_l = mix_z(it6c_cache[f"f{fid}_in_vitl_lin"], it6c_cache[f"f{fid}_out_vitl_lin"], event_tr, fit_m)
        b_bal_l = mix_z(it6c_cache[f"f{fid}_in_vitl_v2bal"], it6c_cache[f"f{fid}_out_vitl_v2bal"], event_tr, fit_m)
        b_tnt_l = mix_z(it6c_cache[f"f{fid}_in_vitl_tech"], it6c_cache[f"f{fid}_out_vitl_tech"], event_tr, fit_m)
        vitl_ens = (
            0.5 * (b_lin_s + b_lin_l),
            0.5 * (b_bal_s + b_bal_l),
            0.5 * (b_tnt_s + b_tnt_l),
        )

        group_specs = {
            "c1_origjoint_segaes": (j_scaled, False, [b_lin_s, b_bal_s, b_segaes, b_tnt_s]),
            "c2_fullnatclip_segaes": (
                joint_full_native,
                True,
                [b_lin_s, b_bal_s, b_segaes, b_tnt_s],
            ),
            "c3_vitl_s_ens_origjoint": (
                j_scaled,
                False,
                [vitl_ens[0], vitl_ens[1], b_segaes, vitl_ens[2]],
            ),
            "c4_vitl_fullnatclip_all": (
                joint_vitl_full_native,
                True,
                [vitl_ens[0], vitl_ens[1], b_segaes, vitl_ens[2]],
            ),
        }
        for group, (global_raw, need_scale, cols) in group_specs.items():
            global_block = (
                (global_raw.astype(np.float64) / math.sqrt(384.0)).astype(np.float32)
                if need_scale
                else global_raw
            )
            scalar_matrix = np.stack(cols, axis=1).astype(np.float32)
            orig_x = np.concatenate([global_block, scalar_matrix * 0.35], axis=1).astype(np.float32)
            pg, pp = train_explain_away_cum(orig_x, tiers_tr, event_tr, times_tr, fit_events)
            for output, probs4 in (("global", pg), ("prog10", pp)):
                oof_probs[f"{group}_orig_{output}"][held_m] = probs4[held_m]
                fold_full_scores[f"{group}_orig_{output}"][fid] = exp_of(probs4)

            dec_x = np.concatenate([global_block, scalar_matrix], axis=1).astype(np.float32)
            pg, pp = train_explain_away_cum(
                dec_x,
                tiers_tr,
                event_tr,
                times_tr,
                fit_events,
                weight_decay=REFERENCE_WD,
                split_dim=global_block.shape[1],
                weight_decay_low=0.15,
            )
            for output, probs4 in (("global", pg), ("prog10", pp)):
                oof_probs[f"{group}_dec_{output}"][held_m] = probs4[held_m]
                fold_full_scores[f"{group}_dec_{output}"][fid] = exp_of(probs4)
            del orig_x, dec_x, pg, pp, scalar_matrix, global_block

        print(f"  fold {fid} done at {time.monotonic() - started:.1f}s", flush=True)

    bad = {name: err for name, err in repro_errors.items() if err >= 1e-6}
    print("\n=== REPRODUCTION GATE (max abs error vs iter4.1 OOF) ===", flush=True)
    for name, err in repro_errors.items():
        print(f"  {name:28s} max_abs_err={err:.3e}", flush=True)
    if bad:
        raise AssertionError(f"参照复现闸失败: {bad}")

    # 单图四档头在两遍逐折融合之后单独拟合：释放缓存与短命特征后峰值只随一个 float64 特征块变化。
    for key in (
        "features",
        "dino_tr",
        "native_cls_tr",
        "global_phys_found",
        "geom_att_tr",
        "sim_cos",
        "strata",
        "win_l",
        "win_r",
        "order_tr",
        "times_tr",
    ):
        ctx.pop(key, None)
    del it3_cache, it4_cache, it6b_cache, it6c_cache, j_scaled, features
    gc.collect()
    rss = psutil.Process().memory_info()
    print(
        f"  single-head phase starts: rss={rss.rss / 1e9:.2f} GB, peak={getattr(rss, 'peak_wset', rss.rss) / 1e9:.2f} GB",
        flush=True,
    )
    for fid, held_events in enumerate(folds):
        fit_events = [e for e in train_events if e not in held_events]
        held_m = np.isin(event_tr, held_events)
        inner_halves = [fit_events[::2], fit_events[1::2]]
        modal_probs, modal_full = nested_probs_with_full(
            single_blocks, tiers_tr, event_tr, fit_events, inner_halves, held_events
        )
        for name, probs4 in modal_probs.items():
            oof_probs[name][held_m] = probs4[held_m]
            fold_full_scores[name][fid] = modal_full[name]
        print(f"  single-head fold {fid} done at {time.monotonic() - started:.1f}s", flush=True)

    del single_blocks, joint_full_native, joint_vitl_full_native
    gc.collect()
    joint_native_diff = float(np.abs(oof_probs["joint_full_native"] - it6b_oof["joint_full_native"]).max())

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out / "oof_iter6_combined_probs.npz",
        fingerprints=np.array(train_fps),
        **{name: values.astype(np.float32) for name, values in oof_probs.items()},
    )

    results = evaluate_methods(oof_probs, fold_full_scores, ctx, args)
    reference_ap3 = {name: results[name]["ap_ge3"] for name in ("iter3_ea_clean_prog10", "iter4_1_v2bal_prog10")}
    reference_reproduction = {
        "observed": reference_ap3,
        "registered": {"iter3_ea_clean_prog10": ITER3_AP3, "iter4_1_v2bal_prog10": ITER41_AP3},
        "abs_diff": {name: abs(reference_ap3[name] - value) for name, value in
                     (("iter3_ea_clean_prog10", ITER3_AP3), ("iter4_1_v2bal_prog10", ITER41_AP3))},
    }

    # 4) 全事件固定预算 >=3★：精度/召回事件宏平均，供 §4 报告
    for name in methods:
        p4 = oof_probs[name]
        score_map = {fp: float(p4[i, 3]) for i, fp in enumerate(train_fps)}
        rows = budget_metrics(ctx["metadata"], score_map, sorted(train_events))
        results[name]["budget_fixed_budget_ge3"] = summarize_budget(rows)

    # 5) 候选与单图头相对三条参照线的 14 事件配对差
    paired = {}
    for name in single_method_names + candidate_methods:
        paired[name] = {
            f"vs_{ref}": {
                "ap_ge3": paired_event_diff(
                    {"by_event": results[name]["by_event_ap3"]},
                    {"by_event": results[ref]["by_event_ap3"]},
                ),
                **{
                    panel: paired_event_diff(results[name][panel], results[ref][panel])
                    for panel in PAIRED_PANELS
                },
            }
            for ref in REFERENCES
        }

    # 6) 预登记开 val 硬门槛：仅对 prog10 候选自动判定
    reference_panels = {
        panel: max(results[ref][panel]["event_macro"] for ref in GATE_REFERENCES)
        for panel in ("shallow_aes_1to3", "golden_all")
    }
    gates = {}
    for name in candidate_methods:
        if not name.endswith("_prog10"):
            continue
        vs_iter3 = paired[name]["vs_iter3_ea_clean_prog10"]["ap_ge3"]
        vs_iter4 = paired[name]["vs_iter4_1_v2bal_prog10"]["ap_ge3"]
        shallow = results[name]["shallow_aes_1to3"]["event_macro"]
        golden = results[name]["golden_all"]["event_macro"]
        gates[name] = {
            "ap_ge3": results[name]["ap_ge3"],
            "ap3_above_threshold": bool(results[name]["ap_ge3"] > AP3_UPGRADE_THRESHOLD),
            "vs_iter3_ea_clean_prog10": {**vs_iter3, "ci_lower_above_zero": bool(vs_iter3["event_bootstrap95"][0] > 0.0)},
            "vs_iter4_1_v2bal_prog10": {
                **vs_iter4,
                "ci_lower_above_zero": bool(vs_iter4["event_bootstrap95"][0] > 0.0),
            },
            "shallow_aes_1to3": {
                "value": shallow,
                "reference_best": reference_panels["shallow_aes_1to3"],
                "no_regression": bool(shallow >= reference_panels["shallow_aes_1to3"]),
            },
            "golden_all": {
                "value": golden,
                "reference_best": reference_panels["golden_all"],
                "no_regression": bool(golden >= reference_panels["golden_all"]),
            },
            "pass_all": bool(
                results[name]["ap_ge3"] > AP3_UPGRADE_THRESHOLD
                and vs_iter3["event_bootstrap95"][0] > 0.0
                and vs_iter4["event_bootstrap95"][0] > 0.0
                and shallow >= reference_panels["shallow_aes_1to3"]
                and golden >= reference_panels["golden_all"]
            ),
        }
    best_method = max(
        (name for name in candidate_methods if name.endswith("_prog10")),
        key=lambda name: results[name]["ap_ge3"],
    )
    gate = {
        "definition": (
            "Prog10 AP>=3 > 0.235，且相对 iter3_ea_clean_prog10 与 iter4_1_v2bal_prog10 的 14 事件"
            "配对差 95% CI 下界均 > 0，浅景深与 Golden 不低于两条参照线的较高者"
        ),
        "threshold": AP3_UPGRADE_THRESHOLD,
        "reference_panels": reference_panels,
        "candidates": gates,
        "best_by_ap3": best_method,
        "best_ap3": results[best_method]["ap_ge3"],
        "any_candidate_pass": bool(any(entry["pass_all"] for entry in gates.values())),
    }

    memory = psutil.Process().memory_info()
    report = {
        "experiment": "iter6_combined_audit_20261128",
        "scope": "v2 train 14 events 3-fold OOF with nested inner-2-fold event CV; val and test strictly untouched",
        "zero_retrain": True,
        "pre_registered_gate": {
            "ap3_threshold": AP3_UPGRADE_THRESHOLD,
            "iter3_ap3": ITER3_AP3,
            "iter4_1_ap3": ITER41_AP3,
            "panels": list(PAIRED_PANELS),
        },
        "config": {
            "threadpool_limit": 2,
            "allow_tf32": False,
            "reference_wd": REFERENCE_WD,
            "decoupled_wd_low": 0.15,
            "j_scaled_dim": j_scaled_dim,
            "joint_full_native_dim": single_dims["joint_full_native"],
            "joint_vitl_full_native_dim": single_dims["joint_vitl_full_native"],
            "joint_vitl_block_source": "iter6c cls_cache/native_cls_sym.f32.npy (1024d, mirror-symmetric)",
        },
        "input_fingerprints": {
            "native_clip": digest(args.native_clip / "identity.json"),
            "iter6b_branch_cache": digest(args.iter6b_dir / "iter6b_branch_cache.npz"),
            "iter6c_branch_cache": digest(args.iter6c_dir / "iter6c_vitl_branch_cache.npz"),
            "iter6c_cls_identity": digest(args.iter6c_dir / "cls_cache" / "identity.json"),
        },
        "reproduction_gate": {
            "max_abs_error": repro_errors,
            "threshold": 1e-6,
            "reference": str(args.iter4_dir / "oof_iter4_1_probs.npz"),
        },
        "reference_ap3_reproduction": reference_reproduction,
        "joint_full_native_vs_iter6b_max_abs_prob_diff": joint_native_diff,
        "methods": results,
        "paired_vs_references": paired,
        "gate": gate,
        "provenance": {
            "iter3_branch_cache_sha256": digest(args.iter3_branch_cache),
            "iter4_oof_sha256": digest(args.iter4_dir / "oof_iter4_1_probs.npz"),
            "script_sha256": digest(Path(__file__)),
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "peak_rss_gb": float(getattr(memory, "peak_wset", memory.rss)) / 1e9,
            "peak_vram_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
            "peak_vram_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
        },
    }
    write_json(args.out / "report.json", sanitize_json(report))

    print("\n=== SINGLE-IMAGE FOUR-TIER HEADS (v2 train 14-event OOF) ===", flush=True)
    for name in single_method_names:
        row = results[name]
        print(
            f"  {name:26s} dim={single_dims[name]:4d} AP>=3={row['ap_ge3']:.4f} "
            f"AP>=1={row['ap_ge1']:.4f} Golden={row['golden_all']['event_macro']:.4f} "
            f"(iter6b joint_full_native max abs diff={joint_native_diff:.2e})",
            flush=True,
        )

    print("\n=== ORTHOGONAL EXPLAIN-AWAY COMBINATIONS (v2 train 14-event OOF) ===", flush=True)
    hdr = (
        f"{'Method':34s} | {'AP>=3':6s} | {'AP>=1':6s} | {'Rec4':6s} | {'Shal13':6s} "
        f"| {'Golden':6s} | {'P3_g3':6s} | {'@12.5':6s} | {'@25':6s} | {'@50':6s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for name in methods:
        row = results[name]
        b = row["budget_fixed_budget_ge3"]
        print(
            f"{name:34s} | {row['ap_ge3']:.4f} | {row['ap_ge1']:.4f} | {row['balanced_recall_4tier']:.4f} "
            f"| {row['shallow_aes_1to3']['event_macro']:.4f} | {row['golden_all']['event_macro']:.4f} "
            f"| {row['golden_p3_gap_ge3']['event_macro']:.4f} "
            f"| {b['0.125']['precision_macro']:.4f} | {b['0.25']['precision_macro']:.4f} "
            f"| {b['0.5']['precision_macro']:.4f}",
            flush=True,
        )

    print("\n=== PAIRED AP>=3 VS REFERENCES (95% event bootstrap CI) ===", flush=True)
    for name in single_method_names + candidate_methods:
        d3 = paired[name]["vs_iter3_ea_clean_prog10"]["ap_ge3"]
        d4 = paired[name]["vs_iter4_1_v2bal_prog10"]["ap_ge3"]
        print(
            f"  {name:34s} vs_iter3={d3['mean']:+.4f} {d3['event_bootstrap95']} ({d3['positive_events']}/14) "
            f"| vs_iter4.1={d4['mean']:+.4f} {d4['event_bootstrap95']} ({d4['positive_events']}/14)",
            flush=True,
        )

    print("\n=== PRE-REGISTERED OPEN-VAL GATE (Prog10 AP>=3 > 0.235) ===", flush=True)
    print(f"  best candidate by AP>=3: {best_method} ({results[best_method]['ap_ge3']:.4f})", flush=True)
    for name, entry in gates.items():
        print(
            f"  {name:36s} AP>=3={entry['ap_ge3']:.4f} pass={entry['pass_all']} "
            f"(shallow {entry['shallow_aes_1to3']['value']:.4f} vs {entry['shallow_aes_1to3']['reference_best']:.4f}, "
            f"golden {entry['golden_all']['value']:.4f} vs {entry['golden_all']['reference_best']:.4f})",
            flush=True,
        )
    print(
        f"\n  AUTOMATIC VERDICT: {'PASS' if gate['any_candidate_pass'] else 'FAIL'} "
        f"(any_candidate_pass={gate['any_candidate_pass']}, best AP>=3={gate['best_ap3']:.4f} vs 0.235)",
        flush=True,
    )
    print(
        f"  resources: peak RSS={report['provenance']['peak_rss_gb']:.2f} GB, "
        f"peak VRAM={report['provenance']['peak_vram_allocated_gb']:.2f} GB, "
        f"elapsed={report['provenance']['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
