"""迭代 7：SigLIP 2 So400M NaFlex 原生保画幅双分辨率特征的单变量对照、余弦分带诊断与融合终裁。

只消费 v2 train 14 事件（12894 张），外层 3 折 × 内层两半事件互评，`val` / `test` 全程不读：

1. 对齐 `native-siglip2` 指纹顺序后，严格复现 `baseline_joint`、`iter3_ea_clean`、`iter4_1_v2bal`
   与 `c1_origjoint_segaes` 参照臂（最大绝对误差 < 1e-6）；
2. 单图四档头单变量对照：旧 CLIP、`SigLIP2 256/864`、双塔与三塔联合底盘，并在 `tiers >= 3`
   跨门槛同段对上按 DINO 余弦五分带拆解准确率；
3. 在 `siglip2_864_sym` 上训练 100% 同段光影氛围评分器 `b_sig_segaes`，与 6B 的 `b_clip_segaes`
   在破窗标尺与段间方差上直接对比；
4. 三组嵌套 `ExplainAway` 融合（纯 SigLIP2 替换、纯 SigLIP2 加同段光影、CLIP + SigLIP2 双图文
   底座合流），每组各跑 `orig` 与 `dec` 两套正则并输出 `global` / `prog10`，自动判定预登记
   `Prog10 AP>=3 > 0.235` 开 `val` 硬门槛。
"""
from __future__ import annotations

import argparse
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
from split_eval import summarize_budget
from within_scene_audit import band_accuracy
from iter1_tech_factor import paired_event_diff
from iter2_partition_comp import BalancedSegmentSampler, between_segment_variance_share
from iter3_tournament_and_fusion import fit_predict_joint_subset
from iter6a_oos_fusion import (
    REFERENCE_WD,
    evaluate_methods,
    fold_scalar_branches,
    load_train_context,
    train_explain_away_cum,
)
from iter6b_native_clip import (
    branch_metrics,
    mix_z,
    nested_probs_with_full,
    pair_rulers,
    train_segment_aes,
)

AP3_UPGRADE_THRESHOLD = 0.235
ITER3_AP3 = 0.2265
ITER41_AP3 = 0.2244
REFERENCES = ("baseline_joint", "iter3_ea_clean_prog10", "iter4_1_v2bal_prog10")
C1_REFERENCES = ("c1_origjoint_segaes_orig_prog10", "c1_origjoint_segaes_dec_prog10")
GATE_REFERENCES = ("iter3_ea_clean_prog10", "iter4_1_v2bal_prog10")
PAIRED_PANELS = ("sim088_aes_1to3", "shallow_aes_1to3", "golden_all")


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


def load_siglip2_cache(
    directory: Path, train_fps: list[str], n_tr: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """核验完成闸后读取 SigLIP2 两档对称特征与正反视图自余弦，并重排到训练上下文顺序。"""
    complete = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
    if int(complete.get("completed", -1)) != n_tr or int(complete.get("requested", -1)) != n_tr:
        raise ValueError(f"SigLIP2 缓存完成闸或张数不合法: {complete}")
    cached_fps = json.loads((directory / "fingerprints.json").read_text(encoding="utf-8"))
    if len(cached_fps) != n_tr:
        raise ValueError("SigLIP2 指纹清单长度与 train 不符")
    values = {}
    for name, filename, dim in (
        ("siglip2_256_sym", "siglip2_256_sym.f32.npy", 1152),
        ("siglip2_864_sym", "siglip2_864_sym.f32.npy", 1152),
    ):
        array = np.load(directory / filename, allow_pickle=False)
        if array.shape != (n_tr, dim):
            raise ValueError(f"{name} 形状错误: {array.shape}")
        array = reorder_by_fingerprints(array.astype(np.float32), cached_fps, train_fps, name)
        if not np.allclose(np.linalg.norm(array, axis=1), 1.0, atol=1e-4):
            raise ValueError(f"{name} 不是逐张 L2 归一化")
        values[name] = array
    mirror_cos = np.load(directory / "siglip2_mirror_cos.f32.npy", allow_pickle=False)
    if mirror_cos.shape != (n_tr, 2):
        raise ValueError(f"siglip2_mirror_cos 形状错误: {mirror_cos.shape}")
    mirror_cos = reorder_by_fingerprints(mirror_cos.astype(np.float32), cached_fps, train_fps, "mirror_cos")
    if not np.isfinite(mirror_cos).all() or np.abs(mirror_cos).max() > 1.0001:
        raise ValueError("siglip2_mirror_cos 非有限或超出余弦值域")
    return values["siglip2_256_sym"], values["siglip2_864_sym"], mirror_cos


def main() -> int:
    """执行 SigLIP2 单变量、分带诊断、同段光影与融合开 val 闸门判定。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--foundation", type=Path, default=CACHE_ROOT / "native-foundation-v1-train-20261125"
    )
    parser.add_argument(
        "--native-siglip2",
        type=Path,
        default=CACHE_ROOT / "native-siglip2-so400m-v1-train-20261128",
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
        "--iter6-combined-dir",
        type=Path,
        default=TRAIN_PIPELINE_ROOT / "iter6_combined_audit_20261128",
    )
    parser.add_argument("--db", type=Path, default=PHOTOS_DB)
    parser.add_argument("--dataset", type=Path, default=ANNOTATION_ROOT)
    parser.add_argument(
        "--out",
        type=Path,
        default=TRAIN_PIPELINE_ROOT / "iter7_siglip2_naflex_20261128",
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
    seg_tr = ctx["seg_tr"]
    folds = ctx["folds"]

    sig256_unit, sig864_unit, mirror_cos = load_siglip2_cache(args.native_siglip2, train_fps, n_tr)
    print(
        f"SigLIP2 cache aligned: mirror cos mean(256/864)="
        f"{float(mirror_cos[:, 0].mean()):.4f}/{float(mirror_cos[:, 1].mean()):.4f}",
        flush=True,
    )

    features = ctx["features"]
    dino_blk = features["dino"].astype(np.float32)
    clip_blk = features["clip"].astype(np.float32)
    dino_unit = (features["dino"].astype(np.float64) / math.sqrt(384.0)).astype(np.float32)
    sig256_blk = (sig256_unit.astype(np.float32) * math.sqrt(768.0)).astype(np.float32)
    sig864_blk = (sig864_unit.astype(np.float32) * math.sqrt(768.0)).astype(np.float32)
    sig256_blk_sqrtd = (sig256_unit.astype(np.float32) * math.sqrt(1152.0)).astype(np.float32)
    sig864_blk_sqrtd = (sig864_unit.astype(np.float32) * math.sqrt(1152.0)).astype(np.float32)

    joint_sig256 = (
        np.concatenate([dino_blk, sig256_blk], axis=1) / math.sqrt(2.0)
    ).astype(np.float32)
    joint_sig864 = (
        np.concatenate([dino_blk, sig864_blk], axis=1) / math.sqrt(2.0)
    ).astype(np.float32)
    joint_hybrid = (
        np.concatenate([dino_blk, clip_blk, sig864_blk], axis=1) / math.sqrt(3.0)
    ).astype(np.float32)
    j_scaled = (features["joint"].astype(np.float64) / math.sqrt(384.0)).astype(np.float32)
    j_sig864_scaled = (joint_sig864.astype(np.float64) / math.sqrt(384.0)).astype(np.float32)
    j_hybrid_scaled = (joint_hybrid.astype(np.float64) / math.sqrt(384.0)).astype(np.float32)
    for name, block in (
        ("joint_siglip2_256", joint_sig256),
        ("joint_siglip2_864", joint_sig864),
        ("joint_clip_siglip2_864", joint_hybrid),
    ):
        if not np.isfinite(block).all():
            raise ValueError(f"{name} 含非有限值")

    single_blocks = {
        "old_clip_only": features["clip"],
        "siglip2_256_only": sig256_blk,
        "siglip2_864_only": sig864_blk,
        "siglip2_256_only_sqrtD": sig256_blk_sqrtd,
        "siglip2_864_only_sqrtD": sig864_blk_sqrtd,
        "baseline_joint": features["joint"],
        "joint_siglip2_256": joint_sig256,
        "joint_siglip2_864": joint_sig864,
        "joint_clip_siglip2_864": joint_hybrid,
    }
    single_methods = tuple(single_blocks)
    reference_methods = (
        "iter3_ea_clean_global",
        "iter3_ea_clean_prog10",
        "iter4_1_v2bal_global",
        "iter4_1_v2bal_prog10",
    )
    c1_methods = tuple(
        f"c1_origjoint_segaes_{variant}_{output}"
        for variant in ("orig", "dec")
        for output in ("global", "prog10")
    )
    fusion_groups = ("i7_sig864_v2bal", "i7_sig864_segaes", "i7_hybrid_vl_segaes")
    fusion_methods = tuple(
        f"{group}_{variant}_{output}"
        for group in fusion_groups
        for variant in ("orig", "dec")
        for output in ("global", "prog10")
    )
    methods = single_methods + reference_methods + c1_methods + fusion_methods

    it3_cache = np.load(args.iter3_branch_cache, allow_pickle=False)
    it4_cache = np.load(args.iter4_dir / "v2bal_branch_cache.npz", allow_pickle=False)
    it4_oof = np.load(args.iter4_dir / "oof_iter4_1_probs.npz", allow_pickle=False)
    if [str(v) for v in it4_oof["fingerprints"].tolist()] != train_fps:
        raise ValueError("迭代 4.1 OOF 指纹顺序与训练上下文不一致")
    it6b_cache = np.load(args.iter6b_dir / "iter6b_branch_cache.npz", allow_pickle=False)
    if [str(v) for v in it6b_cache["fingerprints"].tolist()] != train_fps:
        raise ValueError("迭代 6B 分支缓存指纹顺序与训练上下文不一致")
    it6_oof = np.load(args.iter6_combined_dir / "oof_iter6_combined_probs.npz", allow_pickle=False)
    if [str(v) for v in it6_oof["fingerprints"].tolist()] != train_fps:
        raise ValueError("迭代 6 组合 OOF 指纹顺序与训练上下文不一致")

    oof_probs = {name: np.zeros((n_tr, 4), dtype=np.float64) for name in methods}
    fold_full_scores: dict[str, dict[int, np.ndarray]] = {name: {} for name in methods}
    branch_cache: dict[str, np.ndarray] = {}
    repro_errors: dict[str, float] = {}
    exp_of = lambda p4: (p4 * np.arange(4)[None, :]).sum(axis=1)

    def record_repro(name: str, observed: np.ndarray, mask: np.ndarray) -> None:
        reference = it6_oof[name] if name.startswith("c1_") else it4_oof[name]
        repro_errors[name] = float(np.abs(observed[mask] - reference[mask]).max())

    for fid, held_events in enumerate(folds):
        fit_events = [e for e in train_events if e not in held_events]
        fit_m = np.isin(event_tr, fit_events)
        held_m = np.isin(event_tr, held_events)
        all_m = np.ones(n_tr, dtype=bool)
        inner_halves = [fit_events[::2], fit_events[1::2]]
        print(f"[fold {fid}] fit_events={len(fit_events)} held_events={len(held_events)}", flush=True)

        # 1) 单图四档头：外层留出事件只由全 fit_events 拟合，内层两半事件互评提供拟合行样本外概率。
        modal_probs, modal_full = nested_probs_with_full(
            single_blocks, tiers_tr, event_tr, fit_events, inner_halves, held_events
        )
        for name, probs4 in modal_probs.items():
            oof_probs[name][held_m] = probs4[held_m]
            fold_full_scores[name][fid] = modal_full[name]
            branch_cache[f"f{fid}_probs_{name}"] = probs4.astype(np.float32)
        print(f"  single-image heads done at {time.monotonic() - started:.1f}s", flush=True)

        # 2) 参照复现：baseline_joint 与两条 ExplainAway 融合臂。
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
        b_lin, b_bal, b_tnt = scalars["b_lin"], scalars["b_v2bal"], scalars["b_tnt"]
        for prefix, cols in (
            ("iter3_ea_clean", [b_lin, scalars["b_ful_old"], b_tnt]),
            ("iter4_1_v2bal", [b_lin, b_bal, b_tnt]),
        ):
            ext = (np.stack(cols, axis=1) * 0.35).astype(np.float32)
            pg, pp = train_explain_away_cum(
                np.concatenate([j_scaled, ext], axis=1), tiers_tr, event_tr, times_tr, fit_events
            )
            for output, probs4 in (("global", pg), ("prog10", pp)):
                name = f"{prefix}_{output}"
                oof_probs[name][held_m] = probs4[held_m]
                fold_full_scores[name][fid] = exp_of(probs4)
                record_repro(name, probs4, held_m)
                branch_cache[f"f{fid}_probs_{name}"] = probs4.astype(np.float32)

        # 3) c1 参照复现：旧全局底盘 + 6B 同段光影分支，orig / dec 各一版。
        b_clip_segaes = np.asarray(it6b_cache[f"f{fid}_b_segaes"], dtype=np.float32)
        c1_scalar = np.stack([b_lin, b_bal, b_clip_segaes, b_tnt], axis=1).astype(np.float32)
        c1_variants = {}
        for variant in ("orig", "dec"):
            if variant == "orig":
                x = np.concatenate([j_scaled, c1_scalar * 0.35], axis=1).astype(np.float32)
                pg, pp = train_explain_away_cum(x, tiers_tr, event_tr, times_tr, fit_events)
            else:
                x = np.concatenate([j_scaled, c1_scalar], axis=1).astype(np.float32)
                pg, pp = train_explain_away_cum(
                    x,
                    tiers_tr,
                    event_tr,
                    times_tr,
                    fit_events,
                    weight_decay=REFERENCE_WD,
                    split_dim=j_scaled.shape[1],
                    weight_decay_low=0.15,
                )
            c1_variants[variant] = (pg, pp)
            for output, probs4 in (("global", pg), ("prog10", pp)):
                name = f"c1_origjoint_segaes_{variant}_{output}"
                oof_probs[name][held_m] = probs4[held_m]
                fold_full_scores[name][fid] = exp_of(probs4)
                record_repro(name, probs4, held_m)
                branch_cache[f"f{fid}_probs_{name}"] = probs4.astype(np.float32)
        del c1_variants

        # 4) SigLIP2 864 同段光影/氛围评分器：内层两半各 2 种子，外层全 fit_events 3 种子。
        in_sig = np.zeros(n_tr, dtype=np.float32)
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
                sig864_unit, sampler, n_seeds=2, seed_base=41000 + 100 * fid + 10 * hid
            )
            in_sig[val_hm] = pred[val_hm]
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
        out_sig = train_segment_aes(sig864_unit, sampler, n_seeds=3, seed_base=42000 + 100 * fid)
        b_sig_segaes = mix_z(in_sig, out_sig, event_tr, fit_m)
        held_sig = out_sig[held_m].copy()
        branch_cache[f"f{fid}_in_sig_segaes"] = in_sig
        branch_cache[f"f{fid}_out_sig_segaes"] = out_sig
        branch_cache[f"f{fid}_b_sig_segaes"] = b_sig_segaes
        branch_cache[f"f{fid}_held_sig_segaes"] = held_sig
        print(f"  siglip2 seg aes done at {time.monotonic() - started:.1f}s", flush=True)

        # 5) 三组融合：纯 SigLIP2 替换、SigLIP2 + 同段光影、CLIP + SigLIP2 双图文底座合流。
        group_specs = {
            "i7_sig864_v2bal": (j_sig864_scaled, [b_lin, b_bal, b_tnt]),
            "i7_sig864_segaes": (j_sig864_scaled, [b_lin, b_bal, b_sig_segaes, b_tnt]),
            "i7_hybrid_vl_segaes": (
                j_hybrid_scaled,
                [b_lin, b_bal, 0.5 * (b_clip_segaes + b_sig_segaes), b_tnt],
            ),
        }
        for group, (global_block, cols) in group_specs.items():
            scalar_matrix = np.stack(cols, axis=1).astype(np.float32)
            orig_x = np.concatenate([global_block, scalar_matrix * 0.35], axis=1).astype(np.float32)
            pg, pp = train_explain_away_cum(orig_x, tiers_tr, event_tr, times_tr, fit_events)
            for output, probs4 in (("global", pg), ("prog10", pp)):
                name = f"{group}_orig_{output}"
                oof_probs[name][held_m] = probs4[held_m]
                fold_full_scores[name][fid] = exp_of(probs4)
                branch_cache[f"f{fid}_probs_{name}"] = probs4.astype(np.float32)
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
                name = f"{group}_dec_{output}"
                oof_probs[name][held_m] = probs4[held_m]
                fold_full_scores[name][fid] = exp_of(probs4)
                branch_cache[f"f{fid}_probs_{name}"] = probs4.astype(np.float32)
            del orig_x, dec_x, pg, pp, scalar_matrix
        print(f"  fold {fid} fusion done at {time.monotonic() - started:.1f}s", flush=True)

    bad = {name: err for name, err in repro_errors.items() if err >= 1e-6}
    print("\n=== REPRODUCTION GATE (max abs error vs iter4.1 / iter6 combined OOF) ===", flush=True)
    for name, err in repro_errors.items():
        print(f"  {name:38s} max_abs_err={err:.3e}", flush=True)
    if bad:
        raise AssertionError(f"参照复现闸失败: {bad}")

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out / "oof_iter7_probs.npz",
        fingerprints=np.array(train_fps),
        **{name: values.astype(np.float32) for name, values in oof_probs.items()},
    )
    np.savez(
        args.out / "iter7_branch_cache.npz",
        fingerprints=np.array(train_fps),
        **branch_cache,
    )

    results = evaluate_methods(oof_probs, fold_full_scores, ctx, args)
    for name in methods:
        p4 = oof_probs[name]
        score_map = {fp: float(p4[i, 3]) for i, fp in enumerate(train_fps)}
        rows = budget_metrics(ctx["metadata"], score_map, sorted(train_events))
        results[name]["budget_fixed_budget_ge3"] = summarize_budget(rows)

    all_members = np.ones(n_tr, dtype=bool)
    band_panel = {}
    for name in methods:
        band_panel[name] = band_accuracy(
            exp_of(oof_probs[name]), tiers_tr, 3, dino_unit, seg_tr, all_members
        )

    single_cmp = {}
    for name in single_methods:
        row = results[name]
        single_cmp[name] = {
            "dim": int(single_blocks[name].shape[1]),
            "ap_ge1": row["ap_ge1"],
            "ap_ge2": row["ap_ge2"],
            "ap_ge3": row["ap_ge3"],
            "balanced_recall_4tier": row["balanced_recall_4tier"],
            "between_segment_variance_share": row["between_segment_variance_share"],
            "sim088_aes_1to3": row["sim088_aes_1to3"]["event_macro"],
            "shallow_aes_1to3": row["shallow_aes_1to3"]["event_macro"],
            "golden_all": row["golden_all"]["event_macro"],
            "cosine_bands": band_panel[name],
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
        if name not in ("baseline_joint", "old_clip_only")
    }

    rulers = pair_rulers(ctx, args.dataset)
    clip_seg_scores = np.zeros(n_tr, dtype=np.float32)
    sig_seg_scores = np.zeros(n_tr, dtype=np.float32)
    for fid, held_events in enumerate(folds):
        held_m = np.isin(event_tr, held_events)
        clip_seg_scores[held_m] = np.asarray(it6b_cache[f"f{fid}_held_segaes"], dtype=np.float32)
        sig_seg_scores[held_m] = branch_cache[f"f{fid}_held_sig_segaes"]
    sig_seg_panel = branch_metrics(sig_seg_scores, rulers)
    clip_seg_panel = branch_metrics(clip_seg_scores, rulers)
    sig_single_panel = branch_metrics(exp_of(oof_probs["siglip2_864_only"]), rulers)
    clip_single_panel = branch_metrics(exp_of(oof_probs["old_clip_only"]), rulers)
    seg_report = {
        "siglip2_seg_aes": sig_seg_panel,
        "clip_seg_aes_6b": clip_seg_panel,
        "paired_sig_vs_clip": {
            key: paired_event_diff(sig_seg_panel[key], clip_seg_panel[key])
            for key in ("sim088_all", "sim088_aes_1to3", "shallow_aes_1to3", "golden_all", "golden_gap_ge3")
        },
        "siglip2_single_head_864": sig_single_panel,
        "clip_single_head_6b": clip_single_panel,
        "between_segment_variance_share": between_segment_variance_share(
            sig_seg_scores, event_tr, seg_tr, train_events
        ),
        "clip_between_segment_variance_share": between_segment_variance_share(
            clip_seg_scores, event_tr, seg_tr, train_events
        ),
        "siglip2_single_head_between_segment_variance_share": results["siglip2_864_only"][
            "between_segment_variance_share"
        ],
        "spec": (
            "BalancedSegmentSampler; Linear(1152,1,bias=False); AdamW lr=1e-3 wd=1.0; "
            "800 steps x 256 pairs; 2/3 seeds"
        ),
    }

    paired_vs = {}
    for name in fusion_methods:
        paired_vs[name] = {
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
            for ref in REFERENCES + C1_REFERENCES
        }

    reference_panels = {
        panel: max(results[ref][panel]["event_macro"] for ref in GATE_REFERENCES)
        for panel in ("shallow_aes_1to3", "golden_all")
    }
    gates = {}
    for name in fusion_methods:
        if not name.endswith("_prog10"):
            continue
        vs_iter3 = paired_vs[name]["vs_iter3_ea_clean_prog10"]["ap_ge3"]
        vs_iter4 = paired_vs[name]["vs_iter4_1_v2bal_prog10"]["ap_ge3"]
        shallow = results[name]["shallow_aes_1to3"]["event_macro"]
        golden = results[name]["golden_all"]["event_macro"]
        gates[name] = {
            "ap_ge3": results[name]["ap_ge3"],
            "ap3_above_threshold": bool(results[name]["ap_ge3"] > AP3_UPGRADE_THRESHOLD),
            "vs_iter3_ea_clean_prog10": {
                **vs_iter3,
                "ci_lower_above_zero": bool(vs_iter3["event_bootstrap95"][0] > 0.0),
            },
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
            "vs_c1_origjoint_segaes_orig_prog10_ap3": paired_vs[name][
                "vs_c1_origjoint_segaes_orig_prog10"
            ]["ap_ge3"],
            "vs_c1_origjoint_segaes_dec_prog10_ap3": paired_vs[name][
                "vs_c1_origjoint_segaes_dec_prog10"
            ]["ap_ge3"],
            "pass_all": bool(
                results[name]["ap_ge3"] > AP3_UPGRADE_THRESHOLD
                and vs_iter3["event_bootstrap95"][0] > 0.0
                and vs_iter4["event_bootstrap95"][0] > 0.0
                and shallow >= reference_panels["shallow_aes_1to3"]
                and golden >= reference_panels["golden_all"]
            ),
        }
    best_method = max(
        (name for name in fusion_methods if name.endswith("_prog10")),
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
    peak_rss_gb = max(float(memory.rss), float(getattr(memory, "peak_wset", 0.0))) / 1e9
    report = {
        "experiment": "iter7_siglip2_naflex_20261128",
        "scope": "v2 train 14 events 3-fold OOF with nested inner-2-fold event CV; val and test strictly untouched",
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
            "block_scaling": {
                "dino": "unit * sqrt(384)",
                "clip": "unit * sqrt(768)",
                "siglip2": "unit * sqrt(768) for fair same-norm single-tower comparison",
                "siglip2_sqrtD_diagnostic": "unit * sqrt(1152)",
                "joint_siglip2": "concat([dino_blk, siglip2_blk]) / sqrt(2)",
                "joint_clip_siglip2": "concat([dino_blk, clip_blk, siglip2_blk]) / sqrt(3)",
            },
            "single_blocks": {name: int(block.shape[1]) for name, block in single_blocks.items()},
            "fusion_global_dims": {
                "i7_sig864_v2bal": int(j_sig864_scaled.shape[1]),
                "i7_sig864_segaes": int(j_sig864_scaled.shape[1]),
                "i7_hybrid_vl_segaes": int(j_hybrid_scaled.shape[1]),
            },
        },
        "input_fingerprints": {
            "native_siglip2_identity": digest(args.native_siglip2 / "identity.json"),
            "native_siglip2_complete": digest(args.native_siglip2 / "complete.json"),
            "iter6b_branch_cache": digest(args.iter6b_dir / "iter6b_branch_cache.npz"),
            "iter6_combined_oof": digest(args.iter6_combined_dir / "oof_iter6_combined_probs.npz"),
        },
        "reproduction_gate": {
            "max_abs_error": repro_errors,
            "threshold": 1e-6,
            "reference": {
                "iter4": str(args.iter4_dir / "oof_iter4_1_probs.npz"),
                "iter6_combined": str(args.iter6_combined_dir / "oof_iter6_combined_probs.npz"),
            },
        },
        "single_image_comparison": single_cmp,
        "single_image_paired": single_paired,
        "cosine_band_accuracy": {
            "definition": "tiers >= 3 同段跨门槛对，按 DINO 余弦五分带的事件内准确率（等分记 0.5）",
            "bands": band_panel,
        },
        "siglip2_seg_aes": seg_report,
        "methods": results,
        "fusion_paired_vs_references": paired_vs,
        "gate": gate,
        "provenance": {
            "script_sha256": digest(Path(__file__)),
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "peak_rss_gb": peak_rss_gb,
            "peak_vram_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
            "peak_vram_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
        },
    }
    write_json(args.out / "report.json", sanitize_json(report))

    print("\n=== SINGLE-IMAGE FOUR-TIER HEADS (v2 train 14-event OOF) ===", flush=True)
    for name, row in single_cmp.items():
        print(
            f"  {name:28s} dim={row['dim']:4d} AP>=3={row['ap_ge3']:.4f} AP>=1={row['ap_ge1']:.4f} "
            f"Rec4={row['balanced_recall_4tier']:.4f} Sim1-3={row['sim088_aes_1to3']:.4f} "
            f"Golden={row['golden_all']:.4f}",
            flush=True,
        )

    print("\n=== COSINE BAND ACCURACY (tiers>=3 within-segment cross-threshold pairs) ===", flush=True)
    for name in single_methods + fusion_methods:
        bands = band_panel[name]
        rendered = " ".join(
            f"{key}:{(band['accuracy'] if band['accuracy'] is not None else float('nan')):.4f}"
            for key, band in bands.items()
        )
        print(f"  {name:36s} {rendered}", flush=True)

    print("\n=== SIGLIP2 SEG AES vs CLIP SEG AES (6B) ===", flush=True)
    for tag, panel in (("sig_seg_aes", sig_seg_panel), ("clip_seg_aes", clip_seg_panel)):
        print(
            f"  {tag:14s} Sim088={panel['sim088_all']['event_macro']:.4f} "
            f"Sim1-3={panel['sim088_aes_1to3']['event_macro']:.4f} "
            f"Shal1-3={panel['shallow_aes_1to3']['event_macro']:.4f} "
            f"Golden={panel['golden_all']['event_macro']:.4f} "
            f"GoldenG3={panel['golden_gap_ge3']['event_macro']:.4f}",
            flush=True,
        )
    for key, diff in seg_report["paired_sig_vs_clip"].items():
        print(f"  sig - clip {key:18s}: {diff['mean']:+.4f} {diff['event_bootstrap95']}", flush=True)
    print(
        f"  seg variance share: sig={seg_report['between_segment_variance_share']:.4f} "
        f"clip={seg_report['clip_between_segment_variance_share']:.4f} "
        f"sig_single={seg_report['siglip2_single_head_between_segment_variance_share']:.4f}",
        flush=True,
    )

    print("\n=== ITERATION 7 FUSION SUMMARY ===", flush=True)
    hdr = (
        f"{'Method':38s} | {'AP>=3':6s} | {'AP>=1':6s} | {'Rec4':6s} | {'Shal13':6s} "
        f"| {'Golden':6s} | {'@12.5':6s} | {'@25':6s} | {'@50':6s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for name in methods:
        row = results[name]
        budget = row["budget_fixed_budget_ge3"]
        print(
            f"{name:38s} | {row['ap_ge3']:.4f} | {row['ap_ge1']:.4f} | {row['balanced_recall_4tier']:.4f} "
            f"| {row['shallow_aes_1to3']['event_macro']:.4f} | {row['golden_all']['event_macro']:.4f} "
            f"| {budget['0.125']['precision_macro']:.4f} | {budget['0.25']['precision_macro']:.4f} "
            f"| {budget['0.5']['precision_macro']:.4f}",
            flush=True,
        )

    print("\n=== PAIRED AP>=3 VS REFERENCES (95% event bootstrap CI) ===", flush=True)
    for name in fusion_methods:
        d3 = paired_vs[name]["vs_iter3_ea_clean_prog10"]["ap_ge3"]
        d4 = paired_vs[name]["vs_iter4_1_v2bal_prog10"]["ap_ge3"]
        d1 = paired_vs[name]["vs_c1_origjoint_segaes_orig_prog10"]["ap_ge3"]
        d2 = paired_vs[name]["vs_c1_origjoint_segaes_dec_prog10"]["ap_ge3"]
        print(
            f"  {name:38s} vs_iter3={d3['mean']:+.4f} {d3['event_bootstrap95']} "
            f"| vs_iter4.1={d4['mean']:+.4f} {d4['event_bootstrap95']} "
            f"| vs_c1_orig={d1['mean']:+.4f} | vs_c1_dec={d2['mean']:+.4f}",
            flush=True,
        )

    print("\n=== PRE-REGISTERED OPEN-VAL GATE (Prog10 AP>=3 > 0.235) ===", flush=True)
    print(f"  best candidate by AP>=3: {best_method} ({results[best_method]['ap_ge3']:.4f})", flush=True)
    for name, entry in gates.items():
        print(
            f"  {name:38s} AP>=3={entry['ap_ge3']:.4f} pass={entry['pass_all']} "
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
        f"  resources: peak RSS={peak_rss_gb:.2f} GB, "
        f"peak VRAM={report['provenance']['peak_vram_allocated_gb']:.2f} GB, "
        f"elapsed={report['provenance']['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
