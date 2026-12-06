"""FGAesQ 成对模式与诊断：登记见 EXECUTION-LOG 2026-11-12「FGAesQ 零样本」与 2026-11-17 执行前补充。

成对模式 = 官方成组推理的单对步骤（DiffToken：两图对齐、按 32 px 块 SSIM 差异挑选不同区域的全分辨率块，种子由对
标识决定），在被评的同一批对（同段 cos≥0.88 跨档对 + v2 train golden 盲评异星对）上逐对前向、比较两图分数；不做
组内均值聚合，只作诊断，不进入 AP/融合。另对单图 joint 头、clipiqa+、FGAesQ 逐图（4 次抽样均值 / 第 0 次抽样）与
成对模式统一报：团内跨档对（全体、1–3★ 之间、含 0★、余弦分带）、golden（星差 1/2/≥3）事件宏平均准确率，
以及相对单图头与 clipiqa+ 的事件配对差。只读 train 事件，不打开 val/test。
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "audit"))
sys.path.insert(0, str(ROOT))
from photodb_paths import ANNOTATION_ROOT, AUDIT_PIPELINE_ROOT, TRAIN_PIPELINE_ROOT  # noqa: E402
import rating_baseline as rb
from evaluation_protocol import digest, write_json
from fgaesq_score import DEFAULT_REPO, DEFAULT_WEIGHTS, forward, load_model, make_preprocessor, provenance, read_preview
from golden_label_check import pair_rows, read_groups
from scene_comparator import segments_of, similar_edges
from within_scene_audit import baseline_oof

GATE = dict(pair_accuracy=0.58, golden_accuracy=0.60)
BANDS = ((0.88, 0.92), (0.92, 0.95), (0.95, 0.98), (0.98, 1.01))
BOOTSTRAP_SEED = 20261111
CLIPIQA = AUDIT_PIPELINE_ROOT / "zero_shot_20261111/scores_train/scores.npz"


class PairDataset(Dataset):
    """官方成对预处理（process_similarity_pair，对标识定种子）；记录是否落入官方异常回退。"""

    def __init__(self, repo: Path, cache: Path, pairs: list[tuple[str, str]], pos_embed: torch.Tensor):
        self.repo, self.cache, self.pairs, self.pos_embed = repo, cache, pairs, pos_embed
        self.preprocessor = None

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        if self.preprocessor is None:
            self.preprocessor = make_preprocessor(self.repo, self.pos_embed, "similarity")
        first, second = self.pairs[index]
        images = read_preview(self.cache, first), read_preview(self.cache, second)
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            p1, e1, m1, p2, e2, m2 = self.preprocessor.process_similarity_pair(*images, is_train=False,
                pair_id=f"{first}_{second}")
        fallback = "failed" in captured.getvalue()
        return index, torch.stack((p1, p2)), torch.stack((e1, e2)), torch.stack((m1, m2)), fallback


def score_pairs(args, pairs: list[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray, float]:
    """逐对前向，返回 [n,2] 分数与回退标记。"""
    model, _ = load_model(args.repo, args.weights, "cuda")
    pos_embed = model.clip_model.visual.positional_embedding.detach().cpu().unsqueeze(0)
    loader = DataLoader(PairDataset(args.repo, args.previews, pairs, pos_embed), batch_size=args.batch,
        num_workers=args.workers, persistent_workers=args.workers > 0)
    values = np.full((len(pairs), 2), np.nan)
    fallback = np.zeros(len(pairs), dtype=bool)
    started = time.monotonic()
    for step, (index, patches, positions, masks, flags) in enumerate(loader):
        size = patches.shape[0]
        flat = lambda tensor: tensor.reshape(size * 2, *tensor.shape[2:])
        values[index.numpy()] = forward(model, flat(patches), flat(positions), flat(masks), "cuda").reshape(size, 2)
        fallback[index.numpy()] = flags.numpy()
        if step % 50 == 0:
            print(f"pairs {int(np.isfinite(values[:, 0]).sum())}/{len(pairs)} {time.monotonic() - started:.0f}s", flush=True)
    if not np.isfinite(values).all():
        raise ValueError("成对分数缺失或非有限")
    return values, fallback, time.monotonic() - started


def macro(correct: np.ndarray, owner: np.ndarray) -> dict:
    """事件宏平均与合并准确率、逐事件值。"""
    by_event = dict((event, float(correct[owner == event].mean())) for event in sorted(set(owner.tolist())))
    return {"pairs": int(len(correct)), "pooled": float(correct.mean()) if len(correct) else float("nan"),
        "event_macro": float(np.mean(list(by_event.values()))) if by_event else float("nan"), "by_event": by_event}


def interval(values: np.ndarray) -> list[float]:
    """事件重采样均值的 95% 区间。"""
    samples = np.random.default_rng(BOOTSTRAP_SEED).choice(values, size=(10000, len(values))).mean(axis=1)
    return np.quantile(samples, (0.025, 0.975)).tolist()


def paired_difference(candidate: dict, reference: dict) -> dict:
    """同事件准确率差的均值、事件 bootstrap 区间与为正事件数。"""
    events = sorted(set(candidate["by_event"]) & set(reference["by_event"]))
    diff = np.array([candidate["by_event"][event] - reference["by_event"][event] for event in events])
    return {"mean": float(diff.mean()), "event_bootstrap95": interval(diff), "positive_events": int((diff > 0).sum()),
        "events": len(events)}


def correctness(margin: np.ndarray) -> np.ndarray:
    """方向正确记 1、相等记 0.5。"""
    return np.where(margin == 0, 0.5, (margin > 0).astype(float))


def main() -> int:
    """构造与 zero_shot_eval 相同的对，跑成对模式（可续跑），统一报诊断。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single", type=Path, required=True, help="fgaesq_score.py 输出目录")
    parser.add_argument("--previews", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=ANNOTATION_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--pair-limit", type=int, default=0)
    args = parser.parse_args()
    inputs = argparse.Namespace(photos=AUDIT_PIPELINE_ROOT / "m3_pairs_v2_20260924b/photos.csv",
        split_json=ROOT / "data/split-v2-20260924.json", features=TRAIN_PIPELINE_ROOT / "recovery_work/corrected_features.npz",
        local=TRAIN_PIPELINE_ROOT / "recovery_work/rescored_lora_v2/scores.csv",
        global_scores=TRAIN_PIPELINE_ROOT / "recovery_work/corrected_rank/clip_scores.csv")
    metadata, fingerprints, features, _ = rb.load_inputs(inputs)
    tiers = np.array([min(int(metadata[fp]["rating_raw"]), 3) for fp in fingerprints])
    event_of = np.array([metadata[fp]["event"] for fp in fingerprints])
    split_of = np.array([metadata[fp]["split"] for fp in fingerprints])
    segment_key = np.array([metadata[fp]["event"] + "|" + metadata[fp]["seg_id"] for fp in fingerprints])
    position = dict((fingerprint, index) for index, fingerprint in enumerate(fingerprints))
    train_indices = np.flatnonzero(split_of == "train")
    train_events = sorted(set(event_of[train_indices].tolist()),
        key=lambda event: hashlib.sha256(("20260926:" + event).encode()).hexdigest())
    left, right, cosine = similar_edges(segments_of(train_indices, segment_key), features["dino"] / np.sqrt(384))
    cross = tiers[left] != tiers[right]
    left, right, cosine = left[cross], right[cross], cosine[cross]
    golden = pair_rows(read_groups(args.dataset), position, event_of, set(train_events))

    def load_column(path: Path, column: str) -> np.ndarray:
        values = np.full(len(fingerprints), np.nan)
        with np.load(path, allow_pickle=False) as cached:
            for index, fingerprint in enumerate(cached["fingerprints"].tolist()):
                values[position[fingerprint]] = cached[column][index] if cached[column].ndim == 1 else cached[column][index, 0]
        if np.isnan(values[train_indices]).any():
            raise ValueError(f"train 分数不完整: {path} {column}")
        return values

    wanted = set()
    for i, j in zip(left.tolist(), right.tolist()):
        wanted.add(tuple(sorted((fingerprints[i], fingerprints[j]))))
    for row in golden:
        wanted.add(tuple(sorted((fingerprints[row["winner"]], fingerprints[row["loser"]]))))
    pairs = sorted(wanted)
    if args.pair_limit:
        pairs = pairs[:args.pair_limit]
    args.out.mkdir(parents=True, exist_ok=True)
    cache_path = args.out / "pair_scores.npz"
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            if [tuple(pair) for pair in cached["pairs"].tolist()] != pairs:
                raise ValueError("续跑对集合不一致")
            values, fallback, seconds = cached["scores"], cached["fallback"], float(cached["seconds"])
    else:
        values, fallback, seconds = score_pairs(args, pairs)
        np.savez(cache_path, pairs=np.array(pairs), scores=values, fallback=fallback, seconds=seconds)
    probabilities = baseline_oof(features, tiers, event_of, train_events)
    single = {"single_image_joint": probabilities @ np.arange(4.0), "clipiqa+": load_column(CLIPIQA, "clipiqa+"),
        "fgaesq": load_column(args.single / "scores.npz", "fgaesq"), "fgaesq_draw0": load_column(args.single / "draws.npz", "draws")}
    lookup = dict()
    for (first, second), (a, b) in zip(pairs, values.tolist()):
        lookup[(position[first], position[second])] = a - b
        lookup[(position[second], position[first])] = b - a

    def margins(name: str, winners: np.ndarray, losers: np.ndarray) -> np.ndarray:
        if name == "fgaesq_pair":
            return np.array([lookup.get((w, l), np.nan) for w, l in zip(winners.tolist(), losers.tolist())])
        return single[name][winners] - single[name][losers]

    high = np.where(tiers[left] > tiers[right], left, right)
    low = np.where(tiers[left] > tiers[right], right, left)
    owner = event_of[left]
    nonzero = (tiers[left] >= 1) & (tiers[right] >= 1)
    golden_winner = np.array([row["winner"] for row in golden])
    golden_loser = np.array([row["loser"] for row in golden])
    golden_event = np.array([row["event"] for row in golden])
    golden_gap = np.array([row["gap"] for row in golden])
    report = {"registration": "EXECUTION-LOG 2026-11-12 FGAesQ 零样本 + 2026-11-17 执行前补充", "gate": GATE,
        "edges": int(len(left)), "golden_pairs": len(golden), "unique_pairs": len(pairs), "pair_limit": args.pair_limit,
        "pair_fallbacks": int(fallback.sum()), "pair_seconds": round(seconds, 1),
        "input_sha256": dict((str(path), digest(path)) for path in (args.single / "scores.npz", args.single / "draws.npz",
            CLIPIQA, inputs.photos, inputs.features, Path(__file__), ROOT / "train/fgaesq_score.py")),
        "provenance": provenance(args.repo, args.weights), "scores": dict()}
    names = list(single) + ["fgaesq_pair"]
    for name in names:
        margin = margins(name, high, low)
        covered = np.isfinite(margin)
        correct = correctness(np.nan_to_num(margin))
        entry = {"within_scene": macro(correct[covered], owner[covered]),
            "within_1to3": macro(correct[covered & nonzero], owner[covered & nonzero]),
            "within_with0": macro(correct[covered & ~nonzero], owner[covered & ~nonzero]), "bands": dict(), "golden": dict()}
        entry["within_scene"]["event_bootstrap95"] = interval(np.array(list(entry["within_scene"]["by_event"].values())))
        for low_cos, high_cos in BANDS:
            band = covered & (cosine >= low_cos) & (cosine < high_cos)
            entry["bands"][f"{low_cos:.2f}-{min(high_cos, 1.0):.2f}"] = macro(correct[band], owner[band])
        golden_margin = margins(name, golden_winner, golden_loser)
        golden_covered = np.isfinite(golden_margin)
        golden_correct = correctness(np.nan_to_num(golden_margin))
        for label, subset in (("all", golden_covered), ("gap1", golden_covered & (golden_gap == 1)),
                ("gap2", golden_covered & (golden_gap == 2)), ("gap3plus", golden_covered & (golden_gap >= 3))):
            entry["golden"][label] = macro(golden_correct[subset], golden_event[subset])
        entry["passes_gate"] = bool(name != "single_image_joint"
            and entry["within_scene"]["event_macro"] >= GATE["pair_accuracy"]
            and entry["within_scene"]["event_bootstrap95"][0] > 0.5
            and entry["golden"]["all"]["event_macro"] >= GATE["golden_accuracy"])
        report["scores"][name] = entry
    for name in names:
        entry = report["scores"][name]
        entry["differences"] = dict()
        for reference in ("single_image_joint", "clipiqa+"):
            if reference == name:
                continue
            entry["differences"][reference] = dict((part, paired_difference(entry[part] if part != "golden" else entry["golden"]["all"],
                report["scores"][reference][part] if part != "golden" else report["scores"][reference]["golden"]["all"]))
                for part in ("within_scene", "within_1to3", "golden"))
        ws, g = entry["within_scene"], entry["golden"]
        print(f"{name:20s} within {ws['event_macro']:.4f} [{ws['event_bootstrap95'][0]:.3f},{ws['event_bootstrap95'][1]:.3f}] "
            f"1-3 {entry['within_1to3']['event_macro']:.4f} with0 {entry['within_with0']['event_macro']:.4f} "
            f"bands {' '.join(f'{v['event_macro']:.3f}' for v in entry['bands'].values())} "
            f"golden {g['all']['event_macro']:.4f} (g1 {g['gap1']['event_macro']:.3f} g2 {g['gap2']['event_macro']:.3f} "
            f"g3+ {g['gap3plus']['event_macro']:.3f}) gate {entry['passes_gate']}", flush=True)
    write_json(args.out / "report.json", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
