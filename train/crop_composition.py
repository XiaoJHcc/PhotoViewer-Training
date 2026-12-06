"""自建构图评价器：FGAesthetics 裁剪子集人工取景偏好（去外延混杂）训练 → 本库 train 事件零样本（登记 EXECUTION-LOG 2026-11-17）。

两域同一输入路径：保持宽高比，先缩到长边 256（细节均衡，裁剪大小不再表现为清晰度差异），再放大到长边 448（16 的倍数），
冻结 DINOv3-S fp32 取原生网格 patch；原生网格上算 5 通道关系图（同 layout_map_probe 定义）+ 16 通道全局主成分内容投影，
再按归一化坐标重采样到 24×24；位置置换对照在重采样前打乱 token；另存单位化平均 token。评价器逐图打分，成对 logit =
s_i − s_j + β·log(面积比)，β 吸收“取景更宽者胜”的外延偏好。正对照在裁剪 test 上只用 s 判读；候选臂 rc / r 的本库逐图分数
写 scores.npz 交 zero_shot_eval.py，对照臂写 controls.npz；诊断与 fgaesq_pair_eval 同口径另加焦段分组。不打开 val/test 事件。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "audit"))
sys.path.insert(0, str(ROOT))
from photodb_paths import ANNOTATION_ROOT, AUDIT_PIPELINE_ROOT, EXTERNAL_DATASET_ROOT, PHOTOS_DB, TRAIN_PIPELINE_ROOT  # noqa: E402
from evaluation_protocol import digest, write_json

CROP_ROOT = EXTERNAL_DATASET_ROOT / "FGAesthetics"
MODEL_DIR = Path.home() / ".cache/modelscope/hub/models/facebook/dinov3-vits16-pretrain-lvd1689m"
DETAIL, LONG, OUT_GRID, COMPONENTS, RELATION = 256, 448, 24, 16, 5
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
ARMS = ("rc", "r", "rc_plain", "shuffle", "content")
CANDIDATES = ("rc", "r")
SEEDS = (0, 1, 2)
STEPS, BATCH, WIDTH, LEARNING_RATE, DECAY, WARMUP = 3000, 256, 32, 1e-3, 1e-2, 100
CONFIDENT, MATCHED = 0.2, (0.8, 1.25)
PCA_IMAGES, PCA_TOKENS, PCA_SEED, SHUFFLE_SEED, BOOTSTRAP_SEED = 1500, 200, 20261117, 20261117, 20261111
GATE_CONTROL = dict(matched_accuracy=0.60)


def crop_key(series: str, index: str) -> str:
    """标签行里的组号/序号 → 图像文件名主干。"""
    return f"{int(series):06d}-{int(index):02d}"


def read_labels(split: str) -> list[tuple[str, str, float]]:
    """官方裁剪对：(图 i, 图 j, P(i 优于 j))。"""
    rows = []
    for line in (CROP_ROOT / f"label/label/crop_{split}.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            series, first, second, probability = line.split()[:4]
            rows.append((crop_key(series, first), crop_key(series, second), float(probability)))
    return rows


def equalize(image: Image.Image) -> np.ndarray:
    """细节均衡：缩到长边 DETAIL，再放大到长边 LONG（两边取 16 的倍数），保持宽高比。"""
    width, height = image.size
    scale = DETAIL / max(width, height)
    if scale < 1:
        image = image.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.LANCZOS)
    width, height = image.size
    scale = LONG / max(width, height)
    size = (max(16, round(width * scale / 16) * 16), max(16, round(height * scale / 16) * 16))
    return np.asarray(image.resize(size, Image.BICUBIC).convert("RGB"), dtype=np.uint8)


class ImageDataset(Dataset):
    """裁剪 JPG 或本库预览（核验哈希）→ 细节均衡后的 uint8 数组。"""

    def __init__(self, items: list[tuple[str, str]], previews: Path):
        self.items, self.previews = items, previews

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        kind, key = self.items[index]
        if kind == "crop":
            with Image.open(CROP_ROOT / f"crop/crop-img/img/{key}.jpg") as image:
                array = equalize(image.convert("RGB"))
        else:
            from fgaesq_score import read_preview
            array = equalize(read_preview(self.previews, key))
        return index, torch.from_numpy(array.copy())


@torch.no_grad()
def unit_tokens(model, pixels: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """[H,W,3] uint8 → 单位化原生网格 patch token [T,384] 与网格尺寸。"""
    height, width = pixels.shape[0] // 16, pixels.shape[1] // 16
    mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1)
    batch = (pixels.cuda().permute(2, 0, 1)[None].float() / 255 - mean) / std
    hidden = model(pixel_values=batch).last_hidden_state[0, -height * width:].float()
    return hidden / hidden.norm(dim=-1, keepdim=True).clamp_min(1e-6), height, width


@torch.no_grad()
def relation_maps(unit: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """单图 [T,D] → [5,H,W]：显著度、前三主成分投影（与显著度同号）、相邻边界强度（同 layout_map_probe）。"""
    mean = unit.mean(0)
    rarity = 1 - unit @ mean
    centered = unit - mean
    values, vectors = torch.linalg.eigh(centered.T @ centered / len(unit))
    total = values.clamp_min(0).sum().clamp_min(1e-12)
    projection = centered @ vectors[:, -3:].flip(-1) / total.sqrt()
    sign = torch.sign((projection * (rarity - rarity.mean())[:, None]).sum(0))
    sign[sign == 0] = 1
    projection = projection * sign
    field = unit.view(height, width, -1)
    horizontal = 1 - (field[:, :-1] * field[:, 1:]).sum(-1)
    vertical = 1 - (field[:-1] * field[1:]).sum(-1)
    boundary = torch.zeros((height, width), device=unit.device)
    counts = torch.zeros((height, width), device=unit.device)
    boundary[:, :-1] += horizontal
    boundary[:, 1:] += horizontal
    boundary[:-1, :] += vertical
    boundary[1:, :] += vertical
    counts[:, :-1] += 1
    counts[:, 1:] += 1
    counts[:-1, :] += 1
    counts[1:, :] += 1
    boundary = boundary / counts.clamp_min(1)
    return torch.cat((rarity.view(1, height, width), projection.T.reshape(3, height, width), boundary[None]), 0)


@torch.no_grad()
def describe(unit: torch.Tensor, height: int, width: int, pca_mean: torch.Tensor, pca_vectors: torch.Tensor) -> torch.Tensor:
    """关系图 + 内容投影，按归一化坐标重采样到 [21,24,24]。"""
    content = ((unit - pca_mean) @ pca_vectors).T.reshape(COMPONENTS, height, width)
    maps = torch.cat((relation_maps(unit, height, width), content), 0)[None]
    return F.interpolate(maps, size=(OUT_GRID, OUT_GRID), mode="bilinear", align_corners=False, antialias=True)[0]


def extract(args, items: list[tuple[str, str]], fitting: list[int]) -> dict:
    """两遍：先在裁剪 train 图样本上拟合全局主成分，再逐图提描述（真实 / 置换）与平均 token。"""
    from transformers import AutoModel
    model = AutoModel.from_pretrained(args.model_dir, local_files_only=True).cuda().eval()
    loader = lambda subset: DataLoader(torch.utils.data.Subset(ImageDataset(items, args.previews), subset),
        batch_size=None, num_workers=args.workers)
    rng = np.random.default_rng(PCA_SEED)
    collected = []
    for index, pixels in loader(fitting):
        unit, _, _ = unit_tokens(model, pixels)
        pick = rng.choice(len(unit), size=min(PCA_TOKENS, len(unit)), replace=False)
        collected.append(unit[torch.from_numpy(pick).cuda()])
    sample = torch.cat(collected)
    pca_mean = sample.mean(0)
    values, vectors = torch.linalg.eigh((sample - pca_mean).T @ (sample - pca_mean) / len(sample))
    pca_vectors = vectors[:, -COMPONENTS:].flip(-1)
    explained = (values[-COMPONENTS:].sum() / values.clamp_min(0).sum()).item()
    total = len(items)
    maps = np.empty((total, RELATION + COMPONENTS, OUT_GRID, OUT_GRID), dtype=np.float16)
    shuffled = np.empty_like(maps)
    mean_token = np.empty((total, 384), dtype=np.float16)
    grid = np.empty((total, 2), dtype=np.int16)
    started = time.monotonic()
    for step, (index, pixels) in enumerate(loader(list(range(total)))):
        unit, height, width = unit_tokens(model, pixels)
        maps[index] = describe(unit, height, width, pca_mean, pca_vectors).half().cpu().numpy()
        permutation = torch.from_numpy(np.random.default_rng([SHUFFLE_SEED, index]).permutation(len(unit))).cuda()
        shuffled[index] = describe(unit[permutation], height, width, pca_mean, pca_vectors).half().cpu().numpy()
        mean_token[index] = unit.mean(0).half().cpu().numpy()
        grid[index] = (height, width)
        if step % 2000 == 0:
            print(f"described {step}/{total} {time.monotonic() - started:.0f}s", flush=True)
    return {"maps": maps, "shuffled": shuffled, "mean_token": mean_token, "grid": grid,
        "pca_explained": np.array(explained), "pca_vectors": pca_vectors.cpu().numpy(), "pca_mean": pca_mean.cpu().numpy()}


class MapScorer(nn.Module):
    """逐图打分小卷积网：描述通道 + 坐标 → 三层 3×3 卷积 → 1×1 降到 8 → 保留 6×6 位置展平 → 线性。"""

    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels + 2, WIDTH, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(WIDTH, WIDTH, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(WIDTH, WIDTH, 3, padding=1), nn.GELU(),
            nn.Conv2d(WIDTH, 8, 1), nn.GELU(), nn.Flatten(), nn.Dropout(0.1))
        self.head = nn.Linear(8 * 6 * 6, 1)
        axis = (torch.arange(OUT_GRID).float() + 0.5) / OUT_GRID - 0.5
        self.register_buffer("coordinates", torch.stack(torch.meshgrid(axis, axis, indexing="ij"))[None])

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """返回每张图的标量分数。"""
        stacked = torch.cat((inputs, self.coordinates.expand(len(inputs), -1, -1, -1)), 1)
        return self.head(self.body(stacked)).squeeze(-1)


class ContentScorer(nn.Module):
    """平均 token → 小 MLP（只有“是什么”，没有“在哪里”）。"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(384, WIDTH), nn.GELU(), nn.Dropout(0.1), nn.Linear(WIDTH, 1))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """返回每张图的标量分数。"""
        return self.net(inputs).squeeze(-1)


def arm_inputs(arm: str, descriptors: dict, crop_train_rows: np.ndarray) -> torch.Tensor:
    """按臂取输入并用裁剪 train 图（无标签）逐通道标准化，放到 GPU。"""
    if arm == "content":
        data = descriptors["mean_token"].astype(np.float32)
        mean, std = data[crop_train_rows].mean(0), data[crop_train_rows].std(0) + 1e-6
        return torch.from_numpy((data - mean) / std).cuda()
    source = descriptors["shuffled"] if arm == "shuffle" else descriptors["maps"]
    channels = RELATION if arm == "r" else RELATION + COMPONENTS
    data = torch.from_numpy(source[:, :channels]).cuda().float()
    fitting = data[torch.from_numpy(crop_train_rows).cuda()]
    mean = fitting.mean((0, 2, 3), keepdim=True)
    std = fitting.std((0, 2, 3), keepdim=True) + 1e-6
    return ((data - mean) / std).half()


def train_arm(arm: str, inputs: torch.Tensor, pairs: dict, seed: int) -> tuple[nn.Module, float]:
    """固定步数成对软标签训练；返回模型与学到的 β（rc_plain 恒 0）。"""
    torch.manual_seed(seed)
    model = (ContentScorer() if arm == "content" else MapScorer(inputs.shape[1])).cuda()
    beta = nn.Parameter(torch.zeros((), device="cuda"))
    parameters = list(model.parameters()) + ([beta] if arm != "rc_plain" else [])
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=DECAY)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / WARMUP))
    generator = torch.Generator(device="cuda").manual_seed(seed)
    first, second, target, ratio = (pairs[name] for name in ("first", "second", "target", "log_ratio"))
    model.train()
    for _ in range(STEPS):
        pick = torch.randint(len(first), (BATCH,), device="cuda", generator=generator)
        scores = model(inputs[torch.cat((first[pick], second[pick]))].float())
        logit = scores[:BATCH] - scores[BATCH:] + beta * ratio[pick]
        loss = F.binary_cross_entropy_with_logits(logit, target[pick])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    return model.eval(), float(beta.detach())


@torch.no_grad()
def score_all(model: nn.Module, inputs: torch.Tensor) -> np.ndarray:
    """逐块给全部行打分。"""
    return np.concatenate([model(inputs[start:start + 2048].float()).cpu().numpy() for start in range(0, len(inputs), 2048)])


def pair_table(labels: list, row_of: dict, area: np.ndarray) -> dict:
    """裁剪对 → 行号、目标、对数面积比、组号（缺描述的对剔除）。"""
    kept = [(row_of[a], row_of[b], p, a[:6]) for a, b, p in labels if a in row_of and b in row_of]
    first = np.array([k[0] for k in kept])
    second = np.array([k[1] for k in kept])
    return {"first": first, "second": second, "target": np.array([k[2] for k in kept]),
        "log_ratio": np.log(area[first] / area[second]), "series": np.array([k[3] for k in kept])}


def control_accuracy(score: np.ndarray, table: dict) -> dict:
    """只用 s 判裁剪对：高置信全部与面积相近子集；正确按 p>0.5，平分记 0.5。"""
    confident = np.abs(table["target"] - 0.5) >= CONFIDENT
    ratio = np.exp(table["log_ratio"])
    matched = confident & (ratio >= MATCHED[0]) & (ratio <= MATCHED[1])
    margin = (score[table["first"]] - score[table["second"]]) * np.sign(table["target"] - 0.5)
    correct = np.where(margin == 0, 0.5, (margin > 0).astype(float))
    return {"confident": float(correct[confident].mean()), "matched": float(correct[matched].mean()),
        "n_confident": int(confident.sum()), "n_matched": int(matched.sum()), "correct": correct, "mask_matched": matched}


def series_bootstrap(first: dict, second: dict, series: np.ndarray) -> list[float]:
    """同一批面积相近高置信对上两臂准确率差，以组为单位重采样的 95% 区间。"""
    mask = first["mask_matched"]
    diff = (first["correct"] - second["correct"])[mask]
    owner = series[mask]
    groups = sorted(set(owner.tolist()))
    sums = np.array([diff[owner == g].sum() for g in groups])
    counts = np.array([(owner == g).sum() for g in groups])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    pick = rng.integers(len(groups), size=(5000, len(groups)))
    samples = sums[pick].sum(1) / counts[pick].sum(1)
    return np.quantile(samples, (0.025, 0.975)).tolist()


def fgaesq_reference(rows: list[str]) -> dict:
    """FGAesQ 官方逐图模式（原生 JPG、4 次定种子抽样均值）给裁剪图打分，作正对照上限参照。"""
    import random
    from fgaesq_score import DEFAULT_REPO, DEFAULT_WEIGHTS, draw_seed, forward, load_model, make_preprocessor
    model, _ = load_model(DEFAULT_REPO, DEFAULT_WEIGHTS, "cuda")
    preprocessor = make_preprocessor(DEFAULT_REPO, model.clip_model.visual.positional_embedding.detach().cpu().unsqueeze(0), "random")
    result = dict()
    for key in rows:
        with Image.open(CROP_ROOT / f"crop/crop-img/img/{key}.jpg") as image:
            image = image.convert("RGB")
            draws = []
            for draw in range(4):
                random.seed(draw_seed(key, draw))
                draws.append(preprocessor.process_image(image, is_train=False))
        patches, positions, masks = (torch.stack([d[k] for d in draws]) for k in range(3))
        result[key] = float(forward(model, patches, positions, masks, "cuda").mean())
    del model
    torch.cuda.empty_cache()
    return result


def diagnose(args, photo_rows: dict, arm_scores: dict) -> dict:
    """本库 train 事件：团内跨档对（全体/1–3★/含 0★/分带/焦段分组）与 golden，含相对单图头与 FGAesQ 的配对差。"""
    import rating_baseline as rb
    import fgaesq_pair_eval as fpe
    from golden_label_check import pair_rows, read_groups
    from scene_comparator import segments_of, similar_edges
    from within_scene_audit import baseline_oof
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
    high = np.where(tiers[left] > tiers[right], left, right)
    low = np.where(tiers[left] > tiers[right], right, left)
    owner = event_of[left]
    nonzero = tiers[low] >= 1
    database = sqlite3.connect(f"file:{Path(PHOTOS_DB).as_posix()}?mode=ro", uri=True)
    focal = dict((fp, (a or 0) * (b or 0)) for fp, a, b in database.execute("select fingerprint, focal_length, crop_factor from photos"))
    equivalent = np.array([focal.get(fp, 0.0) for fp in fingerprints])
    known = (equivalent[high] > 0) & (equivalent[low] > 0)
    spread = np.abs(np.log(np.where(known, equivalent[high], 1) / np.where(known, equivalent[low], 1)))
    golden = pair_rows(read_groups(args.dataset), position, event_of, set(train_events))
    golden_winner = np.array([row["winner"] for row in golden])
    golden_loser = np.array([row["loser"] for row in golden])
    golden_event = np.array([row["event"] for row in golden])
    golden_gap = np.array([row["gap"] for row in golden])
    full = dict()
    for name, values in arm_scores.items():
        column = np.full(len(fingerprints), np.nan)
        for fingerprint, value in zip(photo_rows["fingerprints"], values):
            column[position[fingerprint]] = value
        full[name] = column
    full["single_image_joint"] = baseline_oof(features, tiers, event_of, train_events) @ np.arange(4.0)
    column = np.full(len(fingerprints), np.nan)
    with np.load(TRAIN_PIPELINE_ROOT / "fgaesq_20261117/single/scores.npz", allow_pickle=False) as cached:
        for fingerprint, value in zip(cached["fingerprints"].tolist(), cached["fgaesq"].tolist()):
            column[position[fingerprint]] = value
    full["fgaesq"] = column
    report = dict()
    for name, score in full.items():
        correct = fpe.correctness(score[high] - score[low])
        subsets = {"within_scene": np.ones(len(correct), dtype=bool), "within_1to3": nonzero, "within_with0": ~nonzero,
            "focal_differs": known & (spread > math.log(1.1)), "focal_same": known & (spread <= math.log(1.1))}
        entry = dict((label, fpe.macro(correct[mask], owner[mask])) for label, mask in subsets.items())
        entry["within_scene"]["event_bootstrap95"] = fpe.interval(np.array(list(entry["within_scene"]["by_event"].values())))
        entry["bands"] = dict()
        for low_cos, high_cos in fpe.BANDS:
            band = (cosine >= low_cos) & (cosine < high_cos)
            entry["bands"][f"{low_cos:.2f}-{min(high_cos, 1.0):.2f}"] = fpe.macro(correct[band], owner[band])
        golden_correct = fpe.correctness(score[golden_winner] - score[golden_loser])
        entry["golden"] = dict((label, fpe.macro(golden_correct[mask], golden_event[mask])) for label, mask in (
            ("all", np.ones(len(golden), dtype=bool)), ("gap1", golden_gap == 1), ("gap2", golden_gap == 2), ("gap3plus", golden_gap >= 3)))
        report[name] = entry
    for name in full:
        report[name]["differences"] = dict()
        for reference in ("single_image_joint", "fgaesq"):
            if reference != name:
                report[name]["differences"][reference] = dict((part, fpe.paired_difference(
                    report[name][part] if part != "golden" else report[name]["golden"]["all"],
                    report[reference][part] if part != "golden" else report[reference]["golden"]["all"]))
                    for part in ("within_scene", "within_1to3", "golden"))
        entry = report[name]
        print(f"{name:20s} within {entry['within_scene']['event_macro']:.4f} 1-3 {entry['within_1to3']['event_macro']:.4f} "
            f"with0 {entry['within_with0']['event_macro']:.4f} focal-diff {entry['focal_differs']['event_macro']:.4f} "
            f"focal-same {entry['focal_same']['event_macro']:.4f} golden {entry['golden']['all']['event_macro']:.4f} "
            f"(g1 {entry['golden']['gap1']['event_macro']:.3f} g2 {entry['golden']['gap2']['event_macro']:.3f})", flush=True)
    return report


def main() -> int:
    """提描述（可续跑）→ 五臂三种子训练 → 裁剪正对照 → 本库逐图分数与诊断。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, default=AUDIT_PIPELINE_ROOT / "m3_pairs_v2_20260924b/photos.csv")
    parser.add_argument("--previews", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=ANNOTATION_ROOT)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    labels = dict((split, read_labels(split)) for split in ("train", "val", "test"))
    crop_keys = sorted(set(key for rows in labels.values() for a, b, _ in rows for key in (a, b)))
    native = dict()
    for key in crop_keys:
        with Image.open(CROP_ROOT / f"crop/crop-img/img/{key}.jpg") as image:
            native[key] = image.size
    crop_keys = [key for key in crop_keys if max(native[key]) >= DETAIL]
    with args.photos.open(encoding="utf-8-sig") as stream:
        photos = sorted(row["fingerprint"] for row in csv.DictReader(stream) if row["split"] == "train")
    items = [("crop", key) for key in crop_keys] + [("photo", fp) for fp in photos]
    row_of = dict((key, row) for row, (_, key) in enumerate(items))
    area = np.array([float(native[key][0] * native[key][1]) if kind == "crop" else 1.0 for kind, key in items])
    train_keys = sorted(set(key for a, b, _ in labels["train"] for key in (a, b) if key in row_of))
    crop_train_rows = np.array([row_of[key] for key in train_keys])
    identity = {"registration": "EXECUTION-LOG 2026-11-17 自建构图评价器：FGAesthetics 裁剪监督", "detail": DETAIL, "long": LONG,
        "grid": OUT_GRID, "components": COMPONENTS, "crop_images": len(crop_keys), "photos": len(photos),
        "model_dir": str(args.model_dir), "code_sha256": digest(Path(__file__)),
        "labels_sha256": dict((split, digest(CROP_ROOT / f"label/label/crop_{split}.txt")) for split in labels),
        "preview_identity_sha256": digest(args.previews / "identity.json"), "photos_sha256": digest(args.photos)}
    cache = args.out / "descriptors.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as stored:
            if json.loads(str(stored["identity"]))["crop_images"] != len(crop_keys):
                raise ValueError("描述缓存身份不符")
            descriptors = dict((name, stored[name]) for name in stored.files)
    else:
        fitting = np.random.default_rng(PCA_SEED).choice(crop_train_rows, size=PCA_IMAGES, replace=False).tolist()
        descriptors = extract(args, items, fitting)
        np.savez(cache, identity=np.array(json.dumps(identity)), **descriptors)
    print(f"PCA 前 {COMPONENTS} 成分解释 {float(descriptors['pca_explained']):.3f}", flush=True)
    tables = dict((split, pair_table(labels[split], row_of, area)) for split in labels)
    gpu_train = dict((name, torch.from_numpy(np.asarray(tables["train"][name], dtype=np.int64 if name in ("first", "second")
        else np.float32)).cuda()) for name in ("first", "second", "target", "log_ratio"))
    report = {"identity": identity, "pairs": dict((split, len(table["first"])) for split, table in tables.items()),
        "arms": dict(), "references": dict()}
    seed_scores = dict()
    for arm in ARMS:
        inputs = arm_inputs(arm, descriptors, crop_train_rows)
        scores, betas = [], []
        for seed in SEEDS:
            started = time.monotonic()
            model, beta = train_arm(arm, inputs, gpu_train, seed)
            raw = score_all(model, inputs)
            scores.append((raw - raw[crop_train_rows].mean()) / (raw[crop_train_rows].std() + 1e-9))
            betas.append(beta)
            print(f"{arm} seed {seed} beta {beta:+.3f} {time.monotonic() - started:.0f}s", flush=True)
        seed_scores[arm] = np.mean(scores, axis=0)
        entry = {"betas": betas}
        for split in ("train", "val", "test"):
            measured = control_accuracy(seed_scores[arm], tables[split])
            entry[split] = dict((key, value) for key, value in measured.items() if key not in ("correct", "mask_matched"))
        entry["seed_test_matched"] = [control_accuracy(score, tables["test"])["matched"] for score in scores]
        report["arms"][arm] = entry
        print(f"{arm} test confident {entry['test']['confident']:.4f} matched {entry['test']['matched']:.4f} "
            f"(val {entry['val']['matched']:.4f}, train {entry['train']['matched']:.4f})", flush=True)
        del inputs
        torch.cuda.empty_cache()
    test = tables["test"]
    larger = np.log(area)
    report["references"]["larger_area"] = dict((key, value) for key, value in control_accuracy(larger, test).items()
        if key not in ("correct", "mask_matched"))
    reference_keys = sorted(set(key for a, b, _ in labels["test"] + labels["val"] for key in (a, b) if key in row_of))
    fgaesq = fgaesq_reference(reference_keys)
    fgaesq_column = np.full(len(items), np.nan)
    for key, value in fgaesq.items():
        fgaesq_column[row_of[key]] = value
    for split in ("val", "test"):
        measured = control_accuracy(fgaesq_column, tables[split])
        report["references"][f"fgaesq_{split}"] = dict((key, value) for key, value in measured.items()
            if key not in ("correct", "mask_matched"))
    test_rc = control_accuracy(seed_scores["rc"], test)
    report["control_gate"] = {"rc_matched": test_rc["matched"], "threshold": GATE_CONTROL["matched_accuracy"],
        "rc_minus_shuffle": series_bootstrap(test_rc, control_accuracy(seed_scores["shuffle"], test), test["series"]),
        "r_minus_shuffle": series_bootstrap(control_accuracy(seed_scores["r"], test),
            control_accuracy(seed_scores["shuffle"], test), test["series"])}
    report["control_gate"]["passed"] = bool(test_rc["matched"] >= GATE_CONTROL["matched_accuracy"]
        and report["control_gate"]["rc_minus_shuffle"][0] > 0)
    print(f"正对照闸 {report['control_gate']}；FGAesQ test matched {report['references']['fgaesq_test']['matched']:.4f}；"
        f"面积大者胜 matched {report['references']['larger_area']['matched']:.4f}", flush=True)
    photo_index = np.array([row_of[fp] for fp in photos])
    np.savez(args.out / "scores.npz", fingerprints=np.array(photos),
        **dict((f"crop_{arm}", seed_scores[arm][photo_index]) for arm in CANDIDATES))
    np.savez(args.out / "controls.npz", fingerprints=np.array(photos),
        **dict((f"crop_{arm}", seed_scores[arm][photo_index]) for arm in ARMS if arm not in CANDIDATES))
    report["diagnostics"] = diagnose(args, {"fingerprints": photos},
        dict((f"crop_{arm}", seed_scores[arm][photo_index]) for arm in ARMS))
    write_json(args.out / "report.json", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
