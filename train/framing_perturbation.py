"""用户自己照片的尺度不变取景扰动自监督构图评价器（登记 EXECUTION-LOG 2026-11-17「尺度不变取景扰动自监督」）。

锚点 = train 事件照片（主臂取 ≥2★，对照臂每事件同数量不看星级）；每个锚点生成“轻视图 vs 平移强视图”“轻视图 vs 倾斜强视图”
两对，裁剪比例相同（只改放置与水平，不改外延），两侧同一路径：原分辨率仿射旋转 + 裁剪（BICUBIC）→ LANCZOS 长边 448。
描述与评价器同 crop_composition.py；目标恒为轻视图优于强视图；按单图头同一事件三折训练，留出事件的扰动对作正对照、
留出事件照片的分数作零样本迁移（scores.npz 交 zero_shot_eval.py，对照臂写 controls.npz），诊断同 crop_composition.diagnose。
不打开 val/test 事件。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "audit"))
sys.path.insert(0, str(ROOT))
from photodb_paths import ANNOTATION_ROOT, AUDIT_PIPELINE_ROOT  # noqa: E402
import crop_composition as cc
from evaluation_protocol import digest, write_json

SCALE, LONG = 0.8, 448
LIGHT_SHIFT, LIGHT_ANGLE = 0.01, 0.5
STRONG_SHIFT, SHIFT_LIMIT, STRONG_ANGLE = (0.06, 0.10), 0.10, (3.0, 6.0)
ARMS = ("rc_star", "r_star", "rc_all", "shuffle_star")
CANDIDATES = ("rc_star", "r_star")
VIEWS = ("light_shift", "strong_shift", "light_tilt", "strong_tilt")
PERTURB_SEED, ANCHOR_SEED, PCA_SEED = 20261117, 20261118, 20261119
PCA_PHOTOS, PCA_TOKENS = 1500, 200
GATE_CONTROL = dict(accuracy=0.75)


def inside(width: int, height: int, dx: float, dy: float, angle: float, scale: float) -> bool:
    """旋转后的裁剪框四角是否都落在原图内。"""
    cx, cy = width / 2 + dx * width, height / 2 + dy * height
    a = math.radians(angle)
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * scale * width / 2, sy * scale * height / 2
            xs, ys = cx + math.cos(a) * x - math.sin(a) * y, cy + math.sin(a) * x + math.cos(a) * y
            if xs < -1e-6 or xs > width + 1e-6 or ys < -1e-6 or ys > height + 1e-6:
                return False
    return True


def warp(image: Image.Image, dx: float, dy: float, angle: float, scale: float) -> np.ndarray:
    """原分辨率仿射旋转 + 裁剪（保持原宽高比），再 LANCZOS 缩到长边 LONG（两边取 16 的倍数）。"""
    width, height = image.size
    while not inside(width, height, dx, dy, angle, scale) and abs(angle) > 1e-3:
        angle *= 0.8
    if not inside(width, height, dx, dy, angle, scale):
        angle = 0.0
        margin = (1 - scale) / 2
        dx, dy = float(np.clip(dx, -margin, margin)), float(np.clip(dy, -margin, margin))
    crop_w, crop_h = round(width * scale), round(height * scale)
    cx, cy = width / 2 + dx * width, height / 2 + dy * height
    a = math.radians(angle)
    cos, sin = math.cos(a), math.sin(a)
    coefficients = (cos, -sin, cx - cos * crop_w / 2 + sin * crop_h / 2, sin, cos, cy - sin * crop_w / 2 - cos * crop_h / 2)
    crop = image.transform((crop_w, crop_h), Image.AFFINE, coefficients, resample=Image.BICUBIC)
    factor = LONG / max(crop_w, crop_h)
    size = (max(16, round(crop_w * factor / 16) * 16), max(16, round(crop_h * factor / 16) * 16))
    return np.asarray(crop.resize(size, Image.LANCZOS), dtype=np.uint8)


def view_parameters(row: int) -> list[tuple[float, float, float]]:
    """锚点的四个视图参数 (dx, dy, angle)，只由锚点行号与固定种子决定。"""
    rng = np.random.default_rng([PERTURB_SEED, row])
    light = lambda: (rng.uniform(-LIGHT_SHIFT, LIGHT_SHIFT), rng.uniform(-LIGHT_SHIFT, LIGHT_SHIFT),
        rng.uniform(-LIGHT_ANGLE, LIGHT_ANGLE))
    first = light()
    direction, magnitude = rng.uniform(0, 2 * math.pi), rng.uniform(*STRONG_SHIFT)
    shift = (float(np.clip(magnitude * math.cos(direction), -SHIFT_LIMIT, SHIFT_LIMIT)),
        float(np.clip(magnitude * math.sin(direction), -SHIFT_LIMIT, SHIFT_LIMIT)), rng.uniform(-LIGHT_ANGLE, LIGHT_ANGLE))
    third = light()
    tilt = (rng.uniform(-LIGHT_SHIFT, LIGHT_SHIFT), rng.uniform(-LIGHT_SHIFT, LIGHT_SHIFT),
        float(rng.choice((-1, 1)) * rng.uniform(*STRONG_ANGLE)))
    return [first, shift, third, tilt]


class ViewDataset(Dataset):
    """全幅照片（1 个视图）或锚点（4 个视图），均走同一 warp 路径。"""

    def __init__(self, items: list[tuple[str, int, str]], previews: Path):
        self.items, self.previews = items, previews

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        from fgaesq_score import read_preview
        kind, row, fingerprint = self.items[index]
        image = read_preview(self.previews, fingerprint)
        if kind == "photo":
            views = [warp(image, 0.0, 0.0, 0.0, 1.0)]
        else:
            views = [warp(image, dx, dy, angle, SCALE) for dx, dy, angle in view_parameters(row)]
        return index, torch.from_numpy(np.stack(views))


def extract(args, items: list, fitting: list[int]) -> dict:
    """先在全幅照片样本上无标签拟合全局主成分，再逐视图提描述（真实 / 置换）。"""
    from transformers import AutoModel
    model = AutoModel.from_pretrained(args.model_dir, local_files_only=True).cuda().eval()
    loader = lambda subset: DataLoader(torch.utils.data.Subset(ViewDataset(items, args.previews), subset),
        batch_size=None, num_workers=args.workers)
    rng = np.random.default_rng(PCA_SEED)
    collected = []
    for _, views in loader(fitting):
        unit, _, _ = cc.unit_tokens(model, views[0])
        pick = rng.choice(len(unit), size=min(PCA_TOKENS, len(unit)), replace=False)
        collected.append(unit[torch.from_numpy(pick).cuda()])
    sample = torch.cat(collected)
    pca_mean = sample.mean(0)
    values, vectors = torch.linalg.eigh((sample - pca_mean).T @ (sample - pca_mean) / len(sample))
    pca_vectors = vectors[:, -cc.COMPONENTS:].flip(-1)
    channels = cc.RELATION + cc.COMPONENTS
    counts = [1 if kind == "photo" else len(VIEWS) for kind, _, _ in items]
    offsets = np.concatenate(([0], np.cumsum(counts)))
    total = int(offsets[-1])
    maps = np.empty((total, channels, cc.OUT_GRID, cc.OUT_GRID), dtype=np.float16)
    shuffled = np.empty_like(maps)
    started = time.monotonic()
    for step, (index, views) in enumerate(loader(list(range(len(items))))):
        for slot in range(len(views)):
            unit, height, width = cc.unit_tokens(model, views[slot])
            row = int(offsets[index]) + slot
            maps[row] = cc.describe(unit, height, width, pca_mean, pca_vectors).half().cpu().numpy()
            permutation = torch.from_numpy(np.random.default_rng([cc.SHUFFLE_SEED, row]).permutation(len(unit))).cuda()
            shuffled[row] = cc.describe(unit[permutation], height, width, pca_mean, pca_vectors).half().cpu().numpy()
        if step % 2000 == 0:
            print(f"described {step}/{len(items)} {time.monotonic() - started:.0f}s", flush=True)
    return {"maps": maps, "shuffled": shuffled, "offsets": offsets,
        "pca_explained": np.array((values[-cc.COMPONENTS:].sum() / values.clamp_min(0).sum()).item())}


def arm_tensor(arm: str, descriptors: dict, photo_rows: np.ndarray) -> torch.Tensor:
    """按臂取通道并用全幅照片视图（无标签）逐通道标准化，放到 GPU（half）。"""
    source = descriptors["shuffled"] if arm == "shuffle_star" else descriptors["maps"]
    channels = cc.RELATION if arm == "r_star" else cc.RELATION + cc.COMPONENTS
    data = torch.from_numpy(source[:, :channels]).cuda().float()
    fitting = data[torch.from_numpy(photo_rows).cuda()]
    mean = fitting.mean((0, 2, 3), keepdim=True)
    std = fitting.std((0, 2, 3), keepdim=True) + 1e-6
    return ((data - mean) / std).half()


def train_model(inputs: torch.Tensor, better: torch.Tensor, worse: torch.Tensor, seed: int) -> cc.MapScorer:
    """固定步数成对训练，目标恒为 better 优于 worse。"""
    torch.manual_seed(seed)
    model = cc.MapScorer(inputs.shape[1]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cc.LEARNING_RATE, weight_decay=cc.DECAY)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / cc.WARMUP))
    generator = torch.Generator(device="cuda").manual_seed(seed)
    model.train()
    for _ in range(cc.STEPS):
        pick = torch.randint(len(better), (cc.BATCH,), device="cuda", generator=generator)
        scores = model(inputs[torch.cat((better[pick], worse[pick]))].float())
        loss = F.softplus(scores[cc.BATCH:] - scores[:cc.BATCH]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    return model.eval()


def view_pairs(anchors: list[int], offsets: np.ndarray, kinds: tuple[str, ...] = ("shift", "tilt")) -> tuple[np.ndarray, np.ndarray]:
    """锚点项 → (轻视图行, 强视图行)。"""
    better, worse = [], []
    for item in anchors:
        base = int(offsets[item])
        if "shift" in kinds:
            better.append(base)
            worse.append(base + 1)
        if "tilt" in kinds:
            better.append(base + 2)
            worse.append(base + 3)
    return np.array(better), np.array(worse)


def main() -> int:
    """提描述（可续跑）→ 四臂 × 三折 × 三种子 → 留出正对照 → 留出照片分数与诊断。"""
    import rating_baseline as rb
    import fgaesq_pair_eval as fpe
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previews", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=ANNOTATION_ROOT)
    parser.add_argument("--model-dir", type=Path, default=cc.MODEL_DIR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    photos_csv = AUDIT_PIPELINE_ROOT / "m3_pairs_v2_20260924b/photos.csv"
    with photos_csv.open(encoding="utf-8-sig") as stream:
        rows = sorted((row for row in csv.DictReader(stream) if row["split"] == "train"), key=lambda row: row["fingerprint"])
    fingerprints = [row["fingerprint"] for row in rows]
    event_of = np.array([row["event"] for row in rows])
    tier = np.array([min(int(row["rating_raw"]), 3) for row in rows])
    train_events = sorted(set(event_of.tolist()), key=lambda event: hashlib.sha256(("20260926:" + event).encode()).hexdigest())
    folds = [train_events[fold::3] for fold in range(3)]
    star = np.flatnonzero(tier >= 2)
    rng = np.random.default_rng(ANCHOR_SEED)
    unrated = np.concatenate([rng.choice(np.flatnonzero(event_of == event), size=int((tier[event_of == event] >= 2).sum()),
        replace=False) for event in train_events])
    anchor_photos = np.array(sorted(set(star.tolist()) | set(unrated.tolist())))
    items = [("photo", index, fp) for index, fp in enumerate(fingerprints)] + [("anchor", int(p), fingerprints[p]) for p in anchor_photos]
    item_of_anchor = dict((int(p), len(fingerprints) + slot) for slot, p in enumerate(anchor_photos))
    identity = {"registration": "EXECUTION-LOG 2026-11-17 尺度不变取景扰动自监督", "scale": SCALE, "long": LONG,
        "light": [LIGHT_SHIFT, LIGHT_ANGLE], "strong_shift": STRONG_SHIFT, "strong_angle": STRONG_ANGLE,
        "photos": len(fingerprints), "anchors": len(anchor_photos), "star_anchors": int(len(star)), "unrated_anchors": int(len(unrated)),
        "code_sha256": digest(Path(__file__)), "crop_composition_sha256": digest(ROOT / "train/crop_composition.py"),
        "preview_identity_sha256": digest(args.previews / "identity.json"), "photos_sha256": digest(photos_csv)}
    cache = args.out / "descriptors.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as stored:
            if json.loads(str(stored["identity"]))["anchors"] != len(anchor_photos):
                raise ValueError("描述缓存身份不符")
            descriptors = dict((name, stored[name]) for name in stored.files)
    else:
        fitting = np.random.default_rng(PCA_SEED).choice(len(fingerprints), size=PCA_PHOTOS, replace=False).tolist()
        descriptors = extract(args, items, fitting)
        np.savez(cache, identity=np.array(json.dumps(identity)), **descriptors)
    offsets = descriptors["offsets"]
    photo_rows = offsets[:len(fingerprints)].astype(np.int64)
    print(f"PCA 前 {cc.COMPONENTS} 成分解释 {float(descriptors['pca_explained']):.3f}", flush=True)
    anchor_sets = {"star": star, "all": unrated}
    report = {"identity": identity, "arms": dict()}
    held_scores = dict()
    for arm in ARMS:
        inputs = arm_tensor(arm, descriptors, photo_rows)
        anchor_set = anchor_sets["all" if arm == "rc_all" else "star"]
        photo_score = np.full(len(fingerprints), np.nan)
        view_score = np.full(len(inputs), np.nan)
        for fold, held in enumerate(folds):
            fitting_anchor = [item_of_anchor[int(p)] for p in anchor_set if event_of[p] not in held]
            better, worse = view_pairs(fitting_anchor, offsets)
            better_t, worse_t = torch.from_numpy(better).cuda(), torch.from_numpy(worse).cuda()
            held_photos = np.flatnonzero(np.isin(event_of, held))
            held_rows = np.concatenate([photo_rows[held_photos]] + [np.arange(offsets[item_of_anchor[int(p)]],
                offsets[item_of_anchor[int(p)]] + len(VIEWS)) for p in anchor_photos if event_of[p] in held])
            accumulated = np.zeros(len(held_rows))
            for seed in cc.SEEDS:
                started = time.monotonic()
                model = train_model(inputs, better_t, worse_t, 1000 * fold + seed)
                raw = cc.score_all(model, inputs)
                fitted = raw[photo_rows[~np.isin(event_of, held)]]
                accumulated += (raw[held_rows] - fitted.mean()) / (fitted.std() + 1e-9)
                print(f"{arm} fold {fold} seed {seed} {time.monotonic() - started:.0f}s", flush=True)
            view_score[held_rows] = accumulated / len(cc.SEEDS)
        photo_score[:] = view_score[photo_rows]
        held_scores[arm] = (photo_score, view_score)
        entry = dict()
        for anchors_name, anchors in anchor_sets.items():
            for kind in ("shift", "tilt", "both"):
                kinds = ("shift", "tilt") if kind == "both" else (kind,)
                items_ = [item_of_anchor[int(p)] for p in anchors]
                better, worse = view_pairs(items_, offsets, kinds)
                owner = np.repeat(event_of[anchors], len(kinds))
                correct = fpe.correctness(view_score[better] - view_score[worse])
                entry[f"{anchors_name}_{kind}"] = fpe.macro(correct, owner)
        report["arms"][arm] = entry
        print(f"{arm} 正对照（留出事件宏平均）≥2★ 锚点 平移 {entry['star_shift']['event_macro']:.4f} 倾斜 "
            f"{entry['star_tilt']['event_macro']:.4f}｜不看星锚点 平移 {entry['all_shift']['event_macro']:.4f} 倾斜 "
            f"{entry['all_tilt']['event_macro']:.4f}", flush=True)
        del inputs
        torch.cuda.empty_cache()
    main_arm, control = report["arms"]["rc_star"]["star_both"], report["arms"]["shuffle_star"]["star_both"]
    events = sorted(main_arm["by_event"])
    difference = np.array([main_arm["by_event"][e] - control["by_event"][e] for e in events])
    report["control_gate"] = {"rc_star": main_arm["event_macro"], "threshold": GATE_CONTROL["accuracy"],
        "rc_minus_shuffle_mean": float(difference.mean()), "rc_minus_shuffle": fpe.interval(difference)}
    report["control_gate"]["passed"] = bool(main_arm["event_macro"] >= GATE_CONTROL["accuracy"]
        and report["control_gate"]["rc_minus_shuffle"][0] > 0)
    print(f"正对照闸 {report['control_gate']}", flush=True)
    np.savez(args.out / "scores.npz", fingerprints=np.array(fingerprints),
        **dict((f"frame_{arm}", held_scores[arm][0]) for arm in CANDIDATES))
    np.savez(args.out / "controls.npz", fingerprints=np.array(fingerprints),
        **dict((f"frame_{arm}", held_scores[arm][0]) for arm in ARMS if arm not in CANDIDATES))
    report["diagnostics"] = cc.diagnose(args, {"fingerprints": fingerprints},
        dict((f"frame_{arm}", held_scores[arm][0]) for arm in ARMS))
    write_json(args.out / "report.json", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
