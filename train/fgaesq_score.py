"""FGAesQ 零样本逐图打分：只读产品路径保持宽高比预览，不拟合本库任何标签（登记见 EXECUTION-LOG 2026-11-12/11-17）。

官方推理代码（FG-IAA `FGAesQ_Inference`）只导入不修改。逐图模式的官方预处理含两处随机：大图多尺度分块时随机挑
14 个全分辨率块、超出 512 token 时随机丢弃。这里按指纹固定种子做 K 次抽样，`fgaesq` 列为 K 次均值，第 0 次等价
官方单次打分另存 `draws.npz` 供抽样噪声诊断。输出 scores.npz（`fingerprints` + `fgaesq`）交给 zero_shot_eval.py；
不打开 test，val 只有登记闸门通过后才允许 --splits val。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "audit"))
sys.path.insert(0, str(ROOT))
from photodb_paths import AUDIT_PIPELINE_ROOT, MODEL_ROOT  # noqa: E402
from evaluation_protocol import digest

DEFAULT_REPO = MODEL_ROOT / "FG-IAA/FGAesQ_Inference"
DEFAULT_WEIGHTS = MODEL_ROOT / "fgaesq/FGAesQ.pt"


def import_official(repo: Path):
    """把官方推理目录加入路径并返回 (FGAesQ, DiffToken) 类。"""
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from utils.DiffToken import DiffToken
    from utils.FGAesQ import FGAesQ
    return FGAesQ, DiffToken


def load_model(repo: Path, weights: Path, device: str):
    """按官方方式构建并载入权重；要求视觉塔与评分头无缺失键。"""
    FGAesQ, _ = import_official(repo)
    model = FGAesQ(pretrained_path=None)
    state = torch.load(weights, map_location="cpu")
    report = model.load_state_dict(state, strict=False)
    needed = [key for key in report.missing_keys if not key.startswith("clip_model.") or key.startswith("clip_model.visual.")]
    if needed or report.unexpected_keys:
        raise ValueError(f"权重键不匹配 missing={needed} unexpected={report.unexpected_keys}")
    return model.to(device).eval(), {"missing_keys": report.missing_keys, "unexpected_keys": report.unexpected_keys}


def read_preview(cache: Path, fingerprint: str) -> Image.Image:
    """读取并核验单张预览（preview_sha256），返回 RGB PIL 图。"""
    record = json.loads((cache / f"{fingerprint}.json").read_text(encoding="utf-8"))
    raw = (cache / f"{fingerprint}.preview.png").read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["preview_sha256"]:
        raise ValueError(f"预览哈希不符 {fingerprint}")
    with Image.open(io.BytesIO(raw)) as image:
        return image.convert("RGB")


def draw_seed(tag: str, draw: int) -> int:
    """抽样种子只由指纹（或对标识）与抽样序号决定。"""
    return int(hashlib.sha256(f"fgaesq:{tag}:{draw}".encode()).hexdigest()[:8], 16)


def make_preprocessor(repo: Path, pos_embed: torch.Tensor, selection: str):
    """官方 DiffToken，位置编码取自已载入模型（不在子进程里重建 CLIP）。"""
    _, DiffToken = import_official(repo)
    preprocessor = DiffToken(clip_model=None, patch_selection=selection)
    preprocessor.pos_embed = pos_embed.clone()
    return preprocessor


class SingleDataset(Dataset):
    """逐图 K 次固定种子抽样的官方逐图预处理。"""

    def __init__(self, repo: Path, cache: Path, fingerprints: list[str], pos_embed: torch.Tensor, draws: int):
        self.repo, self.cache, self.fingerprints, self.pos_embed, self.draws = repo, cache, fingerprints, pos_embed, draws
        self.preprocessor = None

    def __len__(self) -> int:
        return len(self.fingerprints)

    def __getitem__(self, index: int):
        if self.preprocessor is None:
            self.preprocessor = make_preprocessor(self.repo, self.pos_embed, "random")
        fingerprint = self.fingerprints[index]
        image = read_preview(self.cache, fingerprint)
        patches, positions, masks = [], [], []
        for draw in range(self.draws):
            random.seed(draw_seed(fingerprint, draw))
            p, e, m = self.preprocessor.process_image(image, is_train=False)
            patches.append(p)
            positions.append(e)
            masks.append(m)
        return index, torch.stack(patches), torch.stack(positions), torch.stack(masks)


def forward(model, patches: torch.Tensor, positions: torch.Tensor, masks: torch.Tensor, device: str) -> np.ndarray:
    """官方前向，返回 1–10 期望分。"""
    with torch.inference_mode():
        output = model(patches.to(device), positions.to(device), masks.to(device))
    return output.reshape(-1).float().cpu().numpy()


def provenance(repo: Path, weights: Path) -> dict:
    """官方仓库 commit、关键源码与权重哈希、运行库版本。"""
    import clip
    import skimage
    commit = subprocess.run(["git", "-C", str(repo.parent), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    base = Path.home() / ".cache/clip/ViT-B-16.pt"
    return {"repo_commit": commit, "weights": str(weights), "weights_sha256": digest(weights),
        "source_sha256": dict((name, digest(repo / name)) for name in ("utils/FGAesQ.py", "utils/DiffToken.py", "utils/data_utils.py")),
        "clip_base_sha256": digest(base) if base.exists() else None, "torch": torch.__version__,
        "clip_package": getattr(clip, "__version__", "openai-clip"), "skimage": skimage.__version__}


def main() -> int:
    """核验预览完成闸后逐图 K 次抽样打分，写 scores.npz / draws.npz / manifest.json。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, default=AUDIT_PIPELINE_ROOT / "m3_pairs_v2_20260924b/photos.csv")
    parser.add_argument("--previews", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--splits", nargs="+", default=["train"])
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if "test" in args.splits:
        raise ValueError("不打开 test")
    identity = json.loads((args.previews / "identity.json").read_text(encoding="utf-8"))
    complete = json.loads((args.previews / "complete.json").read_text(encoding="utf-8"))
    if identity["decode_version"] != "display-plane-v3" or not identity.get("preview_long_edge"):
        raise ValueError("预览缓存身份不符")
    if complete["completed"] != complete["requested"] or complete["identity_sha256"] != digest(args.previews / "identity.json"):
        raise ValueError("预览缓存未完成或身份漂移")
    with args.photos.open(encoding="utf-8-sig") as stream:
        fingerprints = sorted(row["fingerprint"] for row in csv.DictReader(stream) if row["split"] in args.splits)
    if args.limit:
        fingerprints = fingerprints[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    model, keys = load_model(args.repo, args.weights, device)
    pos_embed = model.clip_model.visual.positional_embedding.detach().cpu().unsqueeze(0)
    loader = DataLoader(SingleDataset(args.repo, args.previews, fingerprints, pos_embed, args.draws),
        batch_size=args.batch, num_workers=args.workers, persistent_workers=args.workers > 0)
    values = np.full((len(fingerprints), args.draws), np.nan)
    started = time.monotonic()
    for step, (index, patches, positions, masks) in enumerate(loader):
        size = patches.shape[0]
        flat = lambda tensor: tensor.reshape(size * args.draws, *tensor.shape[2:])
        values[index.numpy()] = forward(model, flat(patches), flat(positions), flat(masks), device).reshape(size, args.draws)
        if step % 100 == 0:
            print(f"{int(np.isfinite(values[:, 0]).sum())}/{len(fingerprints)} {time.monotonic() - started:.0f}s", flush=True)
    if not np.isfinite(values).all():
        raise ValueError("输出非有限或缺失")
    np.savez(args.out / "scores.npz", fingerprints=np.array(fingerprints), fgaesq=values.mean(axis=1))
    np.savez(args.out / "draws.npz", fingerprints=np.array(fingerprints), draws=values)
    manifest = {"previews": str(args.previews), "preview_identity_sha256": digest(args.previews / "identity.json"),
        "photos_sha256": digest(args.photos), "splits": args.splits, "limit": args.limit, "draws": args.draws,
        "seed_rule": "sha256('fgaesq:<fingerprint>:<draw>')[:8]", "mode": "single (patch_selection=random)",
        "code_sha256": digest(Path(__file__)), "load_state_dict": keys, "seconds": round(time.monotonic() - started, 1),
        **provenance(args.repo, args.weights)}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"done {manifest['seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
