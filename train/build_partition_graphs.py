"""构建原生宽高比多尺度视觉区域图缓存（M=24：最多 8 个局部高反差/边缘闯入小岛 + 16 个空间连续主分区）。

消费迭代 1 落盘的 native-foundation-v1-train-20261125（24×36 / 36×24 原生 DINOv3-S patch 网格与直线/姿态几何）
与 packed_cv_train.npz（display-plane-v3 原图 [7,32,32] 物理通道），无标签确定性提取每张图的 24 个区域节点：
1. 显式小物体/闯入物保留：计算 5×5 邻域局部语义突变度 1 − cos(t, mean_5×5)，提取连通分量作为独立小岛节点
   （保留路人、车辆、动物、贴边截断杂枝等占画面 0.2%–7% 的关键构图元素，避免被大背景平均吞没）；
2. 主画布空间连续语义分区：对其余分块在 GPU 上运行 6 轮空间正则化球面聚类（4×4 均匀种子初始化），切出 16 个主区域；
3. 逐节点汇总：单位化平均 DINO 向量 [384]（fp16 存储，供各折内部无标签拟合通用角色原型）、原生宽高比下的 19 维构图几何量
   （含四边接触/截断率、外接框、三分点距离、内部一致性与局部反差）以及对齐重采样后的 7 维区域原图 CV 特征。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "audit"))
sys.path.insert(0, str(ROOT))
from photodb_paths import CACHE_ROOT, TRAIN_PIPELINE_ROOT  # noqa: E402
from evaluation_protocol import digest, write_json

MAX_ISLANDS = 8
MACRO_K = 16
TOTAL_NODES = MAX_ISLANDS + MACRO_K  # 24
SLIC_ITERS = 6
SPATIAL_WEIGHT = 0.45

NODE_GEOM_NAMES = [
    "is_island",
    "area_frac",
    "log_area",
    "cx_rel",
    "cy_rel",
    "abs_cx",
    "abs_cy",
    "dist_center",
    "dist_thirds",
    "sx_rel",
    "sy_rel",
    "bbox_x0",
    "bbox_y0",
    "bbox_x1",
    "bbox_y1",
    "bbox_w",
    "bbox_h",
    "compactness",
    "touch_left",
    "touch_right",
    "touch_top",
    "touch_bottom",
    "touch_border_any",
    "internal_disp",
    "local_anomaly",
    "boundary_mean",
]

NODE_CV_NAMES = [
    "sharp_mean",
    "sharp_p90",
    "acuity_mean",
    "valid_edge_mean",
    "drag_mean",
    "r_local_mean",
    "contrast_mean",
]


@torch.no_grad()
def compute_patch_maps_batch(unit_grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """输入 [B, H, W, 384] 单位化 patch 网格，计算 [B, H, W] 的 5×5 局部语义反差图与 4 邻域边界强度图。"""
    b, h, w, d = unit_grid.shape
    perm = unit_grid.permute(0, 3, 1, 2)  # [B, D, H, W]
    # 5x5 局部均值（反射填充避免画框边缘假高反差）
    local_mean = F.avg_pool2d(F.pad(perm, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
    local_mean = F.normalize(local_mean, dim=1).permute(0, 2, 3, 1)
    local_anom = (1.0 - (unit_grid * local_mean).sum(dim=-1)).clamp_min(0.0)

    horiz = (1.0 - (unit_grid[:, :, :-1, :] * unit_grid[:, :, 1:, :]).sum(dim=-1)).clamp_min(0.0)
    vert = (1.0 - (unit_grid[:, :-1, :, :] * unit_grid[:, 1:, :, :]).sum(dim=-1)).clamp_min(0.0)
    boundary = torch.zeros((b, h, w), device=unit_grid.device, dtype=torch.float32)
    counts = torch.zeros((b, h, w), device=unit_grid.device, dtype=torch.float32)
    boundary[:, :, :-1] += horiz
    boundary[:, :, 1:] += horiz
    boundary[:, :-1, :] += vert
    boundary[:, 1:, :] += vert
    counts[:, :, :-1] += 1.0
    counts[:, :, 1:] += 1.0
    counts[:, :-1, :] += 1.0
    counts[:, 1:, :] += 1.0
    boundary = boundary / counts.clamp_min(1.0)
    return local_anom, boundary


def extract_islands_cpu(local_anom_np: np.ndarray) -> np.ndarray:
    """在单图 [H, W] 局部反差图上提取最多 MAX_ISLANDS 个独立小岛连通分量，返回标签图（0=未分配主画布，1..k=小岛）。"""
    h, w = local_anom_np.shape
    total_patches = h * w
    thresh = max(0.20, float(np.percentile(local_anom_np, 86)))
    binary = local_anom_np >= thresh
    # 8 连通分量提取
    structure = np.ones((3, 3), dtype=np.int32)
    labeled, num_comp = ndimage.label(binary, structure=structure)
    out_labels = np.zeros((h, w), dtype=np.int16)
    if num_comp == 0:
        return out_labels

    candidates = []
    max_island_area = int(0.08 * total_patches)  # 约 69 格（8% 面积上限，更大区域交给主分区）
    for cid in range(1, num_comp + 1):
        ys, xs = np.nonzero(labeled == cid)
        area = len(xs)
        if area < 2 or area > max_island_area:
            continue
        mean_anom = float(local_anom_np[ys, xs].mean())
        touches_border = bool((xs == 0).any() or (xs == w - 1).any() or (ys == 0).any() or (ys == h - 1).any())
        priority = mean_anom * math.log1p(area) * (1.25 if touches_border else 1.0)
        candidates.append((priority, cid))

    candidates.sort(key=lambda item: -item[0])
    for slot, (_, cid) in enumerate(candidates[:MAX_ISLANDS], start=1):
        out_labels[labeled == cid] = slot
    return out_labels


@torch.no_grad()
def gpu_macro_slic(unit_grid: torch.Tensor, island_labels: torch.Tensor) -> torch.Tensor:
    """对非小岛像素块（island_labels == 0）在 GPU 上并行运行 4×4 种子初始化的空间正则化语义聚类，返回 [B, H, W] 节点号 0..23。"""
    b, h, w, d = unit_grid.shape
    device = unit_grid.device
    ntok = h * w
    flat_u = unit_grid.reshape(b, ntok, d)
    flat_isl = island_labels.reshape(b, ntok)
    canvas_mask = flat_isl == 0  # [B, T]

    ys = ((torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h) - 0.5
    xs = ((torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w) - 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)  # [T, 2]

    # 4x4 初始均匀网格中心 (MACRO_K = 16)
    gy = torch.linspace(-0.375, 0.375, 4, device=device)
    gx = torch.linspace(-0.375, 0.375, 4, device=device)
    cyy, cxx = torch.meshgrid(gy, gx, indexing="ij")
    seed_xy = torch.stack([cxx.reshape(-1), cyy.reshape(-1)], dim=-1)  # [16, 2]

    # 用距离各初始中心最近的画布块初始化聚类语义中心
    dist2_init = ((coords[None, :, None, :] - seed_xy[None, None, :, :]) ** 2).sum(dim=-1)  # [1, T, 16]
    dist2_masked = dist2_init.expand(b, -1, -1).masked_fill(~canvas_mask.unsqueeze(-1), 1e4)
    nearest_tok = dist2_masked.argmin(dim=1)  # [B, 16]
    mu_feat = torch.gather(flat_u, 1, nearest_tok.unsqueeze(-1).expand(-1, -1, d))
    mu_xy = seed_xy.unsqueeze(0).expand(b, -1, -1).clone()

    assign = torch.zeros((b, ntok), device=device, dtype=torch.long)
    for _ in range(SLIC_ITERS):
        sem_dist = 1.0 - torch.bmm(flat_u, mu_feat.transpose(1, 2))  # [B, T, 16]
        spa_dist = ((coords.unsqueeze(0).unsqueeze(2) - mu_xy.unsqueeze(1)) ** 2).sum(dim=-1)
        cost = sem_dist + SPATIAL_WEIGHT * spa_dist
        assign = cost.argmin(dim=-1)  # [B, T] in 0..15

        one_hot = F.one_hot(assign, num_classes=MACRO_K).float() * canvas_mask.unsqueeze(-1).float()  # [B, T, 16]
        counts = one_hot.sum(dim=1)  # [B, 16]
        non_empty = counts > 0.5

        new_feat = F.normalize(torch.bmm(one_hot.transpose(1, 2), flat_u), dim=-1)
        new_xy = torch.bmm(one_hot.transpose(1, 2), coords.unsqueeze(0).expand(b, -1, -1)) / counts.unsqueeze(-1).clamp_min(1.0)
        mu_feat = torch.where(non_empty.unsqueeze(-1), new_feat, mu_feat)
        mu_xy = torch.where(non_empty.unsqueeze(-1), new_xy, mu_xy)

    # 合并编码：0..15 为主分区，16..23 为小岛 (island_label 1..8 -> 15 + island_label)
    final_node = torch.where(canvas_mask, assign, (MAX_ISLANDS_OFFSET := MACRO_K - 1) + flat_isl.long())
    return final_node.reshape(b, h, w)


def summarize_single_graph(
    unit_hw: np.ndarray,
    node_hw: np.ndarray,
    cv_hw: np.ndarray,
    anom_hw: np.ndarray,
    bound_hw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """汇总单张图的 24 个节点表示：(node_tokens[24,384], node_geom[24,26], node_cv[24,7], valid_mask[24])。"""
    h, w, _ = unit_hw.shape
    total = float(h * w)
    ys = ((np.arange(h, dtype=np.float32) + 0.5) / h) - 0.5
    xs = ((np.arange(w, dtype=np.float32) + 0.5) / w) - 0.5
    yy, xx = np.meshgrid(ys, xs, indexing="ij")

    thirds_pts = np.array([(-1.0 / 6.0, -1.0 / 6.0), (-1.0 / 6.0, 1.0 / 6.0), (1.0 / 6.0, -1.0 / 6.0), (1.0 / 6.0, 1.0 / 6.0)], dtype=np.float32)

    node_tokens = np.zeros((TOTAL_NODES, 384), dtype=np.float16)
    node_geom = np.zeros((TOTAL_NODES, len(NODE_GEOM_NAMES)), dtype=np.float32)
    node_cv = np.zeros((TOTAL_NODES, len(NODE_CV_NAMES)), dtype=np.float32)
    valid = np.zeros(TOTAL_NODES, dtype=bool)

    for nid in range(TOTAL_NODES):
        mask = node_hw == nid
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        valid[nid] = True
        is_isl = 1.0 if nid >= MACRO_K else 0.0
        area_f = cnt / total
        log_a = math.log(area_f + 1e-4)

        tok_sel = unit_hw[mask]  # [cnt, 384]
        mean_t = tok_sel.mean(axis=0)
        norm_t = float(np.linalg.norm(mean_t))
        if norm_t > 1e-6:
            mean_t = mean_t / norm_t
        node_tokens[nid] = mean_t.astype(np.float16)
        internal_disp = float(max(0.0, 1.0 - float((tok_sel @ mean_t).mean())))

        xs_s = xx[mask]
        ys_s = yy[mask]
        cx = float(xs_s.mean())
        cy = float(ys_s.mean())
        sx = float(xs_s.std())
        sy = float(ys_s.std())
        dist_c = math.hypot(cx, cy)
        dist_th = float(np.min(np.hypot(thirds_pts[:, 0] - cx, thirds_pts[:, 1] - cy)))

        ry, rx = np.nonzero(mask)
        bx0 = float(rx.min() / w - 0.5)
        bx1 = float((rx.max() + 1) / w - 0.5)
        by0 = float(ry.min() / h - 0.5)
        by1 = float((ry.max() + 1) / h - 0.5)
        bw = max(bx1 - bx0, 1.0 / w)
        bh = max(by1 - by0, 1.0 / h)
        compact = min(1.0, area_f / max(bw * bh, 1e-5))

        t_left = float((rx == 0).mean())
        t_right = float((rx == w - 1).mean())
        t_top = float((ry == 0).mean())
        t_bot = float((ry == h - 1).mean())
        t_any = float(((rx == 0) | (rx == w - 1) | (ry == 0) | (ry == h - 1)).mean())

        anom_m = float(anom_hw[mask].mean())
        bnd_m = float(bound_hw[mask].mean())

        node_geom[nid] = [
            is_isl, area_f, log_a, cx, cy, abs(cx), abs(cy), dist_c, dist_th,
            sx, sy, bx0, by0, bx1, by1, bw, bh, compact,
            t_left, t_right, t_top, t_bot, t_any,
            internal_disp, anom_m, bnd_m,
        ]

        # cv_hw: [7, H, W] -> sharp, acuity, valid_edge, drag, r_local, aniso, contrast
        sharp_vals = cv_hw[0][mask]
        node_cv[nid] = [
            float(sharp_vals.mean()),
            float(np.percentile(sharp_vals, 90)),
            float(cv_hw[1][mask].mean()),
            float(cv_hw[2][mask].mean()),
            float(cv_hw[3][mask].mean()),
            float(cv_hw[4][mask].mean()),
            float(cv_hw[6][mask].mean()),
        ]

    return node_tokens, node_geom, node_cv, valid


def main() -> int:
    """批量构建全量 train 多尺度 24 节点图缓存并写出身份校验文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--foundation", type=Path, default=CACHE_ROOT / "native-foundation-v1-train-20261125"
    )
    parser.add_argument(
        "--packed-cv", type=Path, default=TRAIN_PIPELINE_ROOT / "iter1_tech_factor_20261125/packed_cv_train.npz"
    )
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--out", type=Path, default=CACHE_ROOT / "partition-graphs-v1-train-20261125")
    args = parser.parse_args()

    found_fps = json.loads((args.foundation / "fingerprints.json").read_text(encoding="utf-8"))
    shapes = np.load(args.foundation / "grid_shapes.i16.npy")
    offsets = np.load(args.foundation / "grid_offsets.i64.npy")
    patches_mm = np.load(args.foundation / "patches.f16.npy", mmap_mode="r")

    with np.load(args.packed_cv, allow_pickle=False) as arc:
        spatial_cv32 = arc["spatial_planes"].astype(np.float32)  # [N, 7, 32, 32]
        rigid_features = arc["rigid_features"].astype(np.float32)

    n = len(found_fps)
    by_shape: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (hp, wp) in enumerate(shapes.tolist()):
        by_shape[(int(hp), int(wp))].append(idx)

    all_tokens = np.zeros((n, TOTAL_NODES, 384), dtype=np.float16)
    all_geom = np.zeros((n, TOTAL_NODES, len(NODE_GEOM_NAMES)), dtype=np.float32)
    all_cv = np.zeros((n, TOTAL_NODES, len(NODE_CV_NAMES)), dtype=np.float32)
    all_valid = np.zeros((n, TOTAL_NODES), dtype=bool)

    started = time.monotonic()
    done = 0
    cv32_t = torch.from_numpy(spatial_cv32)

    for (hp, wp), rows in sorted(by_shape.items(), key=lambda kv: -len(kv[1])):
        ntok = hp * wp
        for start in range(0, len(rows), args.batch):
            chunk = rows[start : start + args.batch]
            bsz = len(chunk)
            tok_np = np.empty((bsz, ntok, 384), dtype=np.float16)
            for s_idx, r_idx in enumerate(chunk):
                tok_np[s_idx] = patches_mm[int(offsets[r_idx]) : int(offsets[r_idx + 1])]

            u_gpu = torch.from_numpy(tok_np).cuda().float()
            u_gpu = F.normalize(u_gpu, dim=-1).reshape(bsz, hp, wp, 384)
            anom_gpu, bnd_gpu = compute_patch_maps_batch(u_gpu)
            anom_np = anom_gpu.cpu().numpy()
            bnd_np = bnd_gpu.cpu().numpy()

            isl_np = np.stack([extract_islands_cpu(anom_np[i]) for i in range(bsz)], axis=0)
            isl_gpu = torch.from_numpy(isl_np).cuda()
            nodes_gpu = gpu_macro_slic(u_gpu, isl_gpu)
            nodes_np = nodes_gpu.cpu().numpy()
            u_cpu = u_gpu.cpu().numpy()

            cv_res = F.interpolate(cv32_t[chunk], size=(hp, wp), mode="bilinear", align_corners=False).numpy()

            for i, r_idx in enumerate(chunk):
                nt, ng, nc, vm = summarize_single_graph(u_cpu[i], nodes_np[i], cv_res[i], anom_np[i], bnd_np[i])
                all_tokens[r_idx] = nt
                all_geom[r_idx] = ng
                all_cv[r_idx] = nc
                all_valid[r_idx] = vm

            done += bsz
            if done % 2000 < bsz or done == n:
                print(f"  partitioned [{done}/{n}] shape=({hp}x{wp}) elapsed={time.monotonic() - started:.1f}s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "node_tokens.f16.npy", all_tokens)
    np.save(args.out / "node_geom.f32.npy", all_geom)
    np.save(args.out / "node_cv.f32.npy", all_cv)
    np.save(args.out / "node_valid.bool.npy", all_valid)
    np.save(args.out / "rigid_features.f32.npy", rigid_features)
    (args.out / "fingerprints.json").write_text(json.dumps(found_fps, indent=2) + "\n", encoding="utf-8", newline="\n")

    mean_valid = float(all_valid.sum(axis=1).mean())
    mean_islands = float(all_valid[:, MACRO_K:].sum(axis=1).mean())
    identity = {
        "format": "partition-graphs-v1",
        "max_islands": MAX_ISLANDS,
        "macro_k": MACRO_K,
        "total_nodes": TOTAL_NODES,
        "photos": n,
        "mean_active_nodes_per_photo": round(mean_valid, 3),
        "mean_salient_islands_per_photo": round(mean_islands, 3),
        "node_geom_names": NODE_GEOM_NAMES,
        "node_cv_names": NODE_CV_NAMES,
        "foundation_identity_sha256": digest(args.foundation / "identity.json"),
        "packed_cv_sha256": digest(args.packed_cv),
        "script_sha256": digest(Path(__file__)),
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    write_json(args.out / "identity.json", identity)
    print(
        f"PARTITION GRAPHS DONE: {n} photos, mean_active={mean_valid:.2f}, mean_islands={mean_islands:.2f}, "
        f"elapsed={identity['elapsed_seconds']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
