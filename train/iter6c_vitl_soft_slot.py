"""迭代 6C：DINOv3-L/16 300M 原生画幅软槽与空间焦点物理对位的严格单变量嵌套 OOF 对照（仅 v2 train 14 事件）。

在完全冻结的 v2 train 外层 3 折 × 内层两半事件互评框架上，仅把底层特征骨干从 DINOv3-S/16（384 维）
换成 DINOv3-L/16（1024 维），其余超参（`K=16` 球面原型、特征标准化、对抽样器、873 参数题材软门控镜像头、
`850/800 步 × 256 对` 预算与种子派生方式）与 ViT-S 版逐项一致。三条 ViT-L 分支：
- `vitl_slot_lin`：198 维软槽上的镜像对称纯线性头；
- `vitl_slot_v2_bal`：198 维景深/合焦截断软槽上的 3 题材软门控镜像头，附绑定 CV 同步位置打乱对照；
- `vitl_tech_nt`：1024 维输入的内容感知技术网（拟合行按显存容量分驻 GPU 与主机 fp16）。

Stage A 直接对决三条 ViT-L 分支与 ViT-S 对应分支；Stage B 用 `ExplainAway` 累计 BCE 融合头做同配方整场
融合（纯 ViT-S / 纯 ViT-L / 双骨干等权均值），并单变量检验用 `native_cls_sym` 替换单图基线的旧 384 维 CLS。
严禁触碰 val 与 test。

资源纪律：`patches_unit.f16.npy` 只经 `NpyRowReader` 的普通文件句柄顺序按行读取，按需小批落地；
9 个拟合子集的 18 组球面原型一次拟合、单遍顺序读盘同时产出全部软槽视图（约 398 MB）；1024 维技术分支把
每个子集拟合行中前 6400 张常驻 GPU、其后至多 2000 张留在主机 fp16、其余少量行按图读盘，主机常驻峰值
受控；训练每步 256 对按 64 对微批累积梯度，为 11.3 GB 常驻分块之外的前向激活留出显存余量；评估阶段按
256 张直接读盘推理，不常驻全量分块张量。临时缓存位于
`TEMP_ROOT`，成功跑完后只保留约 106 MB `cls_cache/` 并删除 22.8 GB 分块缓存。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
import sys
import threading
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "audit"))
sys.path.insert(0, str(ROOT))
from photodb_paths import ANNOTATION_ROOT, AUDIT_PIPELINE_ROOT, CACHE_ROOT, PHOTOS_DB, TEMP_ROOT, TRAIN_PIPELINE_ROOT  # noqa: E402
import rating_baseline as rb
from evaluation_protocol import binary_ranking, digest, write_json
from golden_label_check import pair_rows, read_groups
from iter1_tech_factor import (
    HIDDEN,
    ROLE_DIM,
    GradientReversal,
    TechPairSampler,
    audit_and_classify_pairs,
    macro_and_ci,
    paired_event_diff,
    score_margin_correct,
)
from iter2_partition_comp import (
    BalancedSegmentSampler,
    between_segment_variance_share,
    build_clean_global_phys,
    build_within_segment_window_pairs,
    eval_abs_heldout,
    load_train_abs_pairs,
)
from iter2b_soft_slot_comp import PROTO_K, MirrorCompScorer, fit_patch_kmeans
from iter3_tournament_and_fusion import fit_predict_joint_subset, train_explain_away_head, zscore_by_event
from iter4_decoupled_and_burst import GENRE_CTX_IDX, GenreGatedMirrorScorer, extract_soft_slot_v2_batch
from scene_comparator import segments_of, similar_edges
from within_scene_audit import capture_seconds

N_GENRES = 3
SLOT_DIM = 198
SHUFFLE_SEED = 20261126
SLOT_CHUNK = 96
TECH_PRED_BATCH = 256
SLOT_LIN_STEPS = 800
SLOT_BAL_STEPS = 850
TECH_STEPS = 800
PAIR_BATCH = 256

TMP_CACHE = TEMP_ROOT / "native-vitl16-v1-train"
TECH_GPU_ROWS = 6400
TECH_HOST_ROWS = 2600
TECH_MICRO_PAIRS = 64
HOST_STAGE_ROWS = 64


# ----------------------------------------------------------------------------- 顺序读盘与资源监控


class NpyRowReader:
    """普通文件句柄 + 头部偏移的按行读取器：只在当前读取的小块内落地，不映射整个数组。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._handle = open(self.path, "rb")
        version = np.lib.format.read_magic(self._handle)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(self._handle)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(self._handle)
        else:
            raise ValueError(f"{self.path.name} 的 npy 头部版本 {version} 不受支持")
        if fortran:
            raise ValueError(f"{self.path.name} 为 Fortran 顺序，无法按行直读")
        self.data_offset = self._handle.tell()
        self.shape = tuple(int(size) for size in shape)
        self.dtype = np.dtype(dtype)
        if len(self.shape) != 2:
            raise ValueError(f"{self.path.name} 不是二维数组: {self.shape}")
        self.row_shape = self.shape[1:]
        self.row_bytes = int(np.prod(self.row_shape)) * self.dtype.itemsize
        if self.row_bytes <= 0:
            raise ValueError(f"{self.path.name} 行字节数为零")
        self.bytes_read = 0

    def __len__(self) -> int:
        return self.shape[0]

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __getitem__(self, key) -> np.ndarray:
        """支持 `reader[s:e]` 连续行切片与单行下标，返回独立 `np.ndarray`（dtype 与文件一致）。"""
        if isinstance(key, slice):
            start, stop, step = key.indices(self.shape[0])
            if step != 1:
                raise ValueError("仅支持步长为 1 的行切片")
            return self._read_range(start, max(start, stop))
        if isinstance(key, (int, np.integer)):
            return self._read_range(int(key), int(key) + 1)[0]
        raise TypeError(f"不支持的行索引类型: {type(key)}")

    def _read_range(self, start: int, stop: int) -> np.ndarray:
        count = stop - start
        out = np.empty((count,) + self.row_shape, dtype=self.dtype)
        if count <= 0:
            return out
        self._handle.seek(self.data_offset + start * self.row_bytes)
        read = self._handle.readinto(memoryview(out).cast("B"))
        if read != count * self.row_bytes:
            raise IOError(f"{self.path.name} 行 {start}..{stop - 1} 读取不完整: {read}")
        self.bytes_read += read
        return out


class RssMonitor:
    """后台采样进程工作集峰值（仅监控线程，不参与计算、不 fork 进程）。"""

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.peak = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        try:
            import psutil
        except Exception:
            return
        proc = psutil.Process()
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, float(proc.memory_info().rss))
            except Exception:
                return
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> float:
        self._stop.set()
        self._thread.join(timeout=2.0)
        return self.peak / 1e9


def set_tf32(enabled: bool) -> None:
    """显式切换 TF32：软槽/技术训练与提取开启，融合头与预测保持纯 fp32 以维持复现闸。"""
    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled


class ContentAwareTechNetNative(nn.Module):
    """1024 维原生分块的内容感知技术门控网。

    与 `iter1_tech_factor.ContentAwareTechNet` 逐层同构，仅把角色投影的输入维由固定 384 参数化为
    `token_dim`，使同一空间焦点注意力配方可直接消费 1024 维骨干。
    """

    def __init__(self, scalar_dim: int, num_events: int, token_dim: int, spatial: bool = True):
        super().__init__()
        self.spatial = spatial
        if spatial:
            self.role_proj = nn.Linear(token_dim, ROLE_DIM, bias=False)
            self.focus_attn = nn.Sequential(
                nn.Linear(ROLE_DIM + 4, HIDDEN),
                nn.GELU(),
                nn.Linear(HIDDEN, 2),  # 通道 0: 主体应清晰焦点权重；通道 1: 背景参照权重
            )
            self.event_head = nn.Sequential(
                nn.Linear(ROLE_DIM, HIDDEN),
                nn.GELU(),
                nn.Linear(HIDDEN, num_events),
            )
            # 空间聚合出的物理对比量：主体加权 CV(7) + 背景加权 CV(7) + 主体-背景差(7) + 主体峰值锐度(2) = 23 维
            in_dim = scalar_dim + 23 + ROLE_DIM
        else:
            in_dim = scalar_dim

        self.scorer = nn.Sequential(
            nn.Linear(in_dim, HIDDEN * 2),
            nn.LayerNorm(HIDDEN * 2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(HIDDEN * 2, HIDDEN),
            nn.GELU(),
            nn.Linear(HIDDEN, 1),
        )

    def forward(
        self,
        scalars: torch.Tensor,
        tokens: torch.Tensor | None = None,
        cv_map: torch.Tensor | None = None,
        coords: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        grl_alpha: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.spatial:
            return self.scorer(scalars).squeeze(-1), None

        t_f = tokens.float()
        t_unit = t_f / t_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        roles = F.normalize(self.role_proj(t_unit), dim=-1)

        mask_f = mask.float()
        denom = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_tok = (t_unit * mask_f.unsqueeze(-1)).sum(dim=1, keepdim=True) / denom.unsqueeze(-1)
        mean_tok = F.normalize(mean_tok, dim=-1)
        rarity = 1.0 - (t_unit * mean_tok).sum(dim=-1, keepdim=True)

        attn_in = torch.cat([roles, coords.float(), rarity], dim=-1)
        logits = self.focus_attn(attn_in).masked_fill(~mask.unsqueeze(-1), -1e4)
        weights = torch.softmax(logits, dim=1)
        w_subj = weights[:, :, 0:1]
        w_bg = weights[:, :, 1:2]

        cv_f = cv_map.float()
        subj_cv = (w_subj * cv_f).sum(dim=1)
        bg_cv = (w_bg * cv_f).sum(dim=1)
        diff_cv = subj_cv - bg_cv

        # 主体焦点区域内的软高分位锐度（区分局部清晰小主体与全图糊）
        sharp_tok = cv_f[:, :, 0]
        acuity_tok = cv_f[:, :, 1]
        subj_gate = (w_subj.squeeze(-1) * denom).clamp(0.0, 5.0)
        peak_sharp = ((sharp_tok * subj_gate).masked_fill(~mask, -1e4)).amax(dim=1, keepdim=True)
        peak_acuity = ((acuity_tok * subj_gate).masked_fill(~mask, -1e4)).amax(dim=1, keepdim=True)

        role_mean = F.normalize((roles * mask_f.unsqueeze(-1)).sum(dim=1) / denom, dim=-1)
        ev_logits = None
        if grl_alpha > 0.0 and self.training:
            ev_logits = self.event_head(GradientReversal.apply(role_mean, grl_alpha))

        joint_in = torch.cat([scalars, subj_cv, bg_cv, diff_cv, peak_sharp, peak_acuity, role_mean], dim=-1)
        return self.scorer(joint_in).squeeze(-1), ev_logits


@torch.no_grad()
def compute_native_slot_views(
    patches_reader: NpyRowReader,
    shapes: np.ndarray,
    offsets: np.ndarray,
    spatial_cv32: np.ndarray,
    global_phys: np.ndarray,
    center_sets: list[dict],
    smoke_rows: int = 0,
) -> dict[str, dict[str, np.ndarray]]:
    """一次读盘同时输出多组原型中心下的 198 维原始/镜像/打乱软槽特征。

    与迭代 4.1 的 `compute_fold_views_v2` 逐行等价，仅把分块维度改为 `u_hw.shape[-1]` 自适应，
    并把同一批已载入的分块复用于多条分支的 K 均值原型中心，避免重复读 22.8GB 原生分块。
    """
    n = len(shapes)
    by_shape: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (hp, wp) in enumerate(shapes.tolist()):
        by_shape[(int(hp), int(wp))].append(idx)

    token_dim = int(patches_reader.shape[1])
    out: dict[str, dict[str, np.ndarray]] = {}
    for spec in center_sets:
        entry = {
            "orig": np.zeros((n, SLOT_DIM), dtype=np.float32),
            "mirror": np.zeros((n, SLOT_DIM), dtype=np.float32),
        }
        if spec.get("with_shuffle"):
            entry["shuffle"] = np.zeros((n, SLOT_DIM), dtype=np.float32)
        out[spec["key"]] = entry

    cv32_t = torch.from_numpy(spatial_cv32)
    for (hp, wp), rows in by_shape.items():
        ntok = hp * wp
        if smoke_rows > 0:
            rows = rows[:smoke_rows]
        for start in range(0, len(rows), SLOT_CHUNK):
            chunk = rows[start : start + SLOT_CHUNK]
            bsz = len(chunk)
            tok_np = np.empty((bsz, ntok, token_dim), dtype=np.float16)
            for s_idx, r_idx in enumerate(chunk):
                tok_np[s_idx] = patches_reader[int(offsets[r_idx]) : int(offsets[r_idx + 1])]

            u_flat = F.normalize(torch.from_numpy(tok_np).cuda().float(), dim=-1)
            u_hw = u_flat.reshape(bsz, hp, wp, token_dim)
            u_hw_m = torch.flip(u_hw, dims=[2])
            cv_hw = F.interpolate(cv32_t[chunk].cuda(), size=(hp, wp), mode="bilinear", align_corners=False)
            cv_hw_m = torch.flip(cv_hw, dims=[3])
            gp = torch.from_numpy(global_phys[chunk]).cuda()

            for spec in center_sets:
                key, centers = spec["key"], spec["centers"]
                out[key]["orig"][chunk] = extract_soft_slot_v2_batch(u_hw, cv_hw, gp, centers).cpu().numpy()
                out[key]["mirror"][chunk] = extract_soft_slot_v2_batch(u_hw_m, cv_hw_m, gp, centers).cpu().numpy()
                if spec.get("with_shuffle"):
                    perms = np.stack(
                        [np.random.default_rng([SHUFFLE_SEED, int(r)]).permutation(ntok) for r in chunk]
                    )
                    perm_t = torch.from_numpy(perms).cuda()
                    u_s = torch.gather(
                        u_flat, 1, perm_t.unsqueeze(-1).expand(-1, -1, token_dim)
                    ).reshape(bsz, hp, wp, token_dim)
                    cv_s = torch.gather(
                        cv_hw.reshape(bsz, 7, ntok), 2, perm_t.unsqueeze(1).expand(-1, 7, -1)
                    ).reshape(bsz, 7, hp, wp)
                    out[key]["shuffle"][chunk] = (
                        extract_soft_slot_v2_batch(u_s, cv_s, gp, centers).cpu().numpy()
                    )

            del u_flat, u_hw, u_hw_m, cv_hw, cv_hw_m, tok_np

    return out


def standardize_views(view: dict[str, np.ndarray], fit_mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """按拟合折原始+镜像视图的均值方差把软槽特征标准化并截断到 [-8, 8]（与 ViT-S 版逐字一致）。"""
    zo_raw, zm_raw = view["orig"], view["mirror"]
    fit_cat = np.concatenate([zo_raw[fit_mask], zm_raw[fit_mask]], axis=0)
    mu = fit_cat.mean(axis=0, keepdims=True)
    sd = np.maximum(fit_cat.std(axis=0, keepdims=True), 1e-5)
    zo = torch.from_numpy(((zo_raw - mu) / sd).clip(-8.0, 8.0).astype(np.float32)).cuda()
    zm = torch.from_numpy(((zm_raw - mu) / sd).clip(-8.0, 8.0).astype(np.float32)).cuda()
    return zo, zm


def run_mirror_scorer_seeds(
    o_t: torch.Tensor,
    m_t: torch.Tensor,
    sampler: BalancedSegmentSampler,
    make_net,
    steps: int,
    weight_decay: float,
    seed_base: int,
    offset: int,
    n_seeds: int,
) -> np.ndarray:
    """在固定成对抽样器上跑多种子镜像不变打分器，返回 [种子, 照片] 的原始分数。"""
    preds = np.zeros((n_seeds, o_t.shape[0]), dtype=np.float32)
    for s_i in range(n_seeds):
        torch.manual_seed(seed_base + offset + 31 * s_i)
        rng = np.random.default_rng(seed_base + offset + 31 * s_i)
        net = make_net().cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=weight_decay)
        net.train()
        for _ in range(steps):
            p_i, n_i = sampler.draw(rng, PAIR_BATCH)
            idx_b = torch.as_tensor(np.concatenate([p_i, n_i]), device="cuda", dtype=torch.long)
            u_b = net(o_t[idx_b], m_t[idx_b])
            loss = F.softplus(-(u_b[: len(p_i)] - u_b[len(p_i) :])).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            preds[s_i] = net(o_t, m_t).cpu().numpy()
    return preds


def train_vitl_slot_branches(
    views: dict[str, dict[str, np.ndarray]],
    sim_l: np.ndarray,
    sim_r: np.ndarray,
    phys_eq: np.ndarray,
    win_l: np.ndarray,
    win_r: np.ndarray,
    tiers_tr: np.ndarray,
    event_tr: np.ndarray,
    fit_events: list[str],
    seed_lin: int,
    seed_bal: int,
    n_seeds: int,
    with_shuffle: bool,
    steps_lin: int = SLOT_LIN_STEPS,
    steps_bal: int = SLOT_BAL_STEPS,
) -> dict[str, np.ndarray]:
    """在已提取的指定子集软槽视图上训练 ViT-L 的两条软槽分支（及绑定位置的打乱对照）。"""
    fit_mask = np.isin(event_tr, fit_events)
    sampler = BalancedSegmentSampler(sim_l, sim_r, phys_eq, win_l, win_r, tiers_tr, event_tr, fit_events)

    zo, zm = standardize_views(views["lin"], fit_mask)
    lin_seeds = run_mirror_scorer_seeds(
        zo,
        zm,
        sampler,
        lambda: MirrorCompScorer(zo.shape[1], linear_only=True),
        steps_lin,
        0.25,
        seed_lin,
        0,
        n_seeds,
    )
    del zo, zm
    torch.cuda.empty_cache()

    zo, zm = standardize_views(views["bal"], fit_mask)
    bal_seeds = run_mirror_scorer_seeds(
        zo,
        zm,
        sampler,
        lambda: GenreGatedMirrorScorer(zo.shape[1], GENRE_CTX_IDX, n_genres=N_GENRES),
        steps_bal,
        0.30,
        seed_bal,
        0,
        n_seeds,
    )
    del zo, zm
    torch.cuda.empty_cache()

    out = {"lin": lin_seeds, "bal": bal_seeds}
    if with_shuffle and "shuffle" in views["bal"]:
        zs_raw = views["bal"]["shuffle"]
        s_mu = zs_raw[fit_mask].mean(axis=0, keepdims=True)
        s_sd = np.maximum(zs_raw[fit_mask].std(axis=0, keepdims=True), 1e-5)
        zs = torch.from_numpy(((zs_raw - s_mu) / s_sd).clip(-8.0, 8.0).astype(np.float32)).cuda()
        out["bal_shuf"] = run_mirror_scorer_seeds(
            zs,
            zs,
            sampler,
            lambda: GenreGatedMirrorScorer(zs.shape[1], GENRE_CTX_IDX, n_genres=N_GENRES),
            steps_bal,
            0.30,
            seed_bal,
            500,
            n_seeds,
        )
        del zs
        torch.cuda.empty_cache()
    return out


def build_native_tech_context(
    shapes_tr: np.ndarray,
    order_tr: np.ndarray,
    spatial_cv32_found: np.ndarray,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """按 train 行序把对齐 CV、归一化坐标与有效掩码直接建到显存（定长短小，不含分块张量）。"""
    n = len(order_tr)
    t_max = int((shapes_tr[:, 0].astype(np.int64) * shapes_tr[:, 1].astype(np.int64)).max())
    cv_pad = torch.zeros((n, t_max, 7), dtype=torch.float16, device=device)
    mask = torch.zeros((n, t_max), dtype=torch.bool, device=device)
    coords = torch.zeros((n, t_max, 3), dtype=torch.float16, device=device)

    cv32_t = torch.from_numpy(spatial_cv32_found)
    by_shape: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, (hp, wp) in enumerate(shapes_tr.tolist()):
        by_shape[(int(hp), int(wp))].append(i)
    for (hp, wp), rows in by_shape.items():
        found_rows = [int(order_tr[i]) for i in rows]
        resampled = F.interpolate(
            cv32_t[found_rows].to(device), size=(hp, wp), mode="bilinear", align_corners=False
        ).permute(0, 2, 3, 1).reshape(len(rows), hp * wp, 7)
        cv_pad[rows, : hp * wp] = resampled.half()
        mask[rows, : hp * wp] = True

        ys = ((np.arange(hp, dtype=np.float32) + 0.5) / hp) - 0.5
        xs = ((np.arange(wp, dtype=np.float32) + 0.5) / wp) - 0.5
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        rr = np.hypot(yy, xx)
        coord = np.stack([yy.ravel(), xx.ravel(), rr.ravel()], axis=-1).astype(np.float16)
        coords[rows, : hp * wp] = torch.from_numpy(coord).to(device)[None]

    return cv_pad, coords, mask


def stage_tokens_to_gpu(
    dst: torch.Tensor,
    reader: NpyRowReader,
    offsets: np.ndarray,
    file_rows: np.ndarray,
    t_max: int,
) -> None:
    """把基础行序列的分块分小批读入主机缓冲并拷入已分配的显存张量（主机峰值只随小批变化）。"""
    token_dim = int(dst.shape[-1])
    total = len(file_rows)
    for start in range(0, total, HOST_STAGE_ROWS):
        end = min(total, start + HOST_STAGE_ROWS)
        buf = np.empty((end - start, t_max, token_dim), dtype=np.float16)
        for j, r in enumerate(file_rows[start:end]):
            lo, hi = int(offsets[r]), int(offsets[r + 1])
            buf[j, : hi - lo] = reader[lo:hi]
            if hi - lo < t_max:
                buf[j, hi - lo :] = 0
        dst[start:end].copy_(torch.from_numpy(buf))


def stage_tokens_to_host(
    dst: np.ndarray,
    reader: NpyRowReader,
    offsets: np.ndarray,
    file_rows: np.ndarray,
) -> None:
    """把基础行序列的分块逐图写入已分配的主机 fp16 张量，不产生第二份大缓冲。"""
    t_max = int(dst.shape[1])
    for i, r in enumerate(file_rows):
        lo, hi = int(offsets[r]), int(offsets[r + 1])
        dst[i, : hi - lo] = reader[lo:hi]
        if hi - lo < t_max:
            dst[i, hi - lo :] = 0


def gather_fit_tokens(
    pos: np.ndarray,
    gpu_toks: torch.Tensor,
    cpu_toks: np.ndarray,
    n_gpu: int,
    fit_file_rows: np.ndarray,
    reader: NpyRowReader,
    offsets: np.ndarray,
    t_max: int,
    token_dim: int,
) -> torch.Tensor:
    """按拟合行内位置取分块：前段取显存、中段取主机 fp16、末段按图读盘兜底。"""
    tok = torch.empty((len(pos), t_max, token_dim), dtype=torch.float16, device="cuda")
    n_host = len(cpu_toks)
    gpu_idx = np.flatnonzero(pos < n_gpu)
    host_idx = np.flatnonzero((pos >= n_gpu) & (pos < n_gpu + n_host))
    disk_idx = np.flatnonzero(pos >= n_gpu + n_host)
    if len(gpu_idx):
        tok[torch.from_numpy(gpu_idx).cuda()] = gpu_toks[torch.from_numpy(pos[gpu_idx]).cuda()]
    for start in range(0, len(host_idx), HOST_STAGE_ROWS):
        sub = host_idx[start : start + HOST_STAGE_ROWS]
        tok[torch.from_numpy(sub).cuda()] = torch.from_numpy(cpu_toks[pos[sub] - n_gpu]).cuda()
    if len(disk_idx):
        buf = np.empty((len(disk_idx), t_max, token_dim), dtype=np.float16)
        for k, p in enumerate(pos[disk_idx]):
            lo, hi = int(offsets[fit_file_rows[p]]), int(offsets[fit_file_rows[p] + 1])
            buf[k, : hi - lo] = reader[lo:hi]
            if hi - lo < t_max:
                buf[k, hi - lo :] = 0
        tok[torch.from_numpy(disk_idx).cuda()] = torch.from_numpy(buf).cuda()
    return tok


def read_predict_tokens(
    rows: np.ndarray,
    reader: NpyRowReader,
    offsets: np.ndarray,
    order_tr: np.ndarray,
    t_max: int,
    token_dim: int,
) -> torch.Tensor:
    """按需从磁盘读入待预测照片的分块并转显存，不常驻全量张量。"""
    tok = torch.empty((len(rows), t_max, token_dim), dtype=torch.float16, device="cuda")
    file_rows = order_tr[rows]
    for start in range(0, len(rows), HOST_STAGE_ROWS):
        end = min(len(rows), start + HOST_STAGE_ROWS)
        buf = np.empty((end - start, t_max, token_dim), dtype=np.float16)
        for j, r in enumerate(file_rows[start:end]):
            lo, hi = int(offsets[r]), int(offsets[r + 1])
            buf[j, : hi - lo] = reader[lo:hi]
            if hi - lo < t_max:
                buf[j, hi - lo :] = 0
        tok[start:end].copy_(torch.from_numpy(buf))
    return tok


def train_vitl_tech_subset(
    reader: NpyRowReader,
    offsets: np.ndarray,
    order_tr: np.ndarray,
    scalars_raw: np.ndarray,
    cv_gpu: torch.Tensor,
    coords_gpu: torch.Tensor,
    mask_gpu: torch.Tensor,
    sim_l: np.ndarray,
    sim_r: np.ndarray,
    sim_cos: np.ndarray,
    tiers_tr: np.ndarray,
    event_tr: np.ndarray,
    phys_eq: np.ndarray,
    clear_tech: np.ndarray,
    fit_events: list[str],
    predict_rows: np.ndarray,
    seed_base: int,
    n_seeds: int,
    steps: int = TECH_STEPS,
) -> np.ndarray:
    """训练 1024 维输入的技术分支：拟合行分驻显存、主机 fp16 与按图读盘三段，评估时按需读盘。

    `gpu_toks` 保存拟合行中前 `TECH_GPU_ROWS` 张（内层半折可全部放下），其后至多 `TECH_HOST_ROWS`
    张留在主机 `cpu_toks`，再多的行在抽样命中时按图读盘（外层折 5–8%），保证主机常驻峰值受控；
    训练按 `PAIR_BATCH` 抽样后拆为 `TECH_MICRO_PAIRS` 对微批累积梯度，评估只对 `predict_rows` 按批读盘推理。
    """
    n = len(tiers_tr)
    t_max = int(cv_gpu.shape[1])
    token_dim = int(reader.shape[1])
    fit_mask = np.isin(event_tr, fit_events)
    fit_rows = np.flatnonzero(fit_mask)
    fit_file_rows = order_tr[fit_rows]
    n_gpu = min(len(fit_rows), TECH_GPU_ROWS)
    n_host = min(len(fit_rows) - n_gpu, TECH_HOST_ROWS)
    n_disk = len(fit_rows) - n_gpu - n_host

    gpu_toks = torch.empty((n_gpu, t_max, token_dim), dtype=torch.float16, device="cuda")
    stage_tokens_to_gpu(gpu_toks, reader, offsets, fit_file_rows[:n_gpu], t_max)
    cpu_toks = np.empty((n_host, t_max, token_dim), dtype=np.float16)
    stage_tokens_to_host(cpu_toks, reader, offsets, fit_file_rows[n_gpu : n_gpu + n_host])
    free_bytes, _ = torch.cuda.mem_get_info()
    print(
        f"    tech tokens: {n_gpu} rows on GPU ({gpu_toks.numel() * 2 / 1e9:.2f} GB), "
        f"{n_host} rows on host ({cpu_toks.nbytes / 1e9:.2f} GB), {n_disk} rows streamed from disk, "
        f"free VRAM={free_bytes / 1e9:.2f} GB",
        flush=True,
    )

    pos_in_fit = np.full(n, -1, dtype=np.int64)
    pos_in_fit[fit_rows] = np.arange(len(fit_rows), dtype=np.int64)

    mu = scalars_raw[fit_mask].mean(axis=0, keepdims=True)
    sd = np.maximum(scalars_raw[fit_mask].std(axis=0, keepdims=True), 1e-5)
    sc_gpu = torch.from_numpy(((scalars_raw - mu) / sd).astype(np.float32)).cuda()
    fit_ev_to_id = {e: i for i, e in enumerate(fit_events)}
    ev_targets = torch.tensor([fit_ev_to_id.get(e, 0) for e in event_tr.tolist()], device="cuda", dtype=torch.long)

    sampler = TechPairSampler(sim_l, sim_r, sim_cos, tiers_tr, event_tr, phys_eq, clear_tech, fit_events)

    preds = np.zeros((n_seeds, len(predict_rows)), dtype=np.float32)
    for s_idx in range(n_seeds):
        torch.manual_seed(seed_base + 53 * s_idx)
        rng = np.random.default_rng(seed_base + 53 * s_idx)
        net = ContentAwareTechNetNative(scalars_raw.shape[1], len(fit_events), token_dim).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-2)
        net.train()
        for st in range(steps):
            p_i, n_i = sampler.sample_contrast(rng, PAIR_BATCH)
            grl_a = 0.15 * min(1.0, st / (steps * 0.5))
            opt.zero_grad(set_to_none=True)
            for micro_start in range(0, PAIR_BATCH, TECH_MICRO_PAIRS):
                micro_end = min(PAIR_BATCH, micro_start + TECH_MICRO_PAIRS)
                p_m, n_m = p_i[micro_start:micro_end], n_i[micro_start:micro_end]
                sel = np.concatenate([p_m, n_m])
                pos = pos_in_fit[sel]
                if np.any(pos < 0):
                    raise ValueError("技术分支抽样命中了非拟合事件行")
                tok = gather_fit_tokens(
                    pos, gpu_toks, cpu_toks, n_gpu, fit_file_rows, reader, offsets, t_max, token_dim
                )
                idx_b = torch.as_tensor(sel, dtype=torch.long, device="cuda")
                out_b, ev_log = net(
                    sc_gpu[idx_b], tok, cv_gpu[idx_b], coords_gpu[idx_b], mask_gpu[idx_b], grl_alpha=grl_a
                )
                scale = len(p_m) / float(PAIR_BATCH)  # 两半等分时恰为 1/2，累积后等于整批均值
                loss = F.softplus(-(out_b[: len(p_m)] - out_b[len(p_m) :])).mean() * scale
                if ev_log is not None:
                    loss = loss + F.cross_entropy(ev_log, ev_targets[idx_b]) * scale
                loss.backward()
                del tok, idx_b, out_b, ev_log
            opt.step()
        net.eval()
        with torch.no_grad():
            arr = preds[s_idx]
            for start in range(0, len(predict_rows), TECH_PRED_BATCH):
                chunk = predict_rows[start : start + TECH_PRED_BATCH]
                tok = read_predict_tokens(chunk, reader, offsets, order_tr, t_max, token_dim)
                idx_b = torch.as_tensor(chunk, dtype=torch.long, device="cuda")
                arr[start : start + len(chunk)] = net(
                    sc_gpu[idx_b], tok, cv_gpu[idx_b], coords_gpu[idx_b], mask_gpu[idx_b], grl_alpha=0.0
                )[0].cpu().numpy()
                del tok, idx_b
        del net, opt
        gc.collect()
        torch.cuda.empty_cache()

    del gpu_toks, cpu_toks, sc_gpu, ev_targets
    gc.collect()
    torch.cuda.empty_cache()
    return preds


def joint_with_replaced_visual_block(features: dict[str, np.ndarray], native_cls: np.ndarray) -> np.ndarray:
    """把单图基线 joint 的 384 维 ViT-S CLS 块整块替换为给定骨干 CLS 块（保持同等块范数尺度）。"""
    unit = native_cls / np.maximum(np.linalg.norm(native_cls, axis=1, keepdims=True), 1e-6)
    block = unit * math.sqrt(features["dino"].shape[1])
    return np.concatenate([block, features["clip"]], axis=1) / math.sqrt(2.0)


def fit_predict_native_joint(joint: np.ndarray, tiers: np.ndarray, event_of: np.ndarray, fit_events: list[str]) -> np.ndarray:
    """在拟合事件上训练类别均衡四档分类头并预测全集（与基线同一正则与加权口径）。"""
    fit_m = np.isin(event_of, fit_events)
    coef, _ = rb.fit_classifier(joint[fit_m], tiers[fit_m], event_of[fit_m].tolist(), 0.1, "event_class")
    return rb.predict(joint, coef)


def mean_over_seeds(seeds: np.ndarray) -> np.ndarray:
    """多种子原始分数的等权均值。"""
    return seeds.mean(axis=0)


def seed_correlation(seeds: np.ndarray, rows: np.ndarray) -> float:
    """计算多种子预测在给定行上的平均两两 Pearson 相关。"""
    vals = seeds[:, rows].astype(np.float64)
    if len(rows) < 3 or vals.shape[0] < 2:
        return float("nan")
    corr = np.corrcoef(vals)
    tri = corr[np.triu_indices(corr.shape[0], k=1)]
    return float(np.mean(tri))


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


def fold_seeds(fid: int) -> dict[str, int]:
    """外层折的种子派生：内层两半与外层完整折各自一套，与 ViT-S 版逐位一致。"""
    return {
        "lin_in": 7000 + 100 * fid,
        "bal_in": 21000 + 100 * fid,
        "tech_in": 8000 + 100 * fid,
        "lin_out": 9000 + 100 * fid,
        "bal_out": 22000 + 100 * fid,
        "tech_out": 9500 + 100 * fid,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundation-vitl", type=Path, default=TMP_CACHE)
    parser.add_argument(
        "--foundation-vits", type=Path, default=CACHE_ROOT / "native-foundation-v1-train-20261125"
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
        "--iter1-oof", type=Path, default=TRAIN_PIPELINE_ROOT / "iter1_tech_factor_20261125/oof_tech_scores.npz"
    )
    parser.add_argument(
        "--iter2b-oof",
        type=Path,
        default=TRAIN_PIPELINE_ROOT / "iter2b_soft_slot_comp_20261125/oof_soft_slot_scores.npz",
    )
    parser.add_argument("--db", type=Path, default=PHOTOS_DB)
    parser.add_argument("--dataset", type=Path, default=ANNOTATION_ROOT)
    parser.add_argument("--smoke", action="store_true", help="仅管线冒烟核验：单折、短步数、少行，结论无效")
    parser.add_argument("--keep-cache", action="store_true", help="成功后保留 ViT-L 分块缓存，便于受控复跑")
    parser.add_argument("--out", type=Path, default=TRAIN_PIPELINE_ROOT / "iter6c_vitl_soft_slot_20261128")
    args = parser.parse_args()

    # 单图头/融合头依赖固定 BLAS 线程数；融合阶段保持纯 fp32，软槽与技术训练阶段开 TF32。
    threadpool_limits(2)
    set_tf32(False)
    monitor = RssMonitor()
    monitor.start()
    torch.cuda.reset_peak_memory_stats()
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

    vitl_fps = json.loads((args.foundation_vitl / "fingerprints.json").read_text(encoding="utf-8"))
    vits_fps = json.loads((args.foundation_vits / "fingerprints.json").read_text(encoding="utf-8"))
    if vitl_fps != vits_fps:
        raise ValueError("ViT-L 与 ViT-S 底座的指纹顺序不一致")
    f_row_of = {fp: idx for idx, fp in enumerate(vitl_fps)}
    order_tr = np.array([f_row_of[fp] for fp in train_fps], dtype=np.int64)

    identity_vitl = json.loads((args.foundation_vitl / "identity.json").read_text(encoding="utf-8"))
    identity_vits = json.loads((args.foundation_vits / "identity.json").read_text(encoding="utf-8"))
    vitl_identity_sha = digest(args.foundation_vitl / "identity.json")
    vits_identity_sha = digest(args.foundation_vits / "identity.json")
    iter3_sha = digest(args.iter3_branch_cache)
    iter4_sha = digest(args.iter4_dir / "v2bal_branch_cache.npz")
    shapes_found = np.load(args.foundation_vitl / "grid_shapes.i16.npy")
    offsets_found = np.load(args.foundation_vitl / "grid_offsets.i64.npy")
    patches_reader = NpyRowReader(args.foundation_vitl / "patches_unit.f16.npy")
    patches_bytes = int(patches_reader.shape[0]) * int(patches_reader.shape[1]) * patches_reader.dtype.itemsize

    native_cls_sym_found = np.load(args.foundation_vitl / "native_cls_sym.f32.npy")
    if not np.array_equal(shapes_found, np.load(args.foundation_vits / "grid_shapes.i16.npy")):
        raise ValueError("ViT-L 与 ViT-S 底座的原生网格形状不一致")
    if not np.array_equal(offsets_found, np.load(args.foundation_vits / "grid_offsets.i64.npy")):
        raise ValueError("ViT-L 与 ViT-S 底座的分块偏移不一致")
    if patches_reader.shape != (int(identity_vits["total_tokens"]), int(identity_vitl["hidden_size"])):
        raise ValueError(
            f"ViT-L 分块形状 {patches_reader.shape} 与底座契约不一致: "
            f"({identity_vits['total_tokens']}, {identity_vitl['hidden_size']})"
        )
    if patches_reader.dtype != np.dtype(np.float16):
        raise ValueError(f"ViT-L 分块 dtype={patches_reader.dtype}，期望 float16")

    geom_att_found = np.load(args.foundation_vits / "geom_attitude.f32.npy")
    native_cls_sym_tr = native_cls_sym_found[order_tr]

    with np.load(args.packed_cv, allow_pickle=False) as arc:
        spatial_cv32_found = arc["spatial_planes"].astype(np.float32)
        rigid_found = arc["rigid_features"].astype(np.float32)

    global_phys_found = build_clean_global_phys(rigid_found, geom_att_found)
    rigid_tr = rigid_found[order_tr]
    geom_att_tr = geom_att_found[order_tr]
    shapes_tr = shapes_found[order_tr]
    scalars_iter1_tr = np.concatenate([rigid_tr, geom_att_tr], axis=1)

    times_map = capture_seconds(args.db)
    times_tr = np.array([times_map[fp] for fp in train_fps], dtype=np.float64)

    conn = sqlite3.connect(f"file:{Path(args.db).as_posix()}?mode=ro", uri=True)
    ret_map = dict(conn.execute("SELECT fingerprint, COALESCE(is_retouched, 0) FROM photos").fetchall())
    conn.close()
    retouched_tr = np.array([int(ret_map.get(fp, 0)) for fp in train_fps], dtype=np.int32)

    sim_l, sim_r, sim_cos = similar_edges(segments_of(np.arange(n_tr), seg_tr), dino_tr)
    strata = audit_and_classify_pairs(sim_l, sim_r, sim_cos, tiers_tr, rigid_tr, geom_att_tr)
    win_l, win_r, _ = build_within_segment_window_pairs(seg_tr, times_tr, dino_tr, tiers_tr, window_radius=10)

    smoke_rows = 384 if args.smoke else 0
    n_folds = 1 if args.smoke else 3
    slot_lin_steps = 8 if args.smoke else SLOT_LIN_STEPS
    slot_bal_steps = 8 if args.smoke else SLOT_BAL_STEPS
    tech_steps = 8 if args.smoke else TECH_STEPS
    folds = [train_events[fold::3] for fold in range(3)]
    run_folds = folds[:n_folds]
    if args.smoke:
        print("SMOKE MODE: 单折、少行、短步数，仅核验管线连通性，任何数字都不得进入结论。", flush=True)

    print("Building native CV/coord/mask context on GPU (no patch tensor)...", flush=True)
    cv_gpu, coords_gpu, mask_gpu = build_native_tech_context(shapes_tr, order_tr, spatial_cv32_found)
    print(
        f"  context: cv={cv_gpu.numel() * 2 / 1e9:.3f} GB, coords={coords_gpu.numel() * 2 / 1e9:.3f} GB, "
        f"mask={mask_gpu.numel() / 1e9:.3f} GB in {time.monotonic() - started:.1f}s",
        flush=True,
    )

    # 先为 3 个外折 ×(2 个内层半折 + 1 个完整外折) 共 9 个子集拟合 18 组球面原型，再单遍读盘产出全部软槽视图。
    set_tf32(True)
    subset_specs: list[dict] = []
    for fid, held_events in enumerate(run_folds):
        seeds = fold_seeds(fid)
        fit_events = [e for e in train_events if e not in held_events]
        inner_halves = [fit_events[::2], fit_events[1::2]]
        for hid, val_half in enumerate(inner_halves):
            sub_fit = [e for e in fit_events if e not in val_half]
            subset_specs.append(
                {
                    "key": f"f{fid}_in{hid}",
                    "fit_events": sub_fit,
                    "seed_lin": seeds["lin_in"] + 10 * hid,
                    "seed_bal": seeds["bal_in"] + 10 * hid,
                    "with_shuffle": False,
                }
            )
        subset_specs.append(
            {
                "key": f"f{fid}_out",
                "fit_events": fit_events,
                "seed_lin": seeds["lin_out"],
                "seed_bal": seeds["bal_out"],
                "with_shuffle": True,
            }
        )

    all_center_specs: list[dict] = []
    for spec in subset_specs:
        fit_mask = np.isin(event_tr, spec["fit_events"])
        fit_rows_found = order_tr[fit_mask]
        all_center_specs.append(
            {
                "key": f"{spec['key']}_lin",
                "centers": fit_patch_kmeans(
                    patches_reader, offsets_found, fit_rows_found, PROTO_K, seed=spec["seed_lin"]
                ),
                "with_shuffle": False,
            }
        )
        all_center_specs.append(
            {
                "key": f"{spec['key']}_bal",
                "centers": fit_patch_kmeans(
                    patches_reader, offsets_found, fit_rows_found, PROTO_K, seed=spec["seed_bal"]
                ),
                "with_shuffle": spec["with_shuffle"],
            }
        )
        print(
            f"  fitted lin/bal prototypes for {spec['key']}: {len(spec['fit_events'])} events, "
            f"{int(fit_mask.sum())} photos ({time.monotonic() - started:.1f}s)",
            flush=True,
        )

    print(
        f"Single streaming pass over {patches_bytes / 1e9:.2f} GB patch cache for {len(all_center_specs)} "
        f"prototype sets...",
        flush=True,
    )
    bytes_before_slot_pass = patches_reader.bytes_read
    views_all = compute_native_slot_views(
        patches_reader,
        shapes_found,
        offsets_found,
        spatial_cv32_found,
        global_phys_found,
        all_center_specs,
        smoke_rows=smoke_rows,
    )
    slot_pass_bytes = patches_reader.bytes_read - bytes_before_slot_pass
    print(
        f"  slot views ready: {len(all_center_specs)} center sets, {slot_pass_bytes / 1e9:.2f} GB read "
        f"in one pass ({time.monotonic() - started:.1f}s)",
        flush=True,
    )
    views_by_key: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for spec in subset_specs:
        views_by_key[spec["key"]] = {
            "lin": views_all.pop(f"{spec['key']}_lin"),
            "bal": views_all.pop(f"{spec['key']}_bal"),
        }
    if views_all:
        raise ValueError(f"软槽视图键未全部消费: {sorted(views_all)}")
    del views_all, all_center_specs

    it3_cache = np.load(args.iter3_branch_cache, allow_pickle=False)
    it4_cache = np.load(args.iter4_dir / "v2bal_branch_cache.npz", allow_pickle=False)
    it4_oof = np.load(args.iter4_dir / "oof_iter4_1_probs.npz", allow_pickle=False)
    it1_oof = np.load(args.iter1_oof, allow_pickle=False)
    it2b_oof = np.load(args.iter2b_oof, allow_pickle=False)
    same_order = np.array_equal(it4_oof["fingerprints"], np.array(train_fps))
    if (
        not same_order
        or not np.array_equal(it1_oof["fingerprints"], np.array(train_fps))
        or not np.array_equal(it2b_oof["fingerprints"], np.array(train_fps))
    ):
        raise ValueError("ViT-S 参考 OOF 的指纹顺序与本次不一致")

    features_tr = {
        "dino": features["dino"][train_global_idx],
        "clip": features["clip"][train_global_idx],
        "joint": features["joint"][train_global_idx],
    }
    j_scaled = (features["joint"][train_global_idx] / math.sqrt(384.0)).astype(np.float32)
    joint_vitl = joint_with_replaced_visual_block(features_tr, native_cls_sym_tr)

    arms = (
        "iter4_1_v2bal_global",
        "iter4_1_v2bal_prog10",
        "iter6c_vitl_rep_global",
        "iter6c_vitl_rep_prog10",
        "iter6c_vits_vitl_ens_global",
        "iter6c_vits_vitl_ens_prog10",
    )
    methods = ("baseline_joint", "joint_vitl_cls") + arms
    oof_probs = {m: np.zeros((n_tr, 4), dtype=np.float64) for m in methods}
    fold_full_scores = {m: {} for m in methods}

    oof_vitl_lin = np.zeros(n_tr, dtype=np.float32)
    oof_vitl_bal = np.zeros(n_tr, dtype=np.float32)
    oof_vitl_bal_shuf = np.zeros(n_tr, dtype=np.float32)
    oof_vitl_tech = np.zeros(n_tr, dtype=np.float32)
    seed_corr_log: dict[str, list[float]] = defaultdict(list)
    seed_log: list[dict[str, object]] = []
    branch_cache_out: dict[str, np.ndarray] = {}

    for fid, held_events in enumerate(run_folds):
        fit_events = [e for e in train_events if e not in held_events]
        fit_m = np.isin(event_tr, fit_events)
        held_m = np.isin(event_tr, held_events)
        inner_halves = [fit_events[::2], fit_events[1::2]]
        seeds = fold_seeds(fid)
        set_tf32(True)

        in_lin = np.zeros(n_tr, dtype=np.float32)
        in_bal = np.zeros(n_tr, dtype=np.float32)
        in_tech = np.zeros(n_tr, dtype=np.float32)
        for hid, val_half in enumerate(inner_halves):
            sub_fit = [e for e in fit_events if e not in val_half]
            val_hm = np.isin(event_tr, val_half)
            views = views_by_key.pop(f"f{fid}_in{hid}")
            slot_in = train_vitl_slot_branches(
                views,
                sim_l,
                sim_r,
                strata["phys_equivalent"],
                win_l,
                win_r,
                tiers_tr,
                event_tr,
                sub_fit,
                seed_lin=seeds["lin_in"] + 10 * hid,
                seed_bal=seeds["bal_in"] + 10 * hid,
                n_seeds=2,
                with_shuffle=False,
                steps_lin=slot_lin_steps,
                steps_bal=slot_bal_steps,
            )
            del views
            in_lin[val_hm] = mean_over_seeds(slot_in["lin"])[val_hm]
            in_bal[val_hm] = mean_over_seeds(slot_in["bal"])[val_hm]
            tech_in = train_vitl_tech_subset(
                patches_reader,
                offsets_found,
                order_tr,
                scalars_iter1_tr,
                cv_gpu,
                coords_gpu,
                mask_gpu,
                sim_l,
                sim_r,
                sim_cos,
                tiers_tr,
                event_tr,
                strata["phys_equivalent"],
                strata["clear_tech_delta"],
                sub_fit,
                np.flatnonzero(val_hm),
                seed_base=seeds["tech_in"] + 10 * hid,
                n_seeds=2,
                steps=tech_steps,
            )
            in_tech[val_hm] = mean_over_seeds(tech_in)
            print(f"  fold {fid + 1}/{n_folds} inner half {hid + 1}/2 done ({time.monotonic() - started:.1f}s)", flush=True)

        views = views_by_key.pop(f"f{fid}_out")
        slot_out = train_vitl_slot_branches(
            views,
            sim_l,
            sim_r,
            strata["phys_equivalent"],
            win_l,
            win_r,
            tiers_tr,
            event_tr,
            fit_events,
            seed_lin=seeds["lin_out"],
            seed_bal=seeds["bal_out"],
            n_seeds=3,
            with_shuffle=True,
            steps_lin=slot_lin_steps,
            steps_bal=slot_bal_steps,
        )
        del views
        out_lin_seeds = np.asarray(slot_out["lin"], dtype=np.float32)
        out_bal_seeds = np.asarray(slot_out["bal"], dtype=np.float32)
        out_bal_shuf_seeds = np.asarray(slot_out["bal_shuf"], dtype=np.float32)
        out_lin = mean_over_seeds(out_lin_seeds)
        out_bal = mean_over_seeds(out_bal_seeds)
        out_bal_shuf = mean_over_seeds(out_bal_shuf_seeds)

        tech_out_seeds = train_vitl_tech_subset(
            patches_reader,
            offsets_found,
            order_tr,
            scalars_iter1_tr,
            cv_gpu,
            coords_gpu,
            mask_gpu,
            sim_l,
            sim_r,
            sim_cos,
            tiers_tr,
            event_tr,
            strata["phys_equivalent"],
            strata["clear_tech_delta"],
            fit_events,
            np.arange(n_tr, dtype=np.int64),
            seed_base=seeds["tech_out"],
            n_seeds=3,
            steps=tech_steps,
        )
        out_tech = mean_over_seeds(tech_out_seeds)

        oof_vitl_lin[held_m] = out_lin[held_m]
        oof_vitl_bal[held_m] = out_bal[held_m]
        oof_vitl_bal_shuf[held_m] = out_bal_shuf[held_m]
        oof_vitl_tech[held_m] = out_tech[held_m]

        for name, seeds_arr in (
            ("vitl_slot_lin", out_lin_seeds),
            ("vitl_slot_v2_bal", out_bal_seeds),
            ("vitl_slot_v2_shuffle", out_bal_shuf_seeds),
            ("vitl_tech_nt", tech_out_seeds),
        ):
            r = seed_correlation(seeds_arr, held_m)
            if math.isfinite(r):
                seed_corr_log[name].append(r)

        seed_log.append(
            {
                "fold": fid,
                "held_events": held_events,
                "seed_lin_inner": seeds["lin_in"],
                "seed_bal_inner": seeds["bal_in"],
                "seed_tech_inner": seeds["tech_in"],
                "seed_lin_outer": seeds["lin_out"],
                "seed_bal_outer": seeds["bal_out"],
                "seed_tech_outer": seeds["tech_out"],
                "shuffle_offset": 500,
            }
        )

        branch_cache_out[f"f{fid}_in_vitl_lin"] = in_lin
        branch_cache_out[f"f{fid}_out_vitl_lin"] = out_lin
        branch_cache_out[f"f{fid}_seeds_out_vitl_lin"] = out_lin_seeds
        branch_cache_out[f"f{fid}_in_vitl_v2bal"] = in_bal
        branch_cache_out[f"f{fid}_out_vitl_v2bal"] = out_bal
        branch_cache_out[f"f{fid}_seeds_out_vitl_v2bal"] = out_bal_seeds
        branch_cache_out[f"f{fid}_out_vitl_v2bal_shuf"] = out_bal_shuf
        branch_cache_out[f"f{fid}_seeds_out_vitl_v2bal_shuf"] = out_bal_shuf_seeds
        branch_cache_out[f"f{fid}_in_vitl_tech"] = in_tech
        branch_cache_out[f"f{fid}_out_vitl_tech"] = out_tech
        branch_cache_out[f"f{fid}_seeds_out_vitl_tech"] = tech_out_seeds

        def mix_z(in_v: np.ndarray, out_v: np.ndarray) -> np.ndarray:
            v = zscore_by_event(out_v, event_tr)
            v[fit_m] = zscore_by_event(in_v, event_tr)[fit_m]
            return v.astype(np.float32)

        b_lin_vits = mix_z(it3_cache[f"f{fid}_inner_slot_lin"], it3_cache[f"f{fid}_full_sl_l"])
        b_bal_vits = mix_z(it4_cache[f"f{fid}_in_v2bal"], it4_cache[f"f{fid}_out_v2bal"])
        b_tech_vits = mix_z(it3_cache[f"f{fid}_inner_tech_nt"], it3_cache[f"f{fid}_full_t_nt"])
        b_lin_vitl = mix_z(in_lin, out_lin)
        b_bal_vitl = mix_z(in_bal, out_bal)
        b_tech_vitl = mix_z(in_tech, out_tech)

        # 融合头必须纯 fp32 才能逐位复现 iter4.1 的 ViT-S 臂。
        set_tf32(False)
        base_all = fit_predict_joint_subset(
            features_tr, native_cls_sym_tr, tiers_tr, event_tr, fit_events, np.ones(n_tr, dtype=bool), use_native_cls=False
        )
        oof_probs["baseline_joint"][held_m] = base_all[held_m]
        vitl_cls_all = fit_predict_native_joint(joint_vitl, tiers_tr, event_tr, fit_events)
        oof_probs["joint_vitl_cls"][held_m] = vitl_cls_all[held_m]

        arm_specs = [
            ("iter4_1_v2bal", [b_lin_vits, b_bal_vits, b_tech_vits]),
            ("iter6c_vitl_rep", [b_lin_vitl, b_bal_vitl, b_tech_vitl]),
            (
                "iter6c_vits_vitl_ens",
                [
                    0.5 * (b_lin_vits + b_lin_vitl),
                    0.5 * (b_bal_vits + b_bal_vitl),
                    0.5 * (b_tech_vits + b_tech_vitl),
                ],
            ),
        ]
        exp_of = lambda p4: (p4 * np.arange(4)[None, :]).sum(axis=1)
        fold_full_scores["baseline_joint"][fid] = exp_of(base_all)
        fold_full_scores["joint_vitl_cls"][fid] = exp_of(vitl_cls_all)

        for prefix, col_list in arm_specs:
            ext = (np.stack(col_list, axis=1) * 0.35).astype(np.float32)
            pg, pp = train_explain_away_head(
                np.concatenate([j_scaled, ext], axis=1), tiers_tr, event_tr, times_tr, fit_events, tourney_alpha=0.45
            )
            oof_probs[f"{prefix}_global"][held_m] = pg[held_m]
            oof_probs[f"{prefix}_prog10"][held_m] = pp[held_m]
            fold_full_scores[f"{prefix}_global"][fid] = exp_of(pg)
            fold_full_scores[f"{prefix}_prog10"][fid] = exp_of(pp)

        print(f"  finished outer fold {fid + 1}/{n_folds} in {time.monotonic() - started:.1f}s", flush=True)
        torch.cuda.empty_cache()

    patches_reader.close()
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "iter6c_vitl_branch_cache.npz", **branch_cache_out)
    np.savez(
        args.out / "oof_iter6c_probs.npz",
        fingerprints=np.array(train_fps),
        oof_vitl_slot_lin=oof_vitl_lin,
        oof_vitl_slot_v2_bal=oof_vitl_bal,
        oof_vitl_slot_v2_shuffle=oof_vitl_bal_shuf,
        oof_vitl_tech_nt=oof_vitl_tech,
        **oof_probs,
    )

    # 小体积 CLS 缓存先备份到输出目录，供后续单图组合审计复用，再释放 22.8 GB 分块缓存。
    cls_cache_dir = args.out / "cls_cache"
    cls_cache_dir.mkdir(parents=True, exist_ok=True)
    cls_cache_files = ("native_cls.f32.npy", "native_cls_sym.f32.npy", "fingerprints.json", "identity.json")
    cls_cache_bytes = 0
    for name in cls_cache_files:
        src = args.foundation_vitl / name
        shutil.copy2(src, cls_cache_dir / name)
        cls_cache_bytes += int((cls_cache_dir / name).stat().st_size)

    cache_deleted = False
    cache_freed_bytes = 0
    if not args.smoke and not args.keep_cache and args.foundation_vitl.resolve() == TMP_CACHE.resolve():
        cache_freed_bytes = sum(p.stat().st_size for p in args.foundation_vitl.rglob("*") if p.is_file())
        shutil.rmtree(args.foundation_vitl)
        cache_deleted = True
        print(
            f"  removed temporary ViT-L cache {args.foundation_vitl} ({cache_freed_bytes / 1e9:.2f} GB); "
            f"kept {cls_cache_bytes / 1e6:.1f} MB cls_cache/",
            flush=True,
        )

    peak_rss_gb = monitor.stop()
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
    peak_vram_reserved_gb = torch.cuda.max_memory_reserved() / 1e9

    # ==================== 统一多标尺切片与配对事件检验 ====================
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

    sharp_mean = rigid_tr[:, 1]
    bokeh_pop = rigid_tr[:, 2] - rigid_tr[:, 1]
    shallow_photo = (sharp_mean < np.percentile(sharp_mean, 35)) & (bokeh_pop > np.median(bokeh_pop))
    shallow_aes_088 = aes_088 & shallow_photo[w_088]

    w_win = np.where(tiers_tr[win_l] > tiers_tr[win_r], win_l, win_r)
    l_win = np.where(tiers_tr[win_l] > tiers_tr[win_r], win_r, win_l)
    ev_win = event_tr[w_win]
    aes_win = tiers_tr[l_win] >= 1

    def slice_metrics(scores: np.ndarray) -> dict[str, dict]:
        """在一组逐图分数上输出全部构图/审美/golden 切片的事件宏平均准确率。"""
        return {
            "sim088_all": macro_and_ci(score_margin_correct(scores, w_088, l_088), ev_088),
            "sim088_aes_1to3": macro_and_ci(
                score_margin_correct(scores, w_088[aes_088], l_088[aes_088]), ev_088[aes_088]
            ),
            "win_reframe": macro_and_ci(score_margin_correct(scores, w_win[aes_win], l_win[aes_win]), ev_win[aes_win]),
            "shallow_aes_1to3": macro_and_ci(
                score_margin_correct(scores, w_088[shallow_aes_088], l_088[shallow_aes_088]), ev_088[shallow_aes_088]
            ),
            "golden_all": macro_and_ci(score_margin_correct(scores, g_win, g_los), g_ev),
            "golden_gap1": macro_and_ci(score_margin_correct(scores, g_win[g_gap == 1], g_los[g_gap == 1]), g_ev[g_gap == 1]),
            "golden_gap2": macro_and_ci(score_margin_correct(scores, g_win[g_gap == 2], g_los[g_gap == 2]), g_ev[g_gap == 2]),
            "golden_gap_ge3": macro_and_ci(
                score_margin_correct(scores, g_win[g_gap >= 3], g_los[g_gap >= 3]), g_ev[g_gap >= 3]
            ),
        }

    vits_slot_lin = it2b_oof["slot_linear_mean"]
    vits_slot_bal = it4_oof["oof_v2_bal"]
    vits_slot_bal_shuf = it4_oof["oof_v2_bal_shuf"]
    vits_tech_nt = it1_oof["tech_no_tie_mean"]

    stage_a_branches: dict[str, dict] = {}
    for name, scores in (
        ("vitl_slot_lin", oof_vitl_lin),
        ("vitl_slot_v2_bal", oof_vitl_bal),
        ("vitl_slot_v2_shuffle", oof_vitl_bal_shuf),
        ("vitl_tech_nt", oof_vitl_tech),
        ("vits_slot_lin", vits_slot_lin),
        ("vits_slot_v2_bal", vits_slot_bal),
        ("vits_slot_v2_shuffle", vits_slot_bal_shuf),
        ("vits_tech_nt", vits_tech_nt),
    ):
        stage_a_branches[name] = slice_metrics(np.asarray(scores, dtype=np.float64))

    def branch_diff(a: str, b: str) -> dict[str, dict]:
        """两支单分支在各切片上做配对事件差与 95% 事件 bootstrap 区间。"""
        return {
            key: paired_event_diff(stage_a_branches[a][key], stage_a_branches[b][key])
            for key in (
                "sim088_all",
                "sim088_aes_1to3",
                "win_reframe",
                "shallow_aes_1to3",
                "golden_all",
                "golden_gap1",
                "golden_gap_ge3",
            )
        }

    stage_a_pairs = {
        "vitl_slot_v2_bal_minus_vitl_slot_v2_shuffle": branch_diff("vitl_slot_v2_bal", "vitl_slot_v2_shuffle"),
        "vitl_slot_v2_bal_minus_vits_slot_v2_bal": branch_diff("vitl_slot_v2_bal", "vits_slot_v2_bal"),
        "vitl_slot_lin_minus_vits_slot_lin": branch_diff("vitl_slot_lin", "vits_slot_lin"),
        "vitl_tech_nt_minus_vits_tech_nt": branch_diff("vitl_tech_nt", "vits_tech_nt"),
        "vits_slot_v2_bal_minus_vits_slot_v2_shuffle": branch_diff("vits_slot_v2_bal", "vits_slot_v2_shuffle"),
    }
    stage_a_seed_corr = {k: float(np.mean(v)) for k, v in seed_corr_log.items()}

    abs_pairs_tr = load_train_abs_pairs(
        AUDIT_PIPELINE_ROOT / "abs_pairs_v2_sessions_20260924/pairs_train.csv", pos_of_fp
    )
    retouched_events = [ev for ev in train_events if np.any(retouched_tr[event_tr == ev] == 1)]

    results: dict[str, dict] = {}
    for m_name in methods:
        p4 = oof_probs[m_name]
        exp_sc = (p4 * np.arange(4)[None, :]).sum(axis=1)
        p_ge3 = p4[:, 3]
        ap = {1: {}, 2: {}, 3: {}}
        rand = {1: [], 3: []}
        rec4 = {}
        for ev in train_events:
            em = event_tr == ev
            t_ev = tiers_tr[em]
            pv = p4[em]
            for thr in (1, 2, 3):
                rk = binary_ranking(t_ev >= thr, pv[:, thr:].sum(axis=1))
                ap[thr][ev] = rk["ap"]
                if thr in rand:
                    rand[thr].append(rk["random_ap"])
            pred_c = np.argmax(pv, axis=1)
            rec4[ev] = float(np.mean([float((pred_c[t_ev == c] == c).mean()) for c in range(4) if np.any(t_ev == c)]))
        ret_ap_by_ev = {
            ev: binary_ranking(retouched_tr[event_tr == ev] == 1, p_ge3[event_tr == ev])["ap"]
            for ev in retouched_events
        }
        entry = {
            "ap_ge1": float(np.mean(list(ap[1].values()))),
            "ap_ge2": float(np.mean(list(ap[2].values()))),
            "ap_ge3": float(np.mean(list(ap[3].values()))),
            "random_ap_ge3": float(np.mean(rand[3])),
            "ap3_gap_closure": float((np.mean(list(ap[3].values())) - np.mean(rand[3])) / (1.0 - np.mean(rand[3]))),
            "balanced_recall_4tier": float(np.mean(list(rec4.values()))),
            "between_segment_variance_share": between_segment_variance_share(p_ge3, event_tr, seg_tr, train_events),
            "abs_heldout_dstar_ge2": eval_abs_heldout(fold_full_scores[m_name], run_folds, event_tr, abs_pairs_tr, min_dstar=2),
            "retouched_ap": float(np.mean(list(ret_ap_by_ev.values()))) if ret_ap_by_ev else None,
            "by_event_ap3": ap[3],
            "by_event_ap1": ap[1],
            "by_event_rec4": rec4,
            "taohong_botanical_ap3": ap[3].get("2026-3-29 桃红柳绿"),
        }
        entry.update(slice_metrics(exp_sc))
        results[m_name] = entry

    def method_diff(cand: str, ref: str) -> dict[str, dict]:
        """两个整场融合方法在各标尺上的配对事件差与 95% 事件 bootstrap 区间。"""
        c_r, r_r = results[cand], results[ref]
        out = {
            "ap_ge3": paired_event_diff({"by_event": c_r["by_event_ap3"]}, {"by_event": r_r["by_event_ap3"]}),
            "ap_ge1": paired_event_diff({"by_event": c_r["by_event_ap1"]}, {"by_event": r_r["by_event_ap1"]}),
            "rec4": paired_event_diff({"by_event": c_r["by_event_rec4"]}, {"by_event": r_r["by_event_rec4"]}),
        }
        for key in ("sim088_all", "sim088_aes_1to3", "win_reframe", "shallow_aes_1to3", "golden_all", "golden_gap_ge3"):
            out[key] = paired_event_diff(c_r[key], r_r[key])
        return out

    stage_b_pairs = {
        "joint_vitl_cls_vs_baseline_joint": method_diff("joint_vitl_cls", "baseline_joint"),
        "vitl_rep_vs_iter4_1_global": method_diff("iter6c_vitl_rep_global", "iter4_1_v2bal_global"),
        "vitl_rep_vs_iter4_1_prog10": method_diff("iter6c_vitl_rep_prog10", "iter4_1_v2bal_prog10"),
        "ens_vs_iter4_1_global": method_diff("iter6c_vits_vitl_ens_global", "iter4_1_v2bal_global"),
        "ens_vs_iter4_1_prog10": method_diff("iter6c_vits_vitl_ens_prog10", "iter4_1_v2bal_prog10"),
        "ens_vs_vitl_rep_global": method_diff("iter6c_vits_vitl_ens_global", "iter6c_vitl_rep_global"),
        "ens_vs_vitl_rep_prog10": method_diff("iter6c_vits_vitl_ens_prog10", "iter6c_vitl_rep_prog10"),
    }

    reproduction = {}
    if not args.smoke:
        for arm in ("iter4_1_v2bal_global", "iter4_1_v2bal_prog10"):
            ref_p4 = it4_oof[arm]
            reproduction[f"{arm}_max_abs_prob_diff"] = float(
                np.max(np.abs(oof_probs[arm] - ref_p4))
            )
        reproduction["max_abs_prob_diff"] = max(reproduction.values())
        if reproduction["max_abs_prob_diff"] > 1e-5:
            raise AssertionError(f"ViT-S 融合臂未能逐位复现 iter4.1: {reproduction}")

    report = {
        "experiment": "iter6c_vitl_soft_slot_20261128",
        "scope": "v2 train 14 events 3-fold OOF with nested inner-2-fold event CV; val and test strictly untouched",
        "dry_run": bool(args.smoke),
        "backbone_swap": {
            "from": {
                "backbone": identity_vits["format"],
                "hidden_size": 384,
                "foundation": str(args.foundation_vits),
            },
            "to": {
                "backbone": identity_vitl["backbone"],
                "hidden_size": identity_vitl["hidden_size"],
                "foundation": str(args.foundation_vitl),
                "max_f16_cos_drop_sample": identity_vitl["max_f16_cos_drop_sample"],
            },
            "single_variable": "仅底层 patch/CLS 特征骨干；超参、抽样器、融合头、种子派生方式不变",
        },
        "config": {
            "proto_k": PROTO_K,
            "slot_dim": SLOT_DIM,
            "genres": N_GENRES,
            "slot_lin_steps": SLOT_LIN_STEPS,
            "slot_bal_steps": SLOT_BAL_STEPS,
            "tech_steps": TECH_STEPS,
            "pair_batch": PAIR_BATCH,
            "tech_micro_pairs": TECH_MICRO_PAIRS,
            "tech_gpu_rows": TECH_GPU_ROWS,
            "tech_host_rows": TECH_HOST_ROWS,
            "tech_pred_batch": TECH_PRED_BATCH,
            "outer_seeds": 3,
            "inner_seeds": 2,
            "slot_chunk": SLOT_CHUNK,
            "joint_vitl_cls_dim": int(joint_vitl.shape[1]),
            "baseline_joint_dim": int(features["joint"].shape[1]),
            "threadpool_limit": 2,
            "tf32_slot_and_tech": True,
            "tf32_fusion": False,
        },
        "resources": {
            "peak_rss_gb": peak_rss_gb,
            "peak_vram_allocated_gb": peak_vram_gb,
            "peak_vram_reserved_gb": peak_vram_reserved_gb,
            "native_patches_gb": patches_bytes / 1e9,
            "slot_single_pass_read_gb": slot_pass_bytes / 1e9,
            "total_native_token_read_gb": patches_reader.bytes_read / 1e9,
            "temp_cache_dir": str(args.foundation_vitl),
            "temp_cache_deleted": cache_deleted,
            "temp_cache_freed_gb": cache_freed_bytes / 1e9,
            "cls_cache_dir": str(cls_cache_dir),
            "cls_cache_bytes": cls_cache_bytes,
        },
        "seed_log": seed_log,
        "folds_run": n_folds,
        "branch_cache": {
            "file": "iter6c_vitl_branch_cache.npz",
            "f{fid}_in_vitl_*": "内层两半事件互评给出的外层拟合折内样本外原始分数（fit events 行有效）",
            "f{fid}_out_vitl_*": "外层完整拟合折三种子均值的原始分数（全行有效）",
            "f{fid}_seeds_out_vitl_*": "外层逐种子原始分数 [3, photos]，供跨种子相关与组合复用",
        },
        "cross_seed_correlation": stage_a_seed_corr,
        "reproduction_gate_iter4_1": reproduction,
        "stage_a": {
            "branches": stage_a_branches,
            "paired_event_diffs": stage_a_pairs,
        },
        "stage_b": {
            "methods": results,
            "paired_event_diffs": stage_b_pairs,
        },
        "provenance": {
            "vitl_identity_sha256": vitl_identity_sha,
            "vits_identity_sha256": vits_identity_sha,
            "iter3_branch_cache_sha256": iter3_sha,
            "iter4_v2bal_cache_sha256": iter4_sha,
            "script_sha256": digest(Path(__file__)),
            "elapsed_seconds": round(time.monotonic() - started, 2),
        },
    }
    write_json(args.out / "report.json", sanitize_json(report))

    print("\n=== STAGE A: STANDALONE ViT-L BRANCHES VS ViT-S (v2 train 14-event OOF) ===", flush=True)
    hdr = (
        f"{'Branch':26s} | {'SimAll':6s} | {'Sim1-3':6s} | {'WinRefr':7s} | {'Shal1-3':7s} "
        f"| {'Golden':6s} | {'G_gap1':6s} | {'G_gap3':6s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for name, bd in stage_a_branches.items():
        print(
            f"{name:26s} | {bd['sim088_all']['event_macro']:.4f} | {bd['sim088_aes_1to3']['event_macro']:.4f} "
            f"| {bd['win_reframe']['event_macro']:.4f} | {bd['shallow_aes_1to3']['event_macro']:.4f} "
            f"| {bd['golden_all']['event_macro']:.4f} | {bd['golden_gap1']['event_macro']:.4f} "
            f"| {bd['golden_gap_ge3']['event_macro']:.4f}",
            flush=True,
        )
    for k, dv in stage_a_pairs.items():
        d = dv["sim088_aes_1to3"]
        w = dv["win_reframe"]
        print(
            f"  {k:52s} | dSim1-3={d['mean']:+.4f} {d['event_bootstrap95']} "
            f"| dWinRefr={w['mean']:+.4f} {w['event_bootstrap95']}",
            flush=True,
        )
    print(f"  cross-seed corr (outer 3 seeds): {stage_a_seed_corr}", flush=True)

    print("\n=== STAGE B: EXPLAIN-AWAY WHOLE-EVENT FUSION (v2 train 14-event OOF) ===", flush=True)
    hdr2 = (
        f"{'Method':30s} | {'AP>=3':6s} | {'AP>=1':6s} | {'Rec4':6s} | {'SegVar':6s} | {'SimAll':6s} "
        f"| {'Sim1-3':6s} | {'WinRefr':7s} | {'Golden':6s} | {'G_gap3':6s} | {'AbsD2':6s}"
    )
    print(hdr2, flush=True)
    print("-" * len(hdr2), flush=True)
    for m_name in methods:
        r = results[m_name]
        print(
            f"{m_name:30s} | {r['ap_ge3']:.4f} | {r['ap_ge1']:.4f} | {r['balanced_recall_4tier']:.4f} "
            f"| {r['between_segment_variance_share']:.4f} | {r['sim088_all']['event_macro']:.4f} "
            f"| {r['sim088_aes_1to3']['event_macro']:.4f} | {r['win_reframe']['event_macro']:.4f} "
            f"| {r['golden_all']['event_macro']:.4f} | {r['golden_gap_ge3']['event_macro']:.4f} "
            f"| {r['abs_heldout_dstar_ge2']:.4f}",
            flush=True,
        )
    print("\n=== STAGE B PAIRED EVENT DIFFS (95% bootstrap CI) ===", flush=True)
    for k, dv in stage_b_pairs.items():
        a3, gd, sm = dv["ap_ge3"], dv["golden_all"], dv["sim088_aes_1to3"]
        print(
            f"  {k:36s} | dAP>=3={a3['mean']:+.4f} {a3['event_bootstrap95']} "
            f"| dGolden={gd['mean']:+.4f} {gd['event_bootstrap95']} "
            f"| dSim1-3={sm['mean']:+.4f} {sm['event_bootstrap95']}",
            flush=True,
        )
    if reproduction:
        print(f"\n  reproduction gate (iter4.1 ViT-S fusion arm): {reproduction}", flush=True)
    print(
        f"\n  resources: peak RSS={peak_rss_gb:.2f} GB, peak VRAM allocated={peak_vram_gb:.2f} GB "
        f"(reserved {peak_vram_reserved_gb:.2f} GB), single-pass slot read={slot_pass_bytes / 1e9:.2f} GB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
