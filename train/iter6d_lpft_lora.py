"""迭代 6D：纯净两阶段 LP-FT 骨干微调终裁（仅 v2 train 14 事件嵌套互评）。

复用 `native-mid-l8-v1-train-20261127` 已过一致性闸的双镜像第 8 层冻结隐状态缓存，在
`外层 3 折 × 内层两半事件` 嵌套互评下做严格单变量 `Stage 2 (LP-FT) − Stage 1 (Frozen LP)` 对照：

- `stage1_frozen_lp`：只看冻结骨干产出的 198 维可微软槽视图，训练纯 `873` 参数
  `GenreGatedMirrorScorer`（`850 步 × 256 对`，外层三种子、内层两半各两种子），无卷积旁路、无 GRL；
- `stage2_lpft_lora`：完全冻结同一读出头与 `(centers, z_mu, z_sd)`，仅在
  `model.layer[10..11]` 的注意力四投影注入 `r=4` LoRA（`B` 零初始化，`150 步 × 48 对`），
  `layer[9]` 冻结且前向不存激活；
- 融合：在 `[b_lin, b_v2bal, b_tnt]` 上 1:1 替换 Stage 1 / Stage 2，或在原三支上追加 Stage 2 第四支。

Stage 1 与 Stage 2 使用同一个可微 `diff_soft_slot_v2_batch` 抽取 198 维视图，`B=0` 时前向数学全等，
因此两阶段差异只来自 `layer[10..11]` 的 LoRA 短步微调。资源纪律：只把两个 `45 MB` 的模长数组
读入内存，双镜像方向缓存经 `NpyRowReader` 从 `TEMP_ROOT/mid_l8_tmp`
顺序按需读取；禁止 mmap、禁止 `open_memmap`、禁止多进程，`finally` 中彻底删除临时目录。
严禁触碰 val 与 test。
"""
from __future__ import annotations

import argparse
import copy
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
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "audit"))
sys.path.insert(0, str(ROOT))
from photodb_paths import ANNOTATION_ROOT, AUDIT_PIPELINE_ROOT, CACHE_ROOT, PHOTOS_DB, TEMP_ROOT, TRAIN_PIPELINE_ROOT  # noqa: E402
import rating_baseline as rb
from evaluation_protocol import binary_ranking, digest, write_json
from golden_label_check import pair_rows, read_groups
from iter1_tech_factor import audit_and_classify_pairs, macro_and_ci, paired_event_diff, score_margin_correct
from iter2_partition_comp import (
    BalancedSegmentSampler,
    between_segment_variance_share,
    build_clean_global_phys,
    build_within_segment_window_pairs,
    eval_abs_heldout,
    load_train_abs_pairs,
)
from iter2b_soft_slot_comp import FG_TEMP, PROTO_K, PROTO_TEMP
from iter3_tournament_and_fusion import fit_predict_joint_subset, train_explain_away_head, zscore_by_event
from iter4_decoupled_and_burst import GENRE_CTX_IDX, GenreGatedMirrorScorer, extract_soft_slot_v2_batch
from scene_comparator import segments_of, similar_edges
from within_scene_audit import capture_seconds

DEFAULT_MODEL_DIR = Path.home() / ".cache/modelscope/hub/models/facebook/dinov3-vits16-pretrain-lvd1689m"
DEFAULT_MID = CACHE_ROOT / "native-mid-l8-v1-train-20261127"
DEFAULT_FOUNDATION = CACHE_ROOT / "native-foundation-v1-train-20261125"
DEFAULT_OUT = TRAIN_PIPELINE_ROOT / "iter6d_lpft_lora_20261128"
TMP_DIR = TEMP_ROOT / "mid_l8_tmp"

PREFIX_TOKENS = 5  # 1 CLS + 4 register tokens
SPLIT_LAYER = 9
NATIVE_TOKENS = 864
LORA_R = 4
LORA_ALPHA = 8.0
LORA_DROPOUT = 0.05
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
LORA_LAYERS = (1, 2)  # 适配器内下标：1 -> layer[10]，2 -> layer[11]

STAGE1_STEPS = 850
STAGE1_BATCH = 256
STAGE1_LR = 2e-3
STAGE1_WD = 0.30

STAGE2_STEPS = 150
STAGE2_BATCH_PAIRS = 48
STAGE2_MICRO_PAIRS = 24
STAGE2_LR = 3e-5
STAGE2_WD = 0.05
STAGE2_WARMUP = 15
CLIP_NORM = 1.0

SAMPLING_SEED = 20261128
TOKENS_PER_PHOTO = 128
STREAM_BATCH = 64
EXT_SCALE = 0.35
TOURNEY_ALPHA = 0.45
AP3_UPGRADE_THRESHOLD = 0.235

PARITY_MIN_COS = 0.9995
DIFF_PARITY_MAX = 1e-5
ZERO_INIT_MAX = 1e-4
REPRO_MAX = 1e-5
PANELS = (
    "sim088_all",
    "sim088_aes_1to3",
    "win_reframe",
    "shallow_aes_1to3",
    "golden_all",
    "golden_gap1",
    "golden_gap_ge3",
)


# ----------------------------------------------------------------------------- 按行读取 npy


class NpyRowReader:
    """普通文件句柄 + 头部偏移的按行读取器：只在当前小 batch 缓冲区内落地，不常驻全量数组。"""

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
        if len(self.shape) < 2:
            raise ValueError(f"{self.path.name} 不是二维以上数组: {self.shape}")
        self.row_shape = self.shape[1:]
        self.row_bytes = int(np.prod(self.row_shape)) * self.dtype.itemsize
        if self.row_bytes <= 0:
            raise ValueError(f"{self.path.name} 行字节数为零")

    def __len__(self) -> int:
        return self.shape[0]

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def read_row(self, index: int) -> np.ndarray:
        out = np.empty(self.row_shape, dtype=self.dtype)
        self._handle.seek(self.data_offset + int(index) * self.row_bytes)
        read = self._handle.readinto(memoryview(out).cast("B"))
        if read != self.row_bytes:
            raise IOError(f"{self.path.name} 行 {index} 读取不完整: {read}/{self.row_bytes}")
        return out

    def read_rows_batch(self, indices) -> np.ndarray:
        """按给定顺序读入一个小 batch（相邻行合并为一次顺序读，输出顺序与输入一致）。"""
        idx = np.asarray(indices, dtype=np.int64)
        out = np.empty((len(idx),) + self.row_shape, dtype=self.dtype)
        if len(idx) == 0:
            return out
        view = memoryview(out).cast("B")
        pos = 0
        while pos < len(idx):
            end = pos + 1
            while end < len(idx) and idx[end] == idx[end - 1] + 1:
                end += 1
            run = idx[pos:end]
            self._handle.seek(self.data_offset + int(run[0]) * self.row_bytes)
            read = self._handle.readinto(view[pos * self.row_bytes : end * self.row_bytes])
            if read != (end - pos) * self.row_bytes:
                raise IOError(f"{self.path.name} 行段 {run[0]}..{run[-1]} 读取不完整")
            pos = end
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


# ----------------------------------------------------------------------------- 骨干：最后两层 LoRA


class LoRALinear(nn.Module):
    """冻结线性基座 + 零初始化低秩增量：`B` 全零时前向与基座逐位全等。"""

    def __init__(self, base_linear: nn.Linear, r: int = LORA_R, alpha: float = LORA_ALPHA, dropout: float = LORA_DROPOUT):
        super().__init__()
        self.base = base_linear
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.A = nn.Linear(base_linear.in_features, r, bias=False)
        self.B = nn.Linear(r, base_linear.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scaling = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.B(self.A(self.drop(x))) * self.scaling


class LPFTAdapter(nn.Module):
    """深拷贝的 `model.layer[9..11] + norm` 续跑段：第 9 层冻结且不建激活图，输出单位化分块。"""

    def __init__(self, blocks: nn.ModuleList, final_norm: nn.Module):
        super().__init__()
        self.blocks = blocks
        self.final_norm = final_norm

    def forward(self, hidden: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        with torch.no_grad():
            x = self.blocks[0](hidden, position_embeddings=rope)
        for blk in self.blocks[1:]:
            x = blk(x, position_embeddings=rope)
        x = self.final_norm(x)
        return F.normalize(x[:, PREFIX_TOKENS:, :], dim=-1)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]


def build_lpft_adapter(model) -> LPFTAdapter:
    """复制 `layer[9..11] + norm`，冻结全部基座参数，仅在 layer[10..11] 注意力四投影注入 `B=0` LoRA。"""
    blocks = copy.deepcopy(model.model.layer[SPLIT_LAYER:])
    final_norm = copy.deepcopy(model.norm)
    for param in blocks.parameters():
        param.requires_grad_(False)
    for param in final_norm.parameters():
        param.requires_grad_(False)
    for layer_pos in LORA_LAYERS:
        blk = blocks[layer_pos]
        for name in LORA_TARGETS:
            setattr(blk.attention, name, LoRALinear(getattr(blk.attention, name)))
    return LPFTAdapter(blocks, final_norm).cuda()


def forward_top3(model, hidden: torch.Tensor, rope) -> torch.Tensor:
    """冻结 `model.layer[9..11] + norm` 续跑并返回 `[B, 864, 384]` 单位化分块。"""
    x = hidden
    for blk in model.model.layer[SPLIT_LAYER:]:
        x = blk(x, position_embeddings=rope)
    x = model.norm(x)
    return F.normalize(x[:, PREFIX_TOKENS:, :], dim=-1)


# ----------------------------------------------------------------------------- 可微 198 维软槽特征


def diff_soft_slot_base190(
    u_hw: torch.Tensor, cv_hw: torch.Tensor, global_phys: torch.Tensor, centers: torch.Tensor
) -> torch.Tensor:
    """`extract_soft_slot_batch` 的可微转写（同一运算序列，去掉 no_grad 以回传 `u_hw` 梯度）。"""
    b, h, w, _ = u_hw.shape
    device = u_hw.device
    total = float(h * w)

    ys = ((torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h) - 0.5
    xs = ((torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w) - 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    rim_mask = torch.zeros((h, w), device=device, dtype=torch.float32)
    rim_mask[0, :] = 1.0
    rim_mask[-1, :] = 1.0
    rim_mask[:, 0] = 1.0
    rim_mask[:, -1] = 1.0

    outer2_mask = torch.zeros((h, w), device=device, dtype=torch.float32)
    outer2_mask[:2, :] = 1.0
    outer2_mask[-2:, :] = 1.0
    outer2_mask[:, :2] = 1.0
    outer2_mask[:, -2:] = 1.0
    inner_mask = 1.0 - outer2_mask

    perm = u_hw.permute(0, 3, 1, 2)
    loc_mean = F.normalize(F.avg_pool2d(F.pad(perm, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1), dim=1)
    loc_mean = loc_mean.permute(0, 2, 3, 1)
    local_anom = (1.0 - (u_hw * loc_mean).sum(dim=-1)).clamp_min(0.0)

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

    sim = torch.matmul(u_hw, centers.T)
    p_role = torch.softmax(sim / PROTO_TEMP, dim=-1)
    mass_k = p_role.mean(dim=(1, 2))
    w_k = p_role / (p_role.sum(dim=(1, 2), keepdim=True) + 1e-5)

    cx_k = (w_k * xx[None, :, :, None]).sum(dim=(1, 2))
    cy_k = (w_k * yy[None, :, :, None]).sum(dim=(1, 2))
    abs_cx_k = cx_k.abs()
    abs_cy_k = cy_k.abs()
    thirds_k = torch.exp(-(((abs_cx_k - 1.0 / 6.0) ** 2 + (abs_cy_k - 1.0 / 6.0) ** 2) / 0.025))

    var_x = (w_k * (xx[None, :, :, None] - cx_k[:, None, None, :]) ** 2).sum(dim=(1, 2))
    var_y = (w_k * (yy[None, :, :, None] - cy_k[:, None, None, :]) ** 2).sum(dim=(1, 2))
    spread_k = torch.sqrt(var_x + var_y + 1e-6)

    edge_salience = 0.25 + local_anom + bnd
    rim_denom = rim_mask.sum().clamp_min(1.0)
    border_trunc_k = ((p_role * (rim_mask[None, :, :] * edge_salience).unsqueeze(-1)).sum(dim=(1, 2))) / rim_denom

    sharp_map = cv_hw[:, 0, :, :]
    acuity_map = cv_hw[:, 1, :, :]
    drag_map = cv_hw[:, 3, :, :]
    cont_map = cv_hw[:, 6, :, :]
    sharp_global = sharp_map.mean(dim=(1, 2)).unsqueeze(-1)
    presence_gate = mass_k / (mass_k + 0.02)
    role_sharp_k = presence_gate * ((w_k * sharp_map.unsqueeze(-1)).sum(dim=(1, 2)) - sharp_global)

    role_block = torch.cat(
        [mass_k, cx_k, cy_k, abs_cx_k, abs_cy_k, thirds_k, spread_k, border_trunc_k, role_sharp_k], dim=-1
    )

    outer_n = outer2_mask.sum().clamp_min(1.0)
    inner_n = inner_mask.sum().clamp_min(1.0)
    anom_outer_mean = (local_anom * outer2_mask[None]).sum(dim=(1, 2)) / outer_n
    anom_inner_mean = (local_anom * inner_mask[None]).sum(dim=(1, 2)) / inner_n
    anom_edge_ratio = anom_outer_mean - anom_inner_mean
    anom_flat = local_anom.reshape(b, -1)
    anom_p90 = torch.quantile(anom_flat, 0.90, dim=1)
    anom_p98 = torch.quantile(anom_flat, 0.98, dim=1)
    anom_rim_max = (local_anom * rim_mask[None]).reshape(b, -1).amax(dim=1)

    bnd_outer = (bnd * outer2_mask[None]).sum(dim=(1, 2)) / outer_n
    bnd_inner = (bnd * inner_mask[None]).sum(dim=(1, 2)) / inner_n
    bnd_edge_diff = bnd_outer - bnd_inner

    mean_u = F.normalize(u_hw.mean(dim=(1, 2), keepdim=True), dim=-1)
    rar = (1.0 - (u_hw * mean_u).sum(dim=-1)).clamp_min(0.0)
    fg = torch.softmax(rar.reshape(b, -1) / FG_TEMP, dim=-1).reshape(b, h, w)
    fg_cx = (fg * xx[None]).sum(dim=(1, 2))
    fg_cy = (fg * yy[None]).sum(dim=(1, 2))
    fg_abs_cx = fg_cx.abs()
    fg_abs_cy = fg_cy.abs()
    fg_thirds = torch.exp(-(((fg_abs_cx - 1.0 / 6.0) ** 2 + (fg_abs_cy - 1.0 / 6.0) ** 2) / 0.025))
    fg_sx = torch.sqrt((fg * (xx[None] - fg_cx[:, None, None]) ** 2).sum(dim=(1, 2)) + 1e-6)
    fg_sy = torch.sqrt((fg * (yy[None] - fg_cy[:, None, None]) ** 2).sum(dim=(1, 2)) + 1e-6)
    fg_rim_lr = fg[:, :, 0].sum(dim=1) + fg[:, :, -1].sum(dim=1)
    fg_rim_top = fg[:, 0, :].sum(dim=1)
    fg_rim_bot = fg[:, -1, :].sum(dim=1)

    u_flip = torch.flip(u_hw, dims=[2])
    mirror_cos = (u_hw * u_flip).sum(dim=-1)
    sym_lr_all = mirror_cos.mean(dim=(1, 2))
    w_q1, w_q3 = w // 4, w - (w // 4)
    sym_lr_mid = mirror_cos[:, :, w_q1:w_q3].mean(dim=(1, 2))

    row_diff = vert_diff.mean(dim=2)
    row_w = torch.softmax(row_diff / 0.05, dim=1)
    row_y = (((torch.arange(h - 1, device=device, dtype=torch.float32) + 1.0) / h) - 0.5)[None, :]
    horizon_strength = (row_w * row_diff).sum(dim=1)
    horizon_abs_y = (row_w * row_y).sum(dim=1).abs()
    horizon_thirds_y = torch.exp(-((horizon_abs_y - 1.0 / 6.0) ** 2) / 0.02)

    col_diff = horiz_diff.mean(dim=1)
    col_w = torch.softmax(col_diff / 0.05, dim=1)
    vsplit_strength = (col_w * col_diff).sum(dim=1)
    rar_entropy = -(fg * (fg.clamp_min(1e-8)).log()).sum(dim=(1, 2)) / math.log(total)

    comp_block = torch.stack(
        [
            anom_outer_mean,
            anom_inner_mean,
            anom_edge_ratio,
            anom_p90,
            anom_p98,
            anom_rim_max,
            bnd_outer,
            bnd_inner,
            bnd_edge_diff,
            fg_cx,
            fg_cy,
            fg_abs_cx,
            fg_abs_cy,
            fg_thirds,
            fg_sx,
            fg_sy,
            fg_rim_lr,
            fg_rim_top,
            fg_rim_bot,
            sym_lr_all,
            sym_lr_mid,
            horizon_strength,
            horizon_abs_y,
            horizon_thirds_y,
            vsplit_strength,
            rar_entropy,
        ],
        dim=-1,
    )

    fg_sharp_pop = (fg * sharp_map).sum(dim=(1, 2)) - sharp_map.mean(dim=(1, 2))
    center_sharp_pop = (sharp_map * inner_mask[None]).sum(dim=(1, 2)) / inner_n - (
        sharp_map * outer2_mask[None]
    ).sum(dim=(1, 2)) / outer_n
    fg_acuity_pop = (fg * acuity_map).sum(dim=(1, 2)) - acuity_map.mean(dim=(1, 2))
    fg_cont_pop = (fg * cont_map).sum(dim=(1, 2)) - cont_map.mean(dim=(1, 2))
    fg_drag_exp = (fg * drag_map).sum(dim=(1, 2))
    acuity_p95 = torch.quantile(acuity_map.reshape(b, -1), 0.95, dim=1)

    rel_roll = global_phys[:, 1] * global_phys[:, 4] * global_phys[:, 2]
    weighted_v_lean = torch.log1p(global_phys[:, 7].clamp_min(0.0)) * global_phys[:, 8]

    phys_block = torch.cat(
        [
            torch.stack([fg_sharp_pop, center_sharp_pop, fg_acuity_pop, fg_cont_pop, fg_drag_exp, acuity_p95], dim=-1),
            global_phys,
            torch.stack([rel_roll, weighted_v_lean], dim=-1),
        ],
        dim=-1,
    )
    return torch.cat([role_block, comp_block, phys_block], dim=-1)


def diff_soft_slot_v2_batch(
    u_hw: torch.Tensor, cv_hw: torch.Tensor, global_phys: torch.Tensor, centers: torch.Tensor
) -> torch.Tensor:
    """`extract_soft_slot_v2_batch` 的可微转写：190 维软槽 + 8 维景深/合焦截断不变量，输出 `[B, 198]`。"""
    base190 = diff_soft_slot_base190(u_hw, cv_hw, global_phys, centers)
    b, h, w, _ = u_hw.shape
    device = u_hw.device

    rim_mask = torch.zeros((h, w), device=device, dtype=torch.float32)
    rim_mask[0, :] = rim_mask[-1, :] = rim_mask[:, 0] = rim_mask[:, -1] = 1.0
    outer2_mask = torch.zeros((h, w), device=device, dtype=torch.float32)
    outer2_mask[:2, :] = outer2_mask[-2:, :] = outer2_mask[:, :2] = outer2_mask[:, -2:] = 1.0
    inner_mask = 1.0 - outer2_mask

    sharp_map = cv_hw[:, 0, :, :]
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


# ----------------------------------------------------------------------------- 缓存与视图


def _restore_hidden(reader: NpyRowReader, norm_arr: np.ndarray, mid_rows: np.ndarray) -> torch.Tensor:
    """按落盘约定还原 `h = dir_f16.float() * norm_f32`（小 batch 直读，不建全量数组）。"""
    direction = torch.from_numpy(reader.read_rows_batch(mid_rows))
    norm = torch.from_numpy(np.asarray(norm_arr[mid_rows], dtype=np.float32))
    return direction.cuda(non_blocking=True).float() * norm.cuda(non_blocking=True).unsqueeze(-1)


def _cv_hw(cv_native: np.ndarray, mid_rows: np.ndarray, shape: tuple[int, int]) -> torch.Tensor:
    hp, wp = shape
    return (
        torch.from_numpy(np.asarray(cv_native[mid_rows]))
        .cuda(non_blocking=True)
        .float()
        .reshape(len(mid_rows), 7, hp, wp)
    )


def bucket_photos(grid_shapes: np.ndarray, photos: np.ndarray) -> list[tuple[tuple[int, int], np.ndarray]]:
    """按原生网格把照片下标切成桶，返回 `[((hp, wp), 桶内位置)]`。"""
    shapes = grid_shapes[photos]
    out = []
    for hp, wp in np.unique(shapes, axis=0):
        sel = np.flatnonzero((shapes[:, 0] == hp) & (shapes[:, 1] == wp))
        out.append(((int(hp), int(wp)), sel))
    return out


def build_cv_native(packed_path: Path, shapes: np.ndarray) -> np.ndarray:
    """把 7×32×32 CV 平面在内存里双线性重采样到每图原生网格 `[N, 7, 864]` fp16（不落盘）。"""
    with np.load(packed_path, allow_pickle=False) as arc:
        planes = arc["spatial_planes"]
    out = np.empty((len(shapes), 7, NATIVE_TOKENS), dtype=np.float16)
    for hp, wp in np.unique(shapes, axis=0):
        hp, wp = int(hp), int(wp)
        rows = np.flatnonzero((shapes[:, 0] == hp) & (shapes[:, 1] == wp))
        for start in range(0, len(rows), 512):
            chunk = rows[start : start + 512]
            tensor = torch.from_numpy(planes[chunk].astype(np.float32))
            resized = F.interpolate(tensor, size=(hp, wp), mode="bilinear", align_corners=False)
            out[chunk] = resized.reshape(len(chunk), 7, NATIVE_TOKENS).numpy().astype(np.float16)
        print(f"  cv native {hp}x{wp}: {len(rows)} photos", flush=True)
    return out


@torch.no_grad()
def precompute_sampled_tokens(ctx: SimpleNamespace) -> np.ndarray:
    """第 1 遍流式：只读 `h8_orig`，每图抽 128 个冻结单位分块，得到 `[N, 128, 384]` fp16。"""
    sampled = np.empty((ctx.n_all, TOKENS_PER_PHOTO, 384), dtype=np.float16)
    mid_rows_all = np.arange(ctx.n_all, dtype=np.int64)
    started = time.monotonic()
    done = 0
    for shape, sel in bucket_photos(ctx.shapes_mid, mid_rows_all):
        hp, wp = shape
        rows = mid_rows_all[sel]
        rope = ctx.rope[f"{hp}x{wp}"]
        for start in range(0, len(rows), STREAM_BATCH):
            chunk = rows[start : start + STREAM_BATCH]
            hidden = _restore_hidden(ctx.dir_o, ctx.norm_o, chunk)
            u = forward_top3(ctx.model, hidden, rope)
            picks = np.stack(
                [np.random.default_rng([SAMPLING_SEED, int(row)]).choice(NATIVE_TOKENS, TOKENS_PER_PHOTO, replace=False) for row in chunk]
            )
            pick_t = torch.from_numpy(picks).cuda()
            picked = torch.gather(u, 1, pick_t.unsqueeze(-1).expand(-1, -1, 384))
            sampled[chunk] = picked.cpu().numpy().astype(np.float16)
            done += len(chunk)
        print(f"  pass1 {hp}x{wp}: {len(rows)} photos ({done}/{ctx.n_all}) {time.monotonic() - started:.1f}s", flush=True)
    return sampled


@torch.no_grad()
def fit_spherical_centers(sampled: np.ndarray, fit_mid_rows: np.ndarray, seed: int) -> torch.Tensor:
    """在 GPU 上对拟合事件的采样分块做球面 K-Means，返回 `[K, 384]` fp32 单位原型。"""
    n_tokens = len(fit_mid_rows) * TOKENS_PER_PHOTO
    flat = torch.empty((n_tokens, 384), device="cuda", dtype=torch.float32)
    cursor = 0
    for start in range(0, len(fit_mid_rows), 2048):
        chunk = fit_mid_rows[start : start + 2048]
        block = torch.from_numpy(sampled[chunk]).cuda().float().reshape(-1, 384)
        flat[cursor : cursor + len(block)] = block
        cursor += len(block)
    flat = F.normalize(flat, dim=-1)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    perm = torch.randperm(len(flat), generator=generator, device="cuda")
    centers = flat[perm[:PROTO_K]].clone()
    for _ in range(25):
        assign = (flat @ centers.T).argmax(dim=-1)
        onehot = F.one_hot(assign, num_classes=PROTO_K).float()
        counts = onehot.sum(dim=0)
        updated = F.normalize(onehot.T @ flat, dim=-1)
        centers = torch.where((counts > 0.5).unsqueeze(-1), updated, centers)
    del flat, perm, assign, onehot, updated
    return centers


@torch.no_grad()
def precompute_views(ctx: SimpleNamespace, subsets: dict) -> dict:
    """第 2 遍流式：`h8_orig`/`h8_mirror` 一次过冻结后三层，按 9 组原型各存 `(orig, mirror)` 198 维视图。"""
    arrays = {
        key: (
            np.empty((ctx.n_tr, 198), dtype=np.float32),
            np.empty((ctx.n_tr, 198), dtype=np.float32),
        )
        for key in subsets
    }
    rows_all = np.arange(ctx.n_tr, dtype=np.int64)
    started = time.monotonic()
    done = 0
    for shape, sel in bucket_photos(ctx.grid_shapes_tr, rows_all):
        hp, wp = shape
        rows = rows_all[sel]
        rope = ctx.rope[f"{hp}x{wp}"]
        for start in range(0, len(rows), STREAM_BATCH):
            chunk = rows[start : start + STREAM_BATCH]
            mid = ctx.order_tr[chunk]
            hidden_o = _restore_hidden(ctx.dir_o, ctx.norm_o, mid)
            hidden_m = _restore_hidden(ctx.dir_m, ctx.norm_m, mid)
            u_o = forward_top3(ctx.model, hidden_o, rope)
            u_m = forward_top3(ctx.model, hidden_m, rope)
            cv_o = _cv_hw(ctx.cv_native, mid, shape)
            cv_m = torch.flip(cv_o, dims=[3])
            gp = torch.from_numpy(ctx.global_phys[mid]).cuda()
            u_o = u_o.reshape(-1, hp, wp, 384)
            u_m = u_m.reshape(-1, hp, wp, 384)
            for key, spec in subsets.items():
                centers = spec["centers"]
                arrays[key][0][chunk] = diff_soft_slot_v2_batch(u_o, cv_o, gp, centers).cpu().numpy()
                arrays[key][1][chunk] = diff_soft_slot_v2_batch(u_m, cv_m, gp, centers).cpu().numpy()
            done += len(chunk)
        print(f"  pass2 {hp}x{wp}: {len(rows)} photos ({done}/{ctx.n_tr}) {time.monotonic() - started:.1f}s", flush=True)
    return arrays


# ----------------------------------------------------------------------------- Stage 1：Frozen LP


def lock_view_stats(z_orig: np.ndarray, z_mirror: np.ndarray, fit_mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """按拟合事件的原图+镜像拼接统计并锁定 `(z_mu, z_sd)`，供两阶段共用。"""
    fit_cat = np.concatenate([z_orig[fit_mask], z_mirror[fit_mask]], axis=0)
    mu = fit_cat.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(fit_cat.std(axis=0, keepdims=True), 1e-5).astype(np.float32)
    return torch.from_numpy(mu), torch.from_numpy(sd)


def standardized_views(
    z_orig: np.ndarray, z_mirror: np.ndarray, mu: torch.Tensor, sd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """把原始 198 维视图标准化并截断到 `[-8, 8]` 后搬到 GPU。"""
    orig = ((torch.from_numpy(z_orig) - mu) / sd).clamp(-8.0, 8.0).cuda()
    mirror = ((torch.from_numpy(z_mirror) - mu) / sd).clamp(-8.0, 8.0).cuda()
    return orig, mirror


def train_stage1(
    z_orig: torch.Tensor,
    z_mirror: torch.Tensor,
    sampler: BalancedSegmentSampler,
    seed: int,
    n_seeds: int,
    keep_seeds: tuple[int, ...],
) -> tuple[np.ndarray, dict[int, GenreGatedMirrorScorer]]:
    """训练纯 `873` 参数软门控镜像评分器，返回逐种子全集分数与需保留的已收敛头。"""
    seed_scores = np.zeros((n_seeds, len(z_orig)), dtype=np.float32)
    kept: dict[int, GenreGatedMirrorScorer] = {}
    for s_i in range(n_seeds):
        torch.manual_seed(seed + 31 * s_i)
        rng = np.random.default_rng(seed + 31 * s_i)
        net = GenreGatedMirrorScorer(198, GENRE_CTX_IDX, n_genres=3).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=STAGE1_LR, weight_decay=STAGE1_WD)
        net.train()
        for _ in range(STAGE1_STEPS):
            p_i, n_i = sampler.draw(rng, STAGE1_BATCH)
            idx = torch.as_tensor(np.concatenate([p_i, n_i]), device="cuda", dtype=torch.long)
            u = net(z_orig[idx], z_mirror[idx])
            loss = F.softplus(-(u[: len(p_i)] - u[len(p_i) :])).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            seed_scores[s_i] = net(z_orig, z_mirror).cpu().numpy()
        if s_i in keep_seeds:
            for param in net.parameters():
                param.requires_grad_(False)
            kept[s_i] = net
        else:
            del net
    return seed_scores, kept


# ----------------------------------------------------------------------------- Stage 2：Locked-Head LP-FT


def _stage2_lr_lambda(step: int, total: int) -> float:
    """15 步线性 warmup + 余弦退火到 0。"""
    if step < STAGE2_WARMUP:
        return float(step + 1) / STAGE2_WARMUP
    prog = (step - STAGE2_WARMUP) / max(1, total - STAGE2_WARMUP)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def stage2_view_tensors(
    ctx: SimpleNamespace, adapter: LPFTAdapter, photos: np.ndarray, shape: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回该桶 `[2P, 864, 384]` 双视图单位分块、`[2P, 7, hp, wp]` 对位 CV 与 `[2P, 12]` 全局物理量。"""
    hp, wp = shape
    mid = ctx.order_tr[photos]
    hidden = torch.stack(
        [
            _restore_hidden(ctx.dir_o, ctx.norm_o, mid),
            _restore_hidden(ctx.dir_m, ctx.norm_m, mid),
        ],
        dim=1,
    ).reshape(2 * len(photos), PREFIX_TOKENS + NATIVE_TOKENS, 384)
    u = adapter(hidden, ctx.rope[f"{hp}x{wp}"])
    cv = _cv_hw(ctx.cv_native, mid, shape)
    cv = torch.stack([cv, torch.flip(cv, dims=[3])], dim=1).reshape(2 * len(photos), 7, hp, wp)
    gp = torch.from_numpy(ctx.global_phys_t[photos]).cuda().repeat_interleave(2, dim=0)
    return u, cv, gp


def stage2_scores(
    ctx: SimpleNamespace,
    adapter: LPFTAdapter,
    head: GenreGatedMirrorScorer,
    centers: torch.Tensor,
    mu: torch.Tensor,
    sd: torch.Tensor,
    photos: np.ndarray,
    shape: tuple[int, int],
) -> torch.Tensor:
    """对一个网格桶内的照片算两视图严格平均的冻结头分数。"""
    hp, wp = shape
    u, cv, gp = stage2_view_tensors(ctx, adapter, photos, shape)
    raw = diff_soft_slot_v2_batch(u.reshape(-1, hp, wp, 384), cv, gp, centers)
    z = ((raw - mu) / sd).clamp(-8.0, 8.0)
    return head(z[0::2], z[1::2])


@torch.no_grad()
def predict_stage2(
    ctx: SimpleNamespace,
    adapter: LPFTAdapter,
    head: GenreGatedMirrorScorer,
    centers: torch.Tensor,
    mu: torch.Tensor,
    sd: torch.Tensor,
    rows: np.ndarray,
    batch: int = 64,
) -> np.ndarray:
    """按网格分桶批推理给定行，返回全集分数数组（未请求行为 0）。"""
    scores = np.zeros(ctx.n_tr, dtype=np.float32)
    rows = np.asarray(rows, dtype=np.int64)
    for shape, sel in bucket_photos(ctx.grid_shapes_tr, rows):
        photos = rows[sel]
        for start in range(0, len(photos), batch):
            chunk = photos[start : start + batch]
            scores[chunk] = stage2_scores(ctx, adapter, head, centers, mu, sd, chunk, shape).cpu().numpy()
    return scores


def train_stage2(
    ctx: SimpleNamespace,
    adapter: LPFTAdapter,
    head: GenreGatedMirrorScorer,
    centers: torch.Tensor,
    mu: torch.Tensor,
    sd: torch.Tensor,
    sampler: BalancedSegmentSampler,
    seed: int,
    steps: int,
) -> LPFTAdapter:
    """冻结读出头，仅对 `layer[10..11]` 的 `r=4` LoRA 短步微调（`B=0` 零初始化，逐位等价起点）。"""
    adapter.train()
    adapter.blocks[0].eval()  # 第 9 层只作冻结特征提取，恒 eval 保证与 Stage 1 视图逐位同源
    params = adapter.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=STAGE2_LR, weight_decay=STAGE2_WD)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: _stage2_lr_lambda(step, steps))
    rng = np.random.default_rng(seed)
    head.eval()
    for param in head.parameters():
        param.requires_grad_(False)
    for _ in range(steps):
        p_i, n_i = sampler.draw(rng, STAGE2_BATCH_PAIRS)
        opt.zero_grad(set_to_none=True)
        for start in range(0, STAGE2_BATCH_PAIRS, STAGE2_MICRO_PAIRS):
            stop = min(STAGE2_BATCH_PAIRS, start + STAGE2_MICRO_PAIRS)
            n_pairs = stop - start
            seg = np.concatenate([p_i[start:stop], n_i[start:stop]])
            uniq, inv = np.unique(seg, return_inverse=True)
            photo_score = torch.zeros(len(uniq), device="cuda", dtype=torch.float32)
            for shape, sel in bucket_photos(ctx.grid_shapes_tr, uniq):
                photos = uniq[sel]
                s = stage2_scores(ctx, adapter, head, centers, mu, sd, photos, shape)
                photo_score = photo_score.index_copy(0, torch.from_numpy(sel).cuda(), s)
            inv_t = torch.from_numpy(inv).cuda()
            margin = photo_score[inv_t[:n_pairs]] - photo_score[inv_t[n_pairs:]]
            loss = F.softplus(-margin).sum() / STAGE2_BATCH_PAIRS
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, CLIP_NORM)
        opt.step()
        sched.step()
    adapter.eval()
    return adapter


# ----------------------------------------------------------------------------- 融合与评估


def mix_z(in_v: np.ndarray, out_v: np.ndarray, event_tr: np.ndarray, fit_m: np.ndarray) -> np.ndarray:
    """同折严格样本外混用：拟合事件用 inner 预测，留出事件用 outer 全折预测（逐事件 z 分数）。"""
    v = zscore_by_event(out_v, event_tr)
    v[fit_m] = zscore_by_event(in_v, event_tr)[fit_m]
    return v.astype(np.float32)


def exp_of(probs4: np.ndarray) -> np.ndarray:
    return (probs4 * np.arange(4)[None, :]).sum(axis=1)


def set_tf32(enabled: bool) -> None:
    """切换矩阵乘 TF32：骨干重计算开启，融合小头保持 fp32 以逐项复现历史锚点。"""
    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled


def shallow_aes_mask(rigid_tr: np.ndarray, w_088: np.ndarray) -> np.ndarray:
    """浅景深子集：胜者锐度落在低分位且散景虚化高于中位数。"""
    sharp_mean = rigid_tr[:, 1]
    bokeh_pop = rigid_tr[:, 2] - rigid_tr[:, 1]
    return (sharp_mean[w_088] < np.percentile(sharp_mean, 35)) & (bokeh_pop[w_088] > np.median(bokeh_pop))


def window_pairs(tiers_tr: np.ndarray, win_l: np.ndarray, win_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """滑窗 `[-10,+10]` 内 `<0.88` 的跨档重构对，返回胜者/败者下标。"""
    keep = tiers_tr[win_l] != tiers_tr[win_r]
    pos = np.where(tiers_tr[win_l] > tiers_tr[win_r], win_l, win_r)[keep]
    neg = np.where(tiers_tr[win_l] > tiers_tr[win_r], win_r, win_l)[keep]
    return pos, neg


def same_segment_pairs(tiers: np.ndarray, sim_l: np.ndarray, sim_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """同段去物理平局且跨档的全部对（胜者/败者下标），与迭代 4 的 `sim088` 口径一致。"""
    cross = tiers[sim_l] != tiers[sim_r]
    pos = np.where(tiers[sim_l] > tiers[sim_r], sim_l, sim_r)
    neg = np.where(tiers[sim_l] > tiers[sim_r], sim_r, sim_l)
    return pos[cross], neg[cross]


def fit_sim_acc(
    z_scores: np.ndarray,
    fit_events: list[str],
    tiers: np.ndarray,
    sim_l: np.ndarray,
    sim_r: np.ndarray,
    event_of: np.ndarray,
) -> float:
    """拟合折内部同段跨档对准确率（两端 1–3★、逐事件 z 分数、事件宏平均）。"""
    w, l = same_segment_pairs(tiers, sim_l, sim_r)
    keep = np.isin(event_of[w], fit_events) & (tiers[l] >= 1)
    if not np.any(keep):
        return float("nan")
    return macro_and_ci(score_margin_correct(z_scores, w[keep], l[keep]), event_of[w[keep]])["event_macro"]


def cross_seed_corr(seed_scores: np.ndarray, mask: np.ndarray) -> dict:
    """留出集上跨种子预测的两两 Pearson 相关。"""
    sub = seed_scores[:, mask]
    corrs = [float(np.corrcoef(sub[i], sub[j])[0, 1]) for i in range(len(sub)) for j in range(i + 1, len(sub))]
    return {
        "seeds": int(len(sub)),
        "pairs": len(corrs),
        "mean": float(np.mean(corrs)) if corrs else float("nan"),
        "min": float(np.min(corrs)) if corrs else float("nan"),
    }


def evaluate_probs(
    p4: np.ndarray,
    tiers_tr: np.ndarray,
    event_tr: np.ndarray,
    seg_tr: np.ndarray,
    train_events: list[str],
    w_088: np.ndarray,
    l_088: np.ndarray,
    ev_088: np.ndarray,
    shallow_aes_088: np.ndarray,
    win_pos: np.ndarray,
    win_neg: np.ndarray,
    win_ev: np.ndarray,
    g_win: np.ndarray,
    g_los: np.ndarray,
    g_gap: np.ndarray,
    g_ev: np.ndarray,
    retouched_tr: np.ndarray,
    retouched_events: list[str],
    folds: list[list[str]],
    abs_pairs_tr: list[tuple[int, int, int, str]],
) -> dict:
    """完整评估面板：整场四档 AP/召回、段间方差、同段/滑窗/golden、abs 留出与重投 AP。"""
    exp_sc = exp_of(p4)
    p_ge3 = p4[:, 3]
    ap = {1: {}, 2: {}, 3: {}}
    rand = {1: [], 3: []}
    rec4 = {}
    for ev in train_events:
        em = event_tr == ev
        t_ev, pv = tiers_tr[em], p4[em]
        for thr in (1, 2, 3):
            rk = binary_ranking(t_ev >= thr, pv[:, thr:].sum(axis=1))
            ap[thr][ev] = float(rk["ap"]) if rk["ap"] is not None else float("nan")
            if thr in rand and rk["random_ap"] is not None:
                rand[thr].append(rk["random_ap"])
        pc = np.argmax(pv, axis=1)
        rec4[ev] = float(np.mean([float((pc[t_ev == c] == c).mean()) for c in range(4) if np.any(t_ev == c)]))
    ret_ap_by_ev = {}
    for ev in retouched_events:
        val = binary_ranking(retouched_tr[event_tr == ev] == 1, p_ge3[event_tr == ev])["ap"]
        if val is not None:
            ret_ap_by_ev[ev] = float(val)
    aes_only = tiers_tr[l_088] >= 1
    fold_scores = {fid: exp_sc for fid in range(len(folds))}
    return {
        "ap_ge1": float(np.mean(list(ap[1].values()))),
        "ap_ge2": float(np.mean(list(ap[2].values()))),
        "ap_ge3": float(np.mean(list(ap[3].values()))),
        "ap3_gap_closure": float((np.mean(list(ap[3].values())) - np.mean(rand[3])) / (1.0 - np.mean(rand[3]))),
        "balanced_recall_4tier": float(np.mean(list(rec4.values()))),
        "between_segment_variance_share": between_segment_variance_share(p_ge3, event_tr, seg_tr, train_events),
        "sim088_all": macro_and_ci(score_margin_correct(exp_sc, w_088, l_088), ev_088),
        "sim088_aes_1to3": macro_and_ci(
            score_margin_correct(exp_sc, w_088[aes_only], l_088[aes_only]), ev_088[aes_only]
        ),
        "win_reframe": macro_and_ci(score_margin_correct(exp_sc, win_pos, win_neg), win_ev),
        "shallow_aes_1to3": macro_and_ci(
            score_margin_correct(exp_sc, w_088[shallow_aes_088], l_088[shallow_aes_088]), ev_088[shallow_aes_088]
        ),
        "golden_all": macro_and_ci(score_margin_correct(exp_sc, g_win, g_los), g_ev),
        "golden_gap1": macro_and_ci(score_margin_correct(exp_sc, g_win[g_gap == 1], g_los[g_gap == 1]), g_ev[g_gap == 1]),
        "golden_gap_ge3": macro_and_ci(
            score_margin_correct(exp_sc, g_win[g_gap >= 3], g_los[g_gap >= 3]), g_ev[g_gap >= 3]
        ),
        "golden_p3_gap_ge3": macro_and_ci(
            score_margin_correct(p_ge3, g_win[g_gap >= 3], g_los[g_gap >= 3]), g_ev[g_gap >= 3]
        ),
        "abs_heldout_dstar_ge2": eval_abs_heldout(fold_scores, folds, event_tr, abs_pairs_tr, min_dstar=2),
        "retouched_ap": float(np.mean(list(ret_ap_by_ev.values()))) if ret_ap_by_ev else float("nan"),
        "by_event_ap3": {k: float(v) for k, v in ap[3].items()},
    }


def _finite(value):
    """把非有限的浮点指标替换为 `null`，保证报告可被严格 JSON 消费。"""
    if isinstance(value, dict):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _fmt(value, spec: str = ".4f") -> str:
    if isinstance(value, (int, float)) and value == value:
        return format(value, spec)
    return "n/a"


# ----------------------------------------------------------------------------- 前置闸门


def run_startup_gate(ctx: SimpleNamespace, patches_reader: NpyRowReader, ref_offsets: np.ndarray) -> dict:
    """纯 fp32 逐 token 一致性闸：冻结后三层产出的 `u_orig` vs native-foundation patch 缓存。"""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = np.arange(16, dtype=np.int64)
    min_cos = 1.0
    detail = []
    with torch.no_grad():
        for shape, sel in bucket_photos(ctx.shapes_mid, rows):
            hp, wp = shape
            mid_rows = rows[sel]
            hidden = _restore_hidden(ctx.dir_o, ctx.norm_o, mid_rows)
            u = forward_top3(ctx.model, hidden, ctx.rope[f"{hp}x{wp}"])
            refs = []
            for row in mid_rows:
                start, stop = int(ref_offsets[row]), int(ref_offsets[row + 1])
                if stop - start != NATIVE_TOKENS:
                    raise ValueError(f"参考 patch 数 {stop - start} 与原生分块数 {NATIVE_TOKENS} 不符")
                refs.append(torch.from_numpy(patches_reader.read_rows_batch(np.arange(start, stop))).cuda().float())
            reference = torch.stack(refs)
            per_token = F.cosine_similarity(u, reference, dim=-1)
            cos = float(per_token.min().item())
            min_cos = min(min_cos, cos)
            detail.append({"grid": f"{hp}x{wp}", "photos": int(len(mid_rows)), "min_token_cos": cos})
            print(f"  startup gate {hp}x{wp}: n={len(mid_rows)} min_token_cos={cos:.10f}", flush=True)
    if min_cos <= PARITY_MIN_COS:
        raise ValueError(f"冻结后三层 u_orig vs native-foundation 逐 token 余弦未过闸: {min_cos:.10f} <= {PARITY_MIN_COS}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"STARTUP GATE PASSED: min_token_cos={min_cos:.10f}; TF32 enabled", flush=True)
    return {"min_token_cos": min_cos, "photos": int(len(rows)), "detail": detail, "tf32_enabled_after_gate": True}


def run_diff_parity(ctx: SimpleNamespace) -> dict:
    """可微软槽转写 vs iter4 冻结提取的逐项一致性闸 + 梯度回传检查。"""
    gates = {}
    torch.manual_seed(SAMPLING_SEED)
    with torch.no_grad():
        for shape in ((24, 36), (36, 24)):
            hp, wp = shape
            mid_rows = np.flatnonzero((ctx.shapes_mid[:, 0] == hp) & (ctx.shapes_mid[:, 1] == wp))[:4]
            hidden = _restore_hidden(ctx.dir_o, ctx.norm_o, mid_rows)
            u = forward_top3(ctx.model, hidden, ctx.rope[f"{hp}x{wp}"]).reshape(4, hp, wp, 384)
            cv = _cv_hw(ctx.cv_native, mid_rows, shape)
            gp = torch.from_numpy(ctx.global_phys[mid_rows]).cuda()
            centers = F.normalize(torch.randn(16, 384, device="cuda"), dim=-1)
            reference = extract_soft_slot_v2_batch(u, cv, gp, centers)
            with torch.enable_grad():
                u_in = u.detach().clone().requires_grad_(True)
                mine = diff_soft_slot_v2_batch(u_in, cv, gp, centers)
                gates[f"diff_slot_{hp}x{wp}_max_abs"] = float((reference - mine).abs().max().item())
                mine.sum().backward()
                gates[f"diff_slot_{hp}x{wp}_autograd"] = bool(
                    u_in.grad is not None and float(u_in.grad.abs().sum()) > 0
                )
    for key, value in gates.items():
        if key.endswith("_max_abs") and float(value) > DIFF_PARITY_MAX:
            raise ValueError(f"可微软槽一致性闸未过: {key}={float(value):.3e} > {DIFF_PARITY_MAX}")
        if key.endswith("_autograd") and not bool(value):
            raise ValueError(f"可微软槽未回传梯度: {key}")
    print("DIFF PARITY PASSED: " + ", ".join(f"{k}={v}" for k, v in gates.items()), flush=True)
    return gates


# ----------------------------------------------------------------------------- 主流程


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mid", type=Path, default=DEFAULT_MID)
    parser.add_argument("--foundation", type=Path, default=DEFAULT_FOUNDATION)
    parser.add_argument(
        "--packed-cv", type=Path, default=TRAIN_PIPELINE_ROOT / "iter1_tech_factor_20261125/packed_cv_train.npz"
    )
    parser.add_argument(
        "--iter3-branch-cache",
        type=Path,
        default=TRAIN_PIPELINE_ROOT / "iter3_tournament_and_fusion_20261125/branch_cache.npz",
    )
    parser.add_argument("--iter4-dir", type=Path, default=TRAIN_PIPELINE_ROOT / "iter4_1_bokeh_deconfound_20261126")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--db", type=Path, default=PHOTOS_DB)
    parser.add_argument("--dataset", type=Path, default=ANNOTATION_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--steps-stage1", type=int, default=STAGE1_STEPS)
    parser.add_argument("--steps-stage2", type=int, default=STAGE2_STEPS)
    parser.add_argument("--dev-quick", action="store_true", help="仅用于管线自检：首折、短步，不作正式结论")
    args = parser.parse_args()

    started = time.monotonic()
    monitor = RssMonitor()
    monitor.start()
    readers: list[NpyRowReader] = []
    args.out.mkdir(parents=True, exist_ok=True)

    def cleanup_temp() -> None:
        """先关文件句柄再删目录（Windows 下占用中的文件不会被 rmtree 移除）。"""
        for reader in readers:
            try:
                reader.close()
            except Exception:
                pass
        readers.clear()
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    try:
        # ---- 身份与前置校验（完成后才允许复制大缓存到 C: 临时目录）
        mid_identity = json.loads((args.mid / "identity.json").read_text(encoding="utf-8"))
        mid_complete = json.loads((args.mid / "complete.json").read_text(encoding="utf-8"))
        if mid_identity["format"] != "native-mid-l8-v1" or mid_identity["split_layer"] != SPLIT_LAYER:
            raise ValueError("mid 缓存格式或切分层与预登记不符")
        if mid_identity["seq_len"] != PREFIX_TOKENS + NATIVE_TOKENS or mid_identity["prefix_tokens"] != PREFIX_TOKENS:
            raise ValueError("mid 缓存序列长度/前缀 token 数与预登记不符")
        if mid_complete["completed"] != mid_complete["requested"] or mid_complete["requested"] != mid_identity["photos"]:
            raise ValueError("mid 缓存完成闸不合法")
        if min(mid_identity["parity_gate"].values()) < 0.999999:
            raise ValueError(f"mid 缓存一致性闸未过: {mid_identity['parity_gate']}")

        mid_fps = json.loads((args.mid / "fingerprints.json").read_text(encoding="utf-8"))
        found_fps = json.loads((args.foundation / "fingerprints.json").read_text(encoding="utf-8"))
        if mid_fps != found_fps:
            raise ValueError("mid 缓存与 native-foundation 指纹清单长度或顺序不一致")

        # ---- v2 train 14 事件元数据（严禁触碰 val/test）
        inputs = SimpleNamespace(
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

        train_idx = np.flatnonzero(split_all == "train")
        train_fps = [fps_all[g] for g in train_idx]
        n_tr = len(train_fps)
        if n_tr != mid_identity["photos"]:
            raise ValueError(f"train 照片数 {n_tr} 与 mid 缓存 {mid_identity['photos']} 不一致")
        train_events = sorted(
            set(event_all[train_idx].tolist()), key=lambda ev: hashlib.sha256(("20260926:" + ev).encode()).hexdigest()
        )
        if len(train_events) != 14:
            raise ValueError(f"v2 train 事件数为 {len(train_events)}，与预登记的 14 个不符")
        tiers_tr = tiers_all[train_idx]
        event_tr = event_all[train_idx]
        seg_tr = seg_all[train_idx]
        dino_tr = (features["dino"][train_idx] / np.sqrt(384.0)).astype(np.float32)
        features_tr = {"joint": features["joint"][train_idx]}
        # 元数据与全库特征只服务 train 视图切片，随后立即释放以压低常驻内存
        del metadata, fps_all, features, tiers_all, event_all, split_all, seg_all
        gc.collect()

        row_of_fp = {fp: index for index, fp in enumerate(found_fps)}
        order_tr = np.array([row_of_fp[fp] for fp in train_fps], dtype=np.int64)
        if len(np.unique(order_tr)) != n_tr:
            raise ValueError("train 行到 mid 行的映射不是置换")

        shapes_mid = np.load(args.mid / "grid_shapes.i16.npy")
        grid_shapes_tr = shapes_mid[order_tr]
        geom_att_found = np.load(args.foundation / "geom_attitude.f32.npy")
        rigid_found = np.load(args.packed_cv, allow_pickle=False)["rigid_features"].astype(np.float32)
        ref_offsets = np.load(args.foundation / "grid_offsets.i64.npy")
        native_cls_tr = np.load(args.foundation / "native_cls.f32.npy")[order_tr]
        global_phys = build_clean_global_phys(rigid_found, geom_att_found)
        global_phys_t = global_phys[order_tr]
        rigid_tr = rigid_found[order_tr]
        geom_att_tr = geom_att_found[order_tr]

        rope_cpu = torch.load(args.mid / "rope_embeddings.pt", map_location="cpu")
        rope = {key: (cos.cuda(), sin.cuda()) for key, (cos, sin) in rope_cpu.items()}
        if sorted(rope) != ["24x36", "36x24"]:
            raise ValueError(f"RoPE 分辨率桶异常: {sorted(rope)}")

        # ---- 冻结后三层（全模型留在 GPU，Stage 2 每次深拷贝）
        from transformers import AutoModel

        model = AutoModel.from_pretrained(args.model_dir, local_files_only=True).cuda().eval()
        if len(model.model.layer) != 12:
            raise ValueError(f"底座层数为 {len(model.model.layer)}，与预登记的 12 层不符")
        param_dtypes = {param.dtype for param in model.parameters()}
        if param_dtypes != {torch.float32}:
            raise ValueError(f"底座权重不是纯 fp32: {param_dtypes}")
        for param in model.parameters():
            param.requires_grad_(False)
        torch.cuda.set_per_process_memory_fraction(0.90)

        # ---- CV 原生网格平面（内存内重采样）
        print("Building native-grid CV planes in memory...", flush=True)
        cv_native = build_cv_native(args.packed_cv, shapes_mid)

        # ---- C: 临时随机读取源（仅方向缓存；模长数组常驻内存）
        if TMP_DIR.exists():
            shutil.rmtree(TMP_DIR, ignore_errors=True)
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        for name in ("h8_orig_dir.f16.npy", "h8_mirror_dir.f16.npy"):
            source = args.mid / name
            target = TMP_DIR / name
            copy_started = time.monotonic()
            shutil.copyfile(source, target)
            if target.stat().st_size != source.stat().st_size:
                raise IOError(f"{name} 复制后大小不一致")
            print(f"  copied {name} -> C: temp in {time.monotonic() - copy_started:.1f}s", flush=True)

        ctx = SimpleNamespace(
            model=model,
            n_all=int(mid_identity["photos"]),
            n_tr=n_tr,
            order_tr=order_tr,
            shapes_mid=shapes_mid,
            grid_shapes_tr=grid_shapes_tr,
            rope=rope,
            cv_native=cv_native,
            global_phys=global_phys,
            global_phys_t=global_phys_t,
            norm_o=np.load(args.mid / "h8_orig_norm.f32.npy"),
            norm_m=np.load(args.mid / "h8_mirror_norm.f32.npy"),
        )
        ctx.dir_o = NpyRowReader(TMP_DIR / "h8_orig_dir.f16.npy")
        ctx.dir_m = NpyRowReader(TMP_DIR / "h8_mirror_dir.f16.npy")
        readers.extend([ctx.dir_o, ctx.dir_m])
        patches_reader = NpyRowReader(args.foundation / "patches.f16.npy")
        readers.append(patches_reader)

        startup = run_startup_gate(ctx, patches_reader, ref_offsets)
        diff_gate = run_diff_parity(ctx)

        # ---- 9 个事件子集的种子与拟合事件
        folds = [train_events[fold::3] for fold in range(3)]
        if args.dev_quick:
            folds = folds[:1]
            print("DEV-QUICK: 仅首折 / 短步，输出仅供管线自检", flush=True)
        subset_specs: dict[str, dict] = {}
        for fid, held_events in enumerate(folds):
            fit_events = [ev for ev in train_events if ev not in held_events]
            inner_halves = [fit_events[::2], fit_events[1::2]]
            for hid, val_half in enumerate(inner_halves):
                sub_fit = [ev for ev in fit_events if ev not in val_half]
                subset_specs[f"f{fid}_h{hid}"] = {
                    "kind": "inner",
                    "fid": fid,
                    "hid": hid,
                    "fit_events": sub_fit,
                    "val_events": list(val_half),
                    "seed": 21000 + 100 * fid + 10 * hid,
                    "n_seeds": 2,
                    "train_seeds": (0,),
                }
            subset_specs[f"f{fid}_out"] = {
                "kind": "outer",
                "fid": fid,
                "hid": None,
                "fit_events": fit_events,
                "val_events": None,
                "seed": 22000 + 100 * fid,
                "n_seeds": 3,
                "train_seeds": (0, 1),
            }
        if len(subset_specs) != 3 * len(folds):
            raise ValueError(f"子集数 {len(subset_specs)} 与 {3 * len(folds)} 不符")

        # ---- 第 1 遍流式：采样分块 -> 9 组球面原型
        pass1_started = time.monotonic()
        sampled = precompute_sampled_tokens(ctx)
        for key, spec in subset_specs.items():
            fit_mask = np.isin(event_tr, spec["fit_events"])
            fit_mid = order_tr[fit_mask]
            spec["centers"] = fit_spherical_centers(sampled, fit_mid, spec["seed"])
            print(f"  centers {key}: fit={len(fit_mid)} photos seed={spec['seed']}", flush=True)
        del sampled
        gc.collect()
        pass1_seconds = time.monotonic() - pass1_started
        print(f"  pass1 done rss_peak={monitor.peak / 1e9:.2f}GB", flush=True)

        # ---- 第 2 遍流式：一次算出 9 组 (orig, mirror) 198 维视图
        pass2_started = time.monotonic()
        views = precompute_views(ctx, subset_specs)
        pass2_seconds = time.monotonic() - pass2_started
        gc.collect()
        print(f"  pass2 done rss_peak={monitor.peak / 1e9:.2f}GB", flush=True)
        print(f"PRECOMPUTE DONE: pass1={pass1_seconds:.1f}s pass2={pass2_seconds:.1f}s rss={monitor.peak / 1e9:.2f}GB", flush=True)

        # ---- 同段对、物理分层与滑窗重构对
        sim_l, sim_r, sim_cos = similar_edges(segments_of(np.arange(n_tr), seg_tr), dino_tr)
        strata = audit_and_classify_pairs(sim_l, sim_r, sim_cos, tiers_tr, rigid_tr, geom_att_tr)
        times_map = capture_seconds(args.db)
        times_tr = np.array([times_map[fp] for fp in train_fps], dtype=np.float64)
        win_l, win_r, _ = build_within_segment_window_pairs(seg_tr, times_tr, dino_tr, tiers_tr, window_radius=10)
        conn = sqlite3.connect(f"file:{Path(args.db).as_posix()}?mode=ro", uri=True)
        ret_map = dict(conn.execute("SELECT fingerprint, COALESCE(is_retouched, 0) FROM photos").fetchall())
        conn.close()
        retouched_tr = np.array([int(ret_map.get(fp, 0)) for fp in train_fps], dtype=np.int32)
        phys_eq = strata["phys_equivalent"]

        it3_cache = np.load(args.iter3_branch_cache, allow_pickle=False)
        it4_cache = np.load(args.iter4_dir / "v2bal_branch_cache.npz", allow_pickle=False)
        anchors = np.load(args.iter4_dir / "oof_iter4_1_probs.npz", allow_pickle=False)
        if list(anchors["fingerprints"]) != train_fps:
            raise ValueError("参照锚点指纹顺序与当前 train 不一致")
        oof_v2_bal_anchor = anchors["oof_v2_bal"].astype(np.float32)

        j_scaled = (features_tr["joint"] / math.sqrt(384.0)).astype(np.float32)
        method_names = (
            "baseline_joint",
            "iter3_ea_clean_global",
            "iter3_ea_clean_prog10",
            "iter4_1_v2bal_global",
            "iter4_1_v2bal_prog10",
            "iter6d_s1_v2bal_global",
            "iter6d_s1_v2bal_prog10",
            "iter6d_s2_lpft_rep_global",
            "iter6d_s2_lpft_rep_prog10",
            "iter6d_s2_lpft_add_global",
            "iter6d_s2_lpft_add_prog10",
        )
        oof_probs = {name: np.zeros((n_tr, 4), dtype=np.float64) for name in method_names}
        fold_full_scores = {name: {} for name in method_names}

        stage1_frozen_lp = np.zeros(n_tr, dtype=np.float32)
        stage1_same_seeds = np.zeros(n_tr, dtype=np.float32)
        stage2_lpft_lora = np.zeros(n_tr, dtype=np.float32)
        branch_cache: dict[str, np.ndarray] = {}
        fit_acc = {"stage1_frozen_lp": [], "stage1_same_seeds": [], "stage2_lpft_lora": []}
        seed_corr = {"stage1_same_seeds": [], "stage2_lpft_lora": []}
        timing: list[dict] = []
        zero_init_gates: list[dict] = []
        all_m = np.ones(n_tr, dtype=bool)

        def run_stage2_once(spec: dict, head, seed: int, ordinal: int, target_rows: np.ndarray, label: str) -> np.ndarray:
            """构建零初始化适配器、做逐位一致闸、短步微调并推理目标行。"""
            mu, sd = spec["mu"], spec["sd"]
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            train_started = time.monotonic()
            adapter = build_lpft_adapter(model)
            adapter.eval()
            head.eval()
            gate_rows = np.asarray(target_rows[:8], dtype=np.int64)
            with torch.no_grad():
                gate_scores = predict_stage2(
                    ctx, adapter, head, spec["centers"], mu, sd, gate_rows, batch=max(1, len(gate_rows))
                )
            reference = spec["seed_scores"][ordinal][gate_rows]
            max_abs = float(np.max(np.abs(gate_scores[gate_rows] - reference)))
            zero_init_gates.append({"subset": spec["key"], "seed": seed, "photos": int(len(gate_rows)), "max_abs": max_abs})
            if max_abs > ZERO_INIT_MAX:
                raise ValueError(f"零初始化一致性未过: {spec['key']} seed={seed} max_abs={max_abs:.3e} > {ZERO_INIT_MAX}")
            adapter = train_stage2(
                ctx, adapter, head, spec["centers"], mu, sd, spec["sampler"], seed=seed, steps=args.steps_stage2
            )
            train_seconds = time.monotonic() - train_started
            pred = predict_stage2(ctx, adapter, head, spec["centers"], mu, sd, target_rows)
            peak = float(torch.cuda.max_memory_allocated() / 1e9)
            timing.append(
                {
                    "subset": spec["key"],
                    "seed": seed,
                    "steps": args.steps_stage2,
                    "photos_predicted": int(len(target_rows)),
                    "train_seconds": round(train_seconds, 2),
                    "peak_gpu_gb": round(peak, 2),
                }
            )
            print(
                f"    stage2 {label} seed={seed} steps={args.steps_stage2} "
                f"train={train_seconds:.1f}s peak={peak:.2f}GB zero_init_max_abs={max_abs:.2e}",
                flush=True,
            )
            del adapter
            torch.cuda.empty_cache()
            return pred

        for fid, held_events in enumerate(folds):
            fit_events = [ev for ev in train_events if ev not in held_events]
            fit_m = np.isin(event_tr, fit_events)
            held_m = np.isin(event_tr, held_events)
            inner_halves = [fit_events[::2], fit_events[1::2]]
            print(f"\n=== fold {fid + 1}/{len(folds)} held={held_events} ===", flush=True)

            in_s1 = np.zeros(n_tr, dtype=np.float32)
            in_s1_same = np.zeros(n_tr, dtype=np.float32)
            in_s2 = np.zeros(n_tr, dtype=np.float32)

            for hid, val_half in enumerate(inner_halves):
                spec = subset_specs[f"f{fid}_h{hid}"]
                spec["key"] = f"f{fid}_h{hid}"
                val_hm = np.isin(event_tr, spec["val_events"])
                fit_mask = np.isin(event_tr, spec["fit_events"])
                mu, sd = lock_view_stats(views[spec["key"]][0], views[spec["key"]][1], fit_mask)
                spec["mu"], spec["sd"] = mu.cuda(), sd.cuda()
                z_orig, z_mirror = standardized_views(views[spec["key"]][0], views[spec["key"]][1], mu, sd)
                spec["sampler"] = BalancedSegmentSampler(
                    sim_l, sim_r, phys_eq, win_l, win_r, tiers_tr, event_tr, spec["fit_events"]
                )
                t0 = time.monotonic()
                seed_scores, kept = train_stage1(
                    z_orig, z_mirror, spec["sampler"], spec["seed"], spec["n_seeds"], spec["train_seeds"]
                )
                spec["seed_scores"] = seed_scores
                print(
                    f"  stage1 {spec['key']} fit={len(spec['fit_events'])} ev, seeds={spec['n_seeds']} "
                    f"in {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
                in_s1[val_hm] = seed_scores[:2].mean(axis=0)[val_hm]
                in_s1_same[val_hm] = seed_scores[0][val_hm]
                head = kept[0]
                in_s2[val_hm] = run_stage2_once(
                    spec, head, spec["seed"] + 31 * spec["train_seeds"][0], 0, np.flatnonzero(val_hm), spec["key"]
                )[val_hm]
                del head, kept, z_orig, z_mirror
                torch.cuda.empty_cache()

            spec = subset_specs[f"f{fid}_out"]
            spec["key"] = f"f{fid}_out"
            fit_mask = np.isin(event_tr, spec["fit_events"])
            mu, sd = lock_view_stats(views[spec["key"]][0], views[spec["key"]][1], fit_mask)
            spec["mu"], spec["sd"] = mu.cuda(), sd.cuda()
            z_orig, z_mirror = standardized_views(views[spec["key"]][0], views[spec["key"]][1], mu, sd)
            spec["sampler"] = BalancedSegmentSampler(
                sim_l, sim_r, phys_eq, win_l, win_r, tiers_tr, event_tr, spec["fit_events"]
            )
            t0 = time.monotonic()
            seed_scores, kept = train_stage1(
                z_orig, z_mirror, spec["sampler"], spec["seed"], spec["n_seeds"], spec["train_seeds"]
            )
            spec["seed_scores"] = seed_scores
            print(
                f"  stage1 {spec['key']} fit={len(spec['fit_events'])} ev, seeds={spec['n_seeds']} "
                f"in {time.monotonic() - t0:.1f}s",
                flush=True,
            )
            out_s1 = seed_scores.mean(axis=0)
            out_s1_same = seed_scores[:2].mean(axis=0)
            stage2_runs = []
            for keep_seed in spec["train_seeds"]:
                stage2_runs.append(
                    run_stage2_once(
                        spec, kept[keep_seed], spec["seed"] + 31 * keep_seed, keep_seed, np.arange(n_tr),
                        f"{spec['key']}#{keep_seed}",
                    )
                )
            out_s2 = np.mean(stage2_runs, axis=0)
            seed_corr["stage1_same_seeds"].append(cross_seed_corr(seed_scores[:2], held_m))
            seed_corr["stage2_lpft_lora"].append(cross_seed_corr(np.stack(stage2_runs), held_m))
            del kept, z_orig, z_mirror
            torch.cuda.empty_cache()

            stage1_frozen_lp[held_m] = out_s1[held_m]
            stage1_same_seeds[held_m] = out_s1_same[held_m]
            stage2_lpft_lora[held_m] = out_s2[held_m]
            fit_acc["stage1_frozen_lp"].append(
                fit_sim_acc(zscore_by_event(out_s1, event_tr), fit_events, tiers_tr, sim_l, sim_r, event_tr)
            )
            fit_acc["stage1_same_seeds"].append(
                fit_sim_acc(zscore_by_event(out_s1_same, event_tr), fit_events, tiers_tr, sim_l, sim_r, event_tr)
            )
            fit_acc["stage2_lpft_lora"].append(
                fit_sim_acc(zscore_by_event(out_s2, event_tr), fit_events, tiers_tr, sim_l, sim_r, event_tr)
            )

            branch_cache[f"f{fid}_in_s1"] = in_s1
            branch_cache[f"f{fid}_in_s1_same"] = in_s1_same
            branch_cache[f"f{fid}_in_s2"] = in_s2
            branch_cache[f"f{fid}_out_s1"] = out_s1
            branch_cache[f"f{fid}_out_s1_same"] = out_s1_same
            branch_cache[f"f{fid}_out_s2"] = out_s2
            branch_cache[f"f{fid}_seed_s1"] = seed_scores
            branch_cache[f"f{fid}_seed_s2"] = np.stack(stage2_runs)

            # ---- 嵌套 ExplainAway 融合（零样本内泄漏：融合头只在 fit_events 上拟合）
            # 融合小头用 fp32 矩阵乘：TF32 会把历史锚点复现误差抬到 ~2e-4，无法通过 <1e-5 闸
            set_tf32(False)
            b_lin = mix_z(it3_cache[f"f{fid}_inner_slot_lin"], it3_cache[f"f{fid}_full_sl_l"], event_tr, fit_m)
            b_tnt = mix_z(it3_cache[f"f{fid}_inner_tech_nt"], it3_cache[f"f{fid}_full_t_nt"], event_tr, fit_m)
            b_v2bal = mix_z(it4_cache[f"f{fid}_in_v2bal"], it4_cache[f"f{fid}_out_v2bal"], event_tr, fit_m)
            b_s1 = mix_z(in_s1, out_s1, event_tr, fit_m)
            b_s2 = mix_z(in_s2, out_s2, event_tr, fit_m)

            base_all = fit_predict_joint_subset(
                features_tr, native_cls_tr, tiers_tr, event_tr, fit_events, all_m, use_native_cls=False
            )
            oof_probs["baseline_joint"][held_m] = base_all[held_m]
            fold_full_scores["baseline_joint"][fid] = exp_of(base_all)

            specs = {
                "iter4_1_v2bal": [b_lin, b_v2bal, b_tnt],
                "iter6d_s1_v2bal": [b_lin, b_s1, b_tnt],
                "iter6d_s2_lpft_rep": [b_lin, b_s2, b_tnt],
                "iter6d_s2_lpft_add": [b_lin, b_v2bal, b_tnt, b_s2],
            }
            # iter3_ea_clean 必须使用旧 190 维分支（严格复现参照线）
            b_ful_old = mix_z(it3_cache[f"f{fid}_inner_slot_full"], it3_cache[f"f{fid}_full_sl_f"], event_tr, fit_m)
            specs["iter3_ea_clean"] = [b_lin, b_ful_old, b_tnt]
            for prefix, cols in specs.items():
                ext = (np.stack(cols, axis=1) * EXT_SCALE).astype(np.float32)
                pg, pp = train_explain_away_head(
                    np.concatenate([j_scaled, ext], axis=1),
                    tiers_tr,
                    event_tr,
                    times_tr,
                    fit_events,
                    tourney_alpha=TOURNEY_ALPHA,
                )
                oof_probs[f"{prefix}_global"][held_m] = pg[held_m]
                oof_probs[f"{prefix}_prog10"][held_m] = pp[held_m]
                fold_full_scores[f"{prefix}_global"][fid] = exp_of(pg)
                fold_full_scores[f"{prefix}_prog10"][fid] = exp_of(pp)
            set_tf32(True)
            print(f"  fold {fid + 1} done at {time.monotonic() - started:.0f}s", flush=True)

        # ---- 复现闸：与 iter4.1 锚点逐项比对
        reproduction = {}
        if args.dev_quick:
            reproduction["skipped"] = "dev_quick"
        else:
            max_repro = 0.0
            for name in (
                "baseline_joint",
                "iter3_ea_clean_global",
                "iter3_ea_clean_prog10",
                "iter4_1_v2bal_global",
                "iter4_1_v2bal_prog10",
            ):
                delta = float(np.max(np.abs(oof_probs[name] - anchors[name].astype(np.float64))))
                reproduction[name] = delta
                max_repro = max(max_repro, delta)
            reproduction["max_abs"] = max_repro
            reproduction["threshold"] = REPRO_MAX
            reproduction["pass"] = bool(max_repro < REPRO_MAX)
            if not reproduction["pass"]:
                raise ValueError(f"参照线复现未过闸: max_abs={max_repro:.3e} >= {REPRO_MAX}")
            print(f"REPRODUCTION GATE PASSED: max_abs={max_repro:.3e}", flush=True)

        # ---- 评估面板
        pos_of_fp = {fp: index for index, fp in enumerate(train_fps)}
        golden_rows = pair_rows(read_groups(args.dataset), pos_of_fp, event_tr, set(train_events))
        g_win = np.array([row["winner"] for row in golden_rows], dtype=np.int64)
        g_los = np.array([row["loser"] for row in golden_rows], dtype=np.int64)
        g_gap = np.array([row["gap"] for row in golden_rows], dtype=np.int64)
        g_ev = np.array([row["event"] for row in golden_rows])

        w_088, l_088 = same_segment_pairs(tiers_tr, sim_l, sim_r)
        ev_088 = event_tr[w_088]
        aes_only = tiers_tr[l_088] >= 1
        shallow_aes_088 = shallow_aes_mask(rigid_tr, w_088) & aes_only
        win_pos, win_neg = window_pairs(tiers_tr, win_l, win_r)
        win_ev = event_tr[win_pos]

        abs_pairs_tr = load_train_abs_pairs(
            AUDIT_PIPELINE_ROOT / "abs_pairs_v2_sessions_20260924/pairs_train.csv", pos_of_fp
        )
        retouched_events = [ev for ev in train_events if np.any(retouched_tr[event_tr == ev] == 1)]

        branch_scores = {
            "stage1_frozen_lp": stage1_frozen_lp,
            "stage1_same_seeds": stage1_same_seeds,
            "stage2_lpft_lora": stage2_lpft_lora,
            "slot_v2_bal_198_iter4_1": oof_v2_bal_anchor,
        }
        branch_panel = {}
        for name, sc in branch_scores.items():
            panel = {}
            for key in PANELS:
                if key == "sim088_all":
                    panel[key] = macro_and_ci(score_margin_correct(sc, w_088, l_088), ev_088)
                elif key == "sim088_aes_1to3":
                    panel[key] = macro_and_ci(
                        score_margin_correct(sc, w_088[aes_only], l_088[aes_only]), ev_088[aes_only]
                    )
                elif key == "win_reframe":
                    panel[key] = macro_and_ci(score_margin_correct(sc, win_pos, win_neg), win_ev)
                elif key == "shallow_aes_1to3":
                    panel[key] = macro_and_ci(
                        score_margin_correct(sc, w_088[shallow_aes_088], l_088[shallow_aes_088]),
                        ev_088[shallow_aes_088],
                    )
                elif key == "golden_all":
                    panel[key] = macro_and_ci(score_margin_correct(sc, g_win, g_los), g_ev)
                elif key == "golden_gap1":
                    panel[key] = macro_and_ci(
                        score_margin_correct(sc, g_win[g_gap == 1], g_los[g_gap == 1]), g_ev[g_gap == 1]
                    )
                else:
                    panel[key] = macro_and_ci(
                        score_margin_correct(sc, g_win[g_gap >= 3], g_los[g_gap >= 3]), g_ev[g_gap >= 3]
                    )
            panel["fit_sim_acc"] = float(np.nanmean(fit_acc[name])) if name in fit_acc else None
            panel["fit_sim_acc_by_fold"] = [float(x) for x in fit_acc.get(name, [])]
            panel["heldout_cross_seed_corr"] = None
            branch_panel[name] = panel
        for name in ("stage1_same_seeds", "stage2_lpft_lora"):
            corrs = seed_corr[name]
            branch_panel[name]["heldout_cross_seed_corr"] = {
                "folds": corrs,
                "mean": float(np.nanmean([c["mean"] for c in corrs])) if corrs else float("nan"),
                "min": float(np.nanmin([c["min"] for c in corrs])) if corrs else float("nan"),
            }

        increment_same = {key: paired_event_diff(
            {"by_event": branch_panel["stage2_lpft_lora"][key]["by_event"]},
            {"by_event": branch_panel["stage1_same_seeds"][key]["by_event"]},
        ) for key in PANELS}
        increment_frozen = {key: paired_event_diff(
            {"by_event": branch_panel["stage2_lpft_lora"][key]["by_event"]},
            {"by_event": branch_panel["stage1_frozen_lp"][key]["by_event"]},
        ) for key in PANELS}

        results = {}
        for name in method_names:
            results[name] = evaluate_probs(
                oof_probs[name],
                tiers_tr,
                event_tr,
                seg_tr,
                train_events,
                w_088,
                l_088,
                ev_088,
                shallow_aes_088,
                win_pos,
                win_neg,
                win_ev,
                g_win,
                g_los,
                g_gap,
                g_ev,
                retouched_tr,
                retouched_events,
                folds,
                abs_pairs_tr,
            )

        reference_lines = ("baseline_joint", "iter3_ea_clean_prog10", "iter4_1_v2bal_prog10")
        fusion_arms = (
            "iter6d_s1_v2bal_global",
            "iter6d_s1_v2bal_prog10",
            "iter6d_s2_lpft_rep_global",
            "iter6d_s2_lpft_rep_prog10",
            "iter6d_s2_lpft_add_global",
            "iter6d_s2_lpft_add_prog10",
        )
        paired_ap3 = {
            arm: {
                ref: paired_event_diff(
                    {"by_event": results[arm]["by_event_ap3"]}, {"by_event": results[ref]["by_event_ap3"]}
                )
                for ref in reference_lines
            }
            for arm in fusion_arms
        }

        gates = {
            "stage2_incremental": {
                "definition": "Stage 2 相对同种子 Stage 1 在任一主面板事件级配对差 mean>0 且 95%CI 下界>0",
                "vs_stage1_same_seeds": {
                    key: {
                        **increment_same[key],
                        "pass": bool(increment_same[key]["mean"] > 0.0 and increment_same[key]["event_bootstrap95"][0] > 0.0),
                    }
                    for key in PANELS
                },
                "vs_stage1_frozen_lp": {
                    key: {
                        **increment_frozen[key],
                        "pass": bool(increment_frozen[key]["mean"] > 0.0 and increment_frozen[key]["event_bootstrap95"][0] > 0.0),
                    }
                    for key in PANELS
                },
            },
            "fusion_ap3_upgrade": {
                "threshold": AP3_UPGRADE_THRESHOLD,
                "arms": {
                    arm: {
                        "ap_ge3": results[arm]["ap_ge3"],
                        "vs_iter4_1_v2bal_prog10": paired_ap3[arm]["iter4_1_v2bal_prog10"],
                        "pass": bool(
                            results[arm]["ap_ge3"] > AP3_UPGRADE_THRESHOLD
                            and paired_ap3[arm]["iter4_1_v2bal_prog10"]["event_bootstrap95"][0] > 0.0
                        ),
                    }
                    for arm in fusion_arms
                },
            },
        }
        gates["stage2_incremental"]["pass_any_primary_panel"] = bool(
            any(
                gates["stage2_incremental"]["vs_stage1_same_seeds"][key]["pass"]
                for key in ("sim088_aes_1to3", "win_reframe", "shallow_aes_1to3", "golden_all")
            )
        )

        param_counts = {
            "stage1_head": int(sum(p.numel() for p in GenreGatedMirrorScorer(198, GENRE_CTX_IDX, 3).parameters())),
            "lora_trainable_per_adapter": int(2 * len(LORA_TARGETS) * (384 * LORA_R + LORA_R * 384)),
            "backbone_frozen_per_adapter": int(
                sum(p.numel() for p in model.model.layer[SPLIT_LAYER:].parameters())
            ),
        }

        cleanup_temp()
        temp_cleaned = not TMP_DIR.exists()
        rss_peak = monitor.stop()
        np.savez(
            args.out / "oof_iter6d_probs.npz",
            fingerprints=np.array(train_fps),
            stage1_frozen_lp=stage1_frozen_lp,
            stage1_same_seeds=stage1_same_seeds,
            stage2_lpft_lora=stage2_lpft_lora,
            **oof_probs,
        )
        np.savez(args.out / "iter6d_branch_cache.npz", fingerprints=np.array(train_fps), **branch_cache)

        report = {
            "experiment": "iter6d_lpft_lora_20261128",
            "scope": "v2 train 14 events 3-fold outer x 2-half inner nested OOF; val/test strictly untouched",
            "design": {
                "stage1": {
                    "views": "differentiable 198-d soft-slot on frozen layer[9..11]+norm",
                    "head": "GenreGatedMirrorScorer(198, GENRE_CTX_IDX, 3)",
                    "steps": args.steps_stage1,
                    "batch_pairs": STAGE1_BATCH,
                    "optimizer": {"lr": STAGE1_LR, "weight_decay": STAGE1_WD},
                    "seeds": {"inner": 2, "outer": 3},
                },
                "stage2": {
                    "backbone": "frozen model.layer[9] (no_grad, no activation graph)",
                    "lora": {
                        "layers": ["model.layer[10]", "model.layer[11]"],
                        "targets": list(LORA_TARGETS),
                        "r": LORA_R,
                        "alpha": LORA_ALPHA,
                        "dropout": LORA_DROPOUT,
                        "B_init": "zeros",
                    },
                    "head": "fully frozen Stage 1 head, same (centers, z_mu, z_sd)",
                    "steps": args.steps_stage2,
                    "batch_pairs": STAGE2_BATCH_PAIRS,
                    "micro_pairs": STAGE2_MICRO_PAIRS,
                    "optimizer": {"lr": STAGE2_LR, "weight_decay": STAGE2_WD},
                    "warmup": STAGE2_WARMUP,
                    "schedule": "linear warmup + cosine",
                    "clip_grad_norm": CLIP_NORM,
                    "seeds": {"inner": 1, "outer": 2},
                },
                "fusion": {
                    "ext_scale": EXT_SCALE,
                    "tourney_alpha": TOURNEY_ALPHA,
                    "explain_away": "3-tier cumulative BCE",
                    "matmul_precision": "fp32 (TF32 disabled for fusion heads to reproduce anchors <1e-5)",
                },
                "folds": {"outer": [list(f) for f in folds], "inner_halves": "fit_events[::2] / fit_events[1::2]"},
            },
            "precompute": {
                "pass1_seconds": round(pass1_seconds, 2),
                "pass2_seconds": round(pass2_seconds, 2),
                "subsets": [
                    {
                        "key": key,
                        "kind": spec["kind"],
                        "fid": spec["fid"],
                        "hid": spec["hid"],
                        "fit_events": list(spec["fit_events"]),
                        "val_events": spec["val_events"],
                        "seed": spec["seed"],
                        "n_seeds": spec["n_seeds"],
                    }
                    for key, spec in subset_specs.items()
                ],
                "rss_peak_gb": round(rss_peak, 3),
            },
            "startup_gate": startup,
            "diff_parity": diff_gate,
            "zero_init_gates": zero_init_gates,
            "zero_init_max_abs": float(np.max([gate["max_abs"] for gate in zero_init_gates])) if zero_init_gates else None,
            "reproduction_gate": reproduction,
            "branch_comparison": branch_panel,
            "stage2_minus_stage1_same_seeds_paired": increment_same,
            "stage2_minus_stage1_frozen_lp_paired": increment_frozen,
            "methods": results,
            "paired_event_ap3_diffs": paired_ap3,
            "gates": gates,
            "param_counts": param_counts,
            "timing": timing,
            "provenance": {
                "script_sha256": digest(Path(__file__)),
                "mid_identity_sha256": digest(args.mid / "identity.json"),
                "iter4_anchors_sha256": digest(args.iter4_dir / "oof_iter4_1_probs.npz"),
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "temp_dir_cleaned": temp_cleaned,
                "git_note": "only train/iter6d_lpft_lora.py and this output directory were added",
            },
        }
        report = _finite(report)
        write_json(args.out / "report.json", report)

        print("\n=== SINGLE-BRANCH PANEL (v2 train 14-event OOF) ===", flush=True)
        header = (
            f"{'branch':26s} | {'fit_acc':7s} | {'corr':6s} | {'SimAll':6s} | {'Sim1-3':6s} | {'WinRef':6s} "
            f"| {'Shal13':6s} | {'Golden':6s} | {'G1':6s} | {'G3':6s}"
        )
        print(header, flush=True)
        print("-" * len(header), flush=True)
        for name, panel in branch_panel.items():
            corr = panel["heldout_cross_seed_corr"]
            corr_s = _fmt(corr["mean"], ".3f") if corr else "  n/a"
            print(
                f"{name:26s} | {_fmt(panel['fit_sim_acc'])} | {corr_s} "
                f"| {_fmt(panel['sim088_all']['event_macro'])} | {_fmt(panel['sim088_aes_1to3']['event_macro'])} "
                f"| {_fmt(panel['win_reframe']['event_macro'])} | {_fmt(panel['shallow_aes_1to3']['event_macro'])} "
                f"| {_fmt(panel['golden_all']['event_macro'])} | {_fmt(panel['golden_gap1']['event_macro'])} "
                f"| {_fmt(panel['golden_gap_ge3']['event_macro'])}",
                flush=True,
            )
        print("\n  stage2 - stage1_same_seeds paired:", flush=True)
        for key, diff in increment_same.items():
            print(
                f"    {key:18s}: {_fmt(diff['mean'], '+.4f')} {diff['event_bootstrap95']} "
                f"({diff['positive_events']}/{diff['events']})",
                flush=True,
            )
        print("\n  stage2 - stage1_frozen_lp paired:", flush=True)
        for key, diff in increment_frozen.items():
            print(
                f"    {key:18s}: {_fmt(diff['mean'], '+.4f')} {diff['event_bootstrap95']} "
                f"({diff['positive_events']}/{diff['events']})",
                flush=True,
            )

        print("\n=== FUSION MATRIX ===", flush=True)
        header = (
            f"{'method':30s} | {'AP>=3':6s} | {'AP>=2':6s} | {'AP>=1':6s} | {'Rec4':6s} | {'SegVar':6s} "
            f"| {'Sim1-3':6s} | {'Shal13':6s} | {'Golden':6s} | {'AbsD2':6s}"
        )
        print(header, flush=True)
        print("-" * len(header), flush=True)
        for name, result in results.items():
            print(
                f"{name:30s} | {_fmt(result['ap_ge3'])} | {_fmt(result['ap_ge2'])} | {_fmt(result['ap_ge1'])} "
                f"| {_fmt(result['balanced_recall_4tier'])} | {_fmt(result['between_segment_variance_share'])} "
                f"| {_fmt(result['sim088_aes_1to3']['event_macro'])} | {_fmt(result['shallow_aes_1to3']['event_macro'])} "
                f"| {_fmt(result['golden_all']['event_macro'])} | {_fmt(result['abs_heldout_dstar_ge2'])}",
                flush=True,
            )
        print("\n  paired AP>=3 vs references:", flush=True)
        for arm in fusion_arms:
            for ref, diff in paired_ap3[arm].items():
                print(
                    f"    {arm:30s} vs {ref:26s}: {_fmt(diff['mean'], '+.4f')} {diff['event_bootstrap95']}",
                    flush=True,
                )

        print("\n=== GATES ===", flush=True)
        gain = gates["stage2_incremental"]
        print(f"  stage2 incremental (vs same seeds) any primary panel: {gain['pass_any_primary_panel']}", flush=True)
        for key in PANELS:
            diff = gain["vs_stage1_same_seeds"][key]
            print(
                f"    {key:18s}: {_fmt(diff['mean'], '+.4f')} {diff['event_bootstrap95']} pass={diff['pass']}",
                flush=True,
            )
        for arm, block in gates["fusion_ap3_upgrade"]["arms"].items():
            print(
                f"  {arm:30s}: AP>=3={_fmt(block['ap_ge3'])} pass={block['pass']}",
                flush=True,
            )
        print(f"\nDONE: elapsed={time.monotonic() - started:.0f}s rss_peak={rss_peak:.2f}GB", flush=True)
        return 0
    finally:
        cleanup_temp()
        if TMP_DIR.exists():
            print(f"WARNING: 临时目录未清理: {TMP_DIR}", flush=True)
        else:
            print(f"TEMP CLEANED: {TMP_DIR} removed", flush=True)
        monitor.stop()


if __name__ == "__main__":
    raise SystemExit(main())
