"""迭代 5：目标对齐的原生画幅最后 3 层 r=4 镜像对位骨干微调受控实验（仅 v2 train 14 事件嵌套互评）。

消费 `native-mid-l8-v1-train-20261127` 冻结双镜像隐状态缓存（`embeddings + model.layer[0..8]`），
在严格 `外层 3 折 × 内层两半事件` 嵌套互评下做单变量受控消融，检验微调 DINOv3-S 最后 3 层
（`model.layer[9..11]`，`r=4` LoRA）能否突破冻结软槽表示天花板：

- `Arm 0 frozen_same_head`：后三层与 `norm` 完全冻结，只训练同一读出头（冻结 `u` 一次性缓存供料）；
- `Arm 1 lora_top3_r4`：同样后三层上注入 `q/k/v/o` 的 `r=4` LoRA（`alpha=8`，`B` 零初始化），
  抽样器、步数、头学习率调度、种子与 Arm 0 完全相同；
- `Arm 2`：在 `[b_lin, b_v2bal, b_tnt]` 底座上做 1:1 替换 / 叠加 / 冻结同头叠加的嵌套 `ExplainAway` 对决。

读出头严格禁止 `CLS -> Linear`：仅两条低容量通路 —— 198 维可微景深/合焦截断软槽底座（3 题材软门控，
`~873` 参数）与 12 维语义角色 × 3x3 局部空间构图 + 焦点 CV 残差分支（含事件对抗 GRL），
并对每图的原图/像素镜像两视图取 `u(I) = 0.5 * (s_orig + s_mir)` 实现严格水平镜像不变。
严禁触碰 val 与 test。
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import sqlite3
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "audit"))
sys.path.insert(0, str(ROOT))
from photodb_paths import ANNOTATION_ROOT, AUDIT_PIPELINE_ROOT, CACHE_ROOT, PHOTOS_DB, TRAIN_PIPELINE_ROOT  # noqa: E402
import rating_baseline as rb
from evaluation_protocol import binary_ranking, digest, write_json
from golden_label_check import pair_rows, read_groups
from iter1_tech_factor import (
    GradientReversal,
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
from iter2b_soft_slot_comp import FG_TEMP, PROTO_K, PROTO_TEMP, fit_patch_kmeans
from iter3_tournament_and_fusion import train_explain_away_head, zscore_by_event
from iter4_decoupled_and_burst import GENRE_CTX_IDX, GenreGatedMirrorScorer, extract_soft_slot_v2_batch
from scene_comparator import segments_of, similar_edges
from within_scene_audit import capture_seconds

DEFAULT_MODEL_DIR = Path.home() / ".cache/modelscope/hub/models/facebook/dinov3-vits16-pretrain-lvd1689m"
PREFIX_TOKENS = 5  # 1 CLS + 4 register tokens
NATIVE_TOKENS = 864  # 24x36 与 36x24 的原生分块数
SPLIT_LAYER = 9
LORA_R = 4
LORA_ALPHA = 8.0
LORA_DROPOUT = 0.10
ROLE_DIM = 12
SPATIAL_CH = 24
ADV_WEIGHT = 0.10
GRL_ALPHA_MAX = 0.15
GRL_WARMUP_STEPS = 200.0
WARMUP_STEPS = 40
CLIP_NORM = 1.0
HEAD_LR = 1.5e-3
HEAD_WD = 0.25
LORA_LR = 1.5e-4
LORA_WD = 0.05
EVENT_LR = 1.5e-3
EVENT_WD = 0.05
AP3_UPGRADE_THRESHOLD = 0.235
EXT_SCALE = 0.35
TOURNEY_ALPHA = 0.45
MICRO_PAIRS = 20  # 每步内梯度累积的微批对数（峰值序列数减半，语义等价）


# ----------------------------------------------------------------------------- 骨干：最后 3 层 + LoRA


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


class Top3BackboneAdapter(nn.Module):
    """深拷贝的 `model.layer[9..11]` + `model.norm` 续跑段，按分辨率桶传入对应 RoPE，输出单位化分块。"""

    def __init__(self, blocks: nn.ModuleList, final_norm: nn.Module, use_lora: bool):
        super().__init__()
        self.blocks = blocks
        self.final_norm = final_norm
        self.use_lora = use_lora

    def forward(self, hidden: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x = hidden
        for blk in self.blocks:
            x = blk(x, position_embeddings=rope)
        x = self.final_norm(x)
        return F.normalize(x[:, PREFIX_TOKENS:, :], dim=-1)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]


_BASE_SEGMENTS: dict[str, nn.Module] = {}


def load_base_segments(model_dir: Path) -> tuple[nn.ModuleList, nn.Module]:
    """仅深拷贝提取最后 3 层与最终 LayerNorm（释放其余层），全程 fp32 且原参数永久冻结。"""
    if not _BASE_SEGMENTS:
        from transformers import AutoModel

        base = AutoModel.from_pretrained(model_dir, local_files_only=True).eval()
        if len(base.model.layer) != 12:
            raise ValueError(f"底座层数为 {len(base.model.layer)}，与预登记的 12 层不符")
        dtypes = {p.dtype for p in base.parameters()}
        if dtypes != {torch.float32}:
            raise ValueError(f"底座权重不是纯 fp32: {dtypes}")
        blocks = copy.deepcopy(base.model.layer[SPLIT_LAYER:])
        final_norm = copy.deepcopy(base.norm)
        del base
        gc.collect()
        for param in blocks.parameters():
            param.requires_grad_(False)
        for param in final_norm.parameters():
            param.requires_grad_(False)
        _BASE_SEGMENTS["blocks"] = blocks
        _BASE_SEGMENTS["norm"] = final_norm
    return _BASE_SEGMENTS["blocks"], _BASE_SEGMENTS["norm"]


def build_adapter(model_dir: Path, use_lora: bool) -> Top3BackboneAdapter:
    """按需复制冻结后三层，并在 `use_lora` 时把注意力四投影替换为 `r=4` LoRA。"""
    base_blocks, base_norm = load_base_segments(model_dir)
    blocks = copy.deepcopy(base_blocks)
    final_norm = copy.deepcopy(base_norm)
    if use_lora:
        for blk in blocks:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(blk.attention, name, LoRALinear(getattr(blk.attention, name)))
    return Top3BackboneAdapter(blocks, final_norm, use_lora).cuda()


# ----------------------------------------------------------------------------- 可微 198 维软槽特征


def diff_soft_slot_base190(
    u_hw: torch.Tensor, cv_hw: torch.Tensor, global_phys: torch.Tensor, centers: torch.Tensor
) -> torch.Tensor:
    """`extract_soft_slot_batch` 的可微转写（同一运算序列，仅去掉 no_grad，供梯度回传到 `u_hw`）。"""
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


def diff_soft_slot_v2(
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


# ----------------------------------------------------------------------------- 镜像不变读出头


class MirrorSpatialCvHead(nn.Module):
    """`Arm 0` 与 `Arm 1` 完全共用的低容量读出头（无 CLS 线性头，两条空间×物理受控通路）。"""

    def __init__(self, num_events: int, centers: torch.Tensor, z_mu: torch.Tensor, z_sd: torch.Tensor):
        super().__init__()
        self.register_buffer("centers", centers.detach().clone())
        self.register_buffer("z_mu", z_mu.detach().clone())
        self.register_buffer("z_sd", z_sd.detach().clone())
        self._coord_cache: dict[tuple[int, int], torch.Tensor] = {}

        # 通路 ①：198 维景深/合焦截断软槽底座上的 3 潜在题材软门控镜像评分器
        self.slot_scorer = GenreGatedMirrorScorer(198, GENRE_CTX_IDX, n_genres=3)

        # 通路 ②：12 维语义角色 × 3x3 局部空间构图 + 焦点 CV 残差分支（含事件对抗 GRL）
        self.role_proj = nn.Linear(384, ROLE_DIM, bias=False)
        self.event_head = nn.Linear(ROLE_DIM, num_events)
        self.conv = nn.Sequential(
            nn.Conv2d(SPATIAL_CH, 16, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
        )
        self.attn = nn.Conv2d(16, 3, kernel_size=1)
        self.drop = nn.Dropout(0.30)
        self.res_lin = nn.Linear(48, 1, bias=False)
        nn.init.zeros_(self.res_lin.weight)

    def _coords(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        """镜像不变逐格坐标量：`|x|, y, r, 三分位高斯, 边缘带`。"""
        key = (h, w)
        if key not in self._coord_cache or self._coord_cache[key].device != device:
            ys = ((torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h) - 0.5
            xs = ((torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w) - 0.5
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            thirds = torch.exp(-(((xx.abs() - 1.0 / 6.0) ** 2 + (yy.abs() - 1.0 / 6.0) ** 2) / 0.025))
            rim = torch.zeros((h, w), device=device, dtype=torch.float32)
            rim[0, :] = rim[-1, :] = rim[:, 0] = rim[:, -1] = 1.0
            r = torch.sqrt(xx**2 + yy**2)
            self._coord_cache[key] = torch.stack([xx.abs(), yy, r, thirds, rim], dim=0).unsqueeze(0)
        return self._coord_cache[key]

    def forward(
        self, u_hw: torch.Tensor, cv_hw: torch.Tensor, global_phys: torch.Tensor, grl_alpha: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, h, w, _ = u_hw.shape
        raw198 = diff_soft_slot_v2(u_hw, cv_hw, global_phys, self.centers)
        z198 = ((raw198 - self.z_mu) / self.z_sd).clamp(-8.0, 8.0)
        s_slot = self.slot_scorer(z198, z198)

        roles = F.normalize(self.role_proj(u_hw), dim=-1)
        role_mean = F.normalize(roles.mean(dim=(1, 2)), dim=-1)
        ev_in = GradientReversal.apply(role_mean, grl_alpha) if self.training else role_mean
        ev_logits = self.event_head(ev_in)

        spatial = torch.cat(
            [roles.permute(0, 3, 1, 2), cv_hw, self._coords(h, w, u_hw.device).expand(b, -1, -1, -1)], dim=1
        )
        fmap = self.conv(spatial)
        attn = torch.softmax(self.attn(fmap).reshape(b, 3, h * w), dim=-1)
        pooled = torch.einsum("bkh,bch->bkc", attn, fmap.reshape(b, 16, h * w)).reshape(b, 3 * 16)
        s_res = self.res_lin(self.drop(pooled)).squeeze(-1)
        return s_slot + s_res, ev_logits


# ----------------------------------------------------------------------------- 缓存与数据准备


def prepare_cv_planes(packed_path: Path, shapes: np.ndarray, cache_dir: Path) -> None:
    """把 7×32×32 CV 平面预双线性重采样到每图原生网格，按 `[N, 7, 864]` fp16 紧凑落盘（含水平翻转视图）。"""
    with np.load(packed_path, allow_pickle=False) as arc:
        planes = arc["spatial_planes"].astype(np.float32)
    n = len(shapes)
    orig = np.empty((n, 7, NATIVE_TOKENS), dtype=np.float16)
    flips = np.empty((n, 7, NATIVE_TOKENS), dtype=np.float16)
    started = time.monotonic()
    for hp, wp in np.unique(shapes, axis=0):
        hp, wp = int(hp), int(wp)
        rows = np.flatnonzero((shapes[:, 0] == hp) & (shapes[:, 1] == wp))
        if hp * wp != NATIVE_TOKENS:
            raise ValueError(f"原生网格 {hp}x{wp} 分块数不是 {NATIVE_TOKENS}")
        for start in range(0, len(rows), 512):
            chunk = rows[start : start + 512]
            plane = F.interpolate(
                torch.from_numpy(planes[chunk]), size=(hp, wp), mode="bilinear", align_corners=False
            )
            orig[chunk] = plane.reshape(len(chunk), 7, NATIVE_TOKENS).numpy().astype(np.float16)
            flips[chunk] = (
                plane.reshape(len(chunk), 7, hp, wp).flip(dims=[3]).reshape(len(chunk), 7, NATIVE_TOKENS).numpy()
            ).astype(np.float16)
        print(f"  cv planes {hp}x{wp}: {len(rows)} photos", flush=True)
    np.savez(cache_dir / "cv_native_planes.npz", planes=orig, planes_flip=flips)
    print(f"cv native planes built in {time.monotonic() - started:.1f}s", flush=True)


def load_cv_planes(cache_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(cache_dir / "cv_native_planes.npz", allow_pickle=False) as arc:
        return arc["planes"], arc["planes_flip"]


def _restore_hidden(dir_mm: np.ndarray, norm_mm: np.ndarray, rows: np.ndarray) -> torch.Tensor:
    """按落盘约定还原 `h = dir_f16 * norm_f32`（fp16 传输，GPU 上转 fp32 精确还原）。"""
    d = torch.from_numpy(np.asarray(dir_mm[rows]))
    n = torch.from_numpy(np.asarray(norm_mm[rows]))
    return d.cuda(non_blocking=True).float() * n.cuda(non_blocking=True).unsqueeze(-1)


@torch.no_grad()
def build_frozen_u_cache(ctx: SimpleNamespace, cache_dir: Path, batch: int = 32) -> None:
    """冻结后三层一次性算出全量照片原图/镜像两视图的单位化分块 `u`（Arm 0 供料缓存）。"""
    meta_path = cache_dir / "frozen_u_meta.json"
    orig_path = cache_dir / "frozen_u_orig.f16.npy"
    mirror_path = cache_dir / "frozen_u_mirror.f16.npy"
    if meta_path.exists() and orig_path.exists() and mirror_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprints_sha256") == ctx.fingerprints_sha and meta.get("shape") == [ctx.n_tr, NATIVE_TOKENS, 384]:
            return
    started = time.monotonic()
    u_orig = np.lib.format.open_memmap(orig_path, mode="w+", dtype=np.float16, shape=(ctx.n_tr, NATIVE_TOKENS, 384))
    u_mirror = np.lib.format.open_memmap(mirror_path, mode="w+", dtype=np.float16, shape=(ctx.n_tr, NATIVE_TOKENS, 384))
    adapter = build_adapter(ctx.model_dir, use_lora=False)
    adapter.eval()
    with torch.no_grad():
        for hp, wp in np.unique(ctx.shapes_mid, axis=0):
            hp, wp = int(hp), int(wp)
            rows = np.flatnonzero((ctx.shapes_mid[:, 0] == hp) & (ctx.shapes_mid[:, 1] == wp))
            rope = ctx.rope[f"{hp}x{wp}"]
            for start in range(0, len(rows), batch):
                chunk = rows[start : start + batch]
                u_orig[chunk] = adapter(_restore_hidden(ctx.h8_orig_dir, ctx.h8_orig_norm, chunk), rope).cpu().numpy()
                u_mirror[chunk] = adapter(_restore_hidden(ctx.h8_mirror_dir, ctx.h8_mirror_norm, chunk), rope).cpu().numpy()
            print(f"  frozen u {hp}x{wp}: {len(rows)} photos", flush=True)
    del adapter
    torch.cuda.empty_cache()
    u_orig.flush()
    u_mirror.flush()
    del u_orig, u_mirror
    meta_path.write_text(
        json.dumps({"fingerprints_sha256": ctx.fingerprints_sha, "shape": [ctx.n_tr, NATIVE_TOKENS, 384]}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"frozen u cache built in {time.monotonic() - started:.1f}s", flush=True)


def _cv_hw(cv_planes: np.ndarray, rows: np.ndarray, shape: tuple[int, int]) -> torch.Tensor:
    hp, wp = shape
    return torch.from_numpy(np.asarray(cv_planes[rows])).cuda(non_blocking=True).float().reshape(len(rows), 7, hp, wp)


def fold_slot_stats(ctx: SimpleNamespace, fit_events: list[str], seed: int) -> dict:
    """本拟合折无监督原型 `centers` 与第 0 步 198 维特征统计 `(mu, sd)`（两视图合并，严格无标签）。"""
    fit_rows = np.flatnonzero(np.isin(ctx.event_tr, fit_events))
    centers = fit_patch_kmeans(ctx.patches_mm, ctx.offsets_found, ctx.order_tr[fit_rows], PROTO_K, seed=seed)
    shapes_fit = ctx.shapes_mid[ctx.order_tr[fit_rows]]
    raws = []
    with torch.no_grad():
        for hp, wp in np.unique(shapes_fit, axis=0):
            hp, wp = int(hp), int(wp)
            rows = fit_rows[(shapes_fit[:, 0] == hp) & (shapes_fit[:, 1] == wp)]
            for start in range(0, len(rows), 256):
                chunk = rows[start : start + 256]
                mid = ctx.order_tr[chunk]
                gp = torch.from_numpy(ctx.global_phys[mid]).cuda()
                for mm, cvp in ((ctx.u_orig, ctx.cv_planes), (ctx.u_mirror, ctx.cv_planes_flip)):
                    u = torch.from_numpy(np.asarray(mm[mid])).cuda().float().reshape(len(chunk), hp, wp, 384)
                    raws.append(extract_soft_slot_v2_batch(u, _cv_hw(cvp, mid, (hp, wp)), gp, centers).cpu().numpy())
    cat = np.concatenate(raws, axis=0)
    mu = cat.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(cat.std(axis=0, keepdims=True), 1e-5).astype(np.float32)
    return {
        "centers": centers,
        "mu": torch.from_numpy(mu),
        "sd": torch.from_numpy(sd),
        "photos": int(len(fit_rows)),
    }


# ----------------------------------------------------------------------------- 训练与推理


def bucket_photos(ctx: SimpleNamespace, photos: np.ndarray) -> list[tuple[tuple[int, int], np.ndarray]]:
    """按原生网格把照片下标切成两桶，返回 `[((hp, wp), 桶内位置)]`。"""
    shapes = ctx.grid_shapes[photos]
    out = []
    for hp, wp in np.unique(shapes, axis=0):
        sel = np.flatnonzero((shapes[:, 0] == hp) & (shapes[:, 1] == wp))
        out.append(((int(hp), int(wp)), sel))
    return out


def view_tensors(
    ctx: SimpleNamespace, arm: str, adapter: Top3BackboneAdapter | None, photos: np.ndarray, shape: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回该桶 `[2P, 864, 384]` 双视图单位分块、`[2P, 7, hp, wp]` 对位 CV 与 `[2P, 12]` 全局物理量。"""
    hp, wp = shape
    mid = ctx.order_tr[photos]
    cv = torch.stack(
        [_cv_hw(ctx.cv_planes, mid, shape), _cv_hw(ctx.cv_planes_flip, mid, shape)], dim=1
    ).reshape(2 * len(photos), 7, hp, wp)
    gp = torch.from_numpy(ctx.global_phys[mid]).cuda().repeat_interleave(2, dim=0)
    if arm == "arm0":
        u_orig = torch.from_numpy(np.asarray(ctx.u_orig[mid])).cuda(non_blocking=True).float()
        u_mirror = torch.from_numpy(np.asarray(ctx.u_mirror[mid])).cuda(non_blocking=True).float()
        u = torch.stack([u_orig, u_mirror], dim=1).reshape(2 * len(photos), NATIVE_TOKENS, 384)
    else:
        hidden = torch.stack(
            [
                _restore_hidden(ctx.h8_orig_dir, ctx.h8_orig_norm, mid),
                _restore_hidden(ctx.h8_mirror_dir, ctx.h8_mirror_norm, mid),
            ],
            dim=1,
        ).reshape(2 * len(photos), PREFIX_TOKENS + NATIVE_TOKENS, 384)
        u = adapter(hidden, ctx.rope[f"{hp}x{wp}"])
    return u, cv, gp


def _lr_lambda(step: int, total: int) -> float:
    """40 步线性 warmup + cosine 衰减到 0。"""
    if step < WARMUP_STEPS:
        return float(step + 1) / WARMUP_STEPS
    prog = (step - WARMUP_STEPS) / max(1, total - WARMUP_STEPS)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def train_arm(
    ctx: SimpleNamespace,
    arm: str,
    fit_events: list[str],
    stats: dict,
    seed: int,
    sampler: BalancedSegmentSampler,
    batch_pairs: int,
    steps: int,
) -> SimpleNamespace:
    """在给定拟合事件上训练 Arm 0（冻结骨干）或 Arm 1（最后 3 层 r=4 LoRA），两臂共用同一读出头与调度。"""
    torch.manual_seed(seed)
    adapter = build_adapter(ctx.model_dir, use_lora=True) if arm == "arm1" else None
    if adapter is not None:
        adapter.train()
    torch.manual_seed(seed)  # 头部初始化在两臂间严格一致
    head = MirrorSpatialCvHead(len(fit_events), stats["centers"], stats["mu"], stats["sd"]).cuda()
    head.train()

    head_params = [p for name, p in head.named_parameters() if not name.startswith("event_head")]
    groups = [
        {"params": head_params, "lr": HEAD_LR, "weight_decay": HEAD_WD},
        {"params": list(head.event_head.parameters()), "lr": EVENT_LR, "weight_decay": EVENT_WD},
    ]
    if adapter is not None:
        groups.append({"params": adapter.trainable_parameters(), "lr": LORA_LR, "weight_decay": LORA_WD})
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: _lr_lambda(st, steps))

    ev_to_id = {ev: i for i, ev in enumerate(fit_events)}
    rng = np.random.default_rng(seed)
    for step in range(steps):
        p_i, n_i = sampler.draw(rng, batch_pairs)
        grl_alpha = GRL_ALPHA_MAX * min(1.0, step / GRL_WARMUP_STEPS)
        # 每步 40 对按 20 对微批累积梯度：语义与一次 40 对完全等价，仅把峰值序列数减半
        micro = min(MICRO_PAIRS, batch_pairs)
        specs = []
        for start in range(0, batch_pairs, micro):
            stop = min(batch_pairs, start + micro)
            seg = np.concatenate([p_i[start:stop], n_i[start:stop]])
            uniq, inv = np.unique(seg, return_inverse=True)
            specs.append((uniq, inv, stop - start))
        total_rows = 2 * sum(len(item[0]) for item in specs)

        opt.zero_grad(set_to_none=True)
        for uniq, inv, n_pairs in specs:
            scores = torch.zeros(2 * len(uniq), device="cuda", dtype=torch.float32)
            ce_sum = torch.zeros((), device="cuda", dtype=torch.float32)
            for shape, sel in bucket_photos(ctx, uniq):
                photos = uniq[sel]
                u, cv, gp = view_tensors(ctx, arm, adapter, photos, shape)
                s, ev_logits = head(u.reshape(-1, shape[0], shape[1], 384), cv, gp, grl_alpha)
                seq_rows = torch.from_numpy((sel[:, None] * 2 + np.array([0, 1])[None, :]).reshape(-1)).cuda()
                scores = scores.index_copy(0, seq_rows, s)
                labels = torch.tensor(
                    [ev_to_id[ev] for ev in ctx.event_tr[photos].tolist()], device="cuda", dtype=torch.long
                ).repeat_interleave(2)
                ce_sum = ce_sum + F.cross_entropy(ev_logits, labels, reduction="sum")
            photo_score = 0.5 * (scores[0::2] + scores[1::2])
            inv_t = torch.from_numpy(inv).cuda()
            margin = photo_score[inv_t[:n_pairs]] - photo_score[inv_t[n_pairs:]]
            loss = F.softplus(-margin).sum() / batch_pairs + ADV_WEIGHT * (ce_sum / total_rows)
            loss.backward()

        torch.nn.utils.clip_grad_norm_([p for group in opt.param_groups for p in group["params"]], CLIP_NORM)
        opt.step()
        sched.step()

    head.eval()
    if adapter is not None:
        adapter.eval()
    return SimpleNamespace(arm=arm, head=head, adapter=adapter, seed=seed, fit_events=list(fit_events))


@torch.no_grad()
def predict_arm(ctx: SimpleNamespace, model: SimpleNamespace, mask: np.ndarray, ev_to_id: dict, batch: int = 48) -> dict:
    """对 `mask` 内照片按原生网格分桶批推理，返回两视图严格平均的单图效用与事件头诊断准确率。"""
    scores = np.zeros(ctx.n_tr, dtype=np.float32)
    ev_hits, ev_total = 0, 0
    photos_all = np.flatnonzero(mask)
    for shape, sel in bucket_photos(ctx, photos_all):
        photos_b = photos_all[sel]
        for start in range(0, len(photos_b), batch):
            chunk = photos_b[start : start + batch]
            u, cv, gp = view_tensors(ctx, model.arm, model.adapter, chunk, shape)
            s, ev_logits = model.head(u.reshape(-1, shape[0], shape[1], 384), cv, gp, 0.0)
            scores[chunk] = (0.5 * (s[0::2] + s[1::2])).cpu().numpy()
            labels = [ev_to_id.get(ev, -1) for ev in ctx.event_tr[chunk].tolist()]
            valid = torch.tensor([lab >= 0 for lab in labels], device="cuda", dtype=torch.bool)
            if bool(valid.any()):
                pred = ev_logits.argmax(dim=-1)[0::2][valid]
                gold = torch.tensor([lab for lab in labels if lab >= 0], device="cuda", dtype=torch.long)
                ev_hits += int((pred == gold).sum().item())
                ev_total += int(gold.numel())
    return {
        "scores": scores,
        "event_head_acc": float(ev_hits / ev_total) if ev_total else float("nan"),
        "event_head_n": ev_total,
    }


def run_arm(
    ctx: SimpleNamespace,
    arm: str,
    fit_events: list[str],
    stats: dict,
    seeds: list[int],
    pred_mask: np.ndarray,
    sampler: BalancedSegmentSampler,
    args: argparse.Namespace,
    timing: list[dict],
) -> dict:
    """多种子独立训练同一臂并平均其预测（Arm 0 / Arm 1 严格同抽样本数、同头调度）。"""
    ev_to_id = {ev: i for i, ev in enumerate(fit_events)}
    seed_scores = np.zeros((len(seeds), ctx.n_tr), dtype=np.float32)
    ev_accs = []
    for s_i, seed in enumerate(seeds):
        t0 = time.monotonic()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = train_arm(ctx, arm, fit_events, stats, seed, sampler, args.batch_pairs, args.steps)
        train_secs = time.monotonic() - t0
        pred = predict_arm(ctx, model, pred_mask, ev_to_id)
        seed_scores[s_i] = pred["scores"]
        if np.isfinite(pred["event_head_acc"]):
            ev_accs.append(pred["event_head_acc"])
        timing.append(
            {
                "arm": arm,
                "seed": seed,
                "fit_events": len(fit_events),
                "photos_predicted": int(pred_mask.sum()),
                "steps": args.steps,
                "train_seconds": round(train_secs, 2),
                "predict_seconds": round(time.monotonic() - t0 - train_secs, 2),
                "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
        )
        print(
            f"    {arm} seed={seed} fit={len(fit_events)} train={train_secs:.1f}s "
            f"peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()
    return {
        "mean": seed_scores.mean(axis=0),
        "seed_scores": seed_scores,
        "event_head_acc": float(np.mean(ev_accs)) if ev_accs else float("nan"),
    }


def cross_seed_corr(seed_scores: np.ndarray, mask: np.ndarray) -> dict:
    """留出集上跨种子预测的两两 Pearson 相关。"""
    sub = seed_scores[:, mask]
    corrs = [
        float(np.corrcoef(sub[i], sub[j])[0, 1]) for i in range(len(sub)) for j in range(i + 1, len(sub))
    ]
    return {
        "seeds": int(len(sub)),
        "pairs": len(corrs),
        "mean": float(np.mean(corrs)) if corrs else float("nan"),
        "min": float(np.min(corrs)) if corrs else float("nan"),
    }


def same_segment_pairs(tiers: np.ndarray, sim_l: np.ndarray, sim_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """同段去物理平局且跨档的全部对（胜者/败者下标），与迭代 4 的 `sim088` 口径一致。"""
    cross = tiers[sim_l] != tiers[sim_r]
    pos = np.where(tiers[sim_l] > tiers[sim_r], sim_l, sim_r)
    neg = np.where(tiers[sim_l] > tiers[sim_r], sim_r, sim_l)
    return pos[cross], neg[cross]


def fit_sim_acc(
    z_scores: np.ndarray, fit_events: list[str], tiers: np.ndarray, sim_l: np.ndarray, sim_r: np.ndarray,
    event_of: np.ndarray,
) -> float:
    """拟合折内部同段跨档对准确率（两端 1–3★、逐事件 z 分数、事件宏平均）。"""
    w, l = same_segment_pairs(tiers, sim_l, sim_r)
    keep = np.isin(event_of[w], fit_events) & (tiers[l] >= 1)
    if not np.any(keep):
        return float("nan")
    return macro_and_ci(score_margin_correct(z_scores, w[keep], l[keep]), event_of[w[keep]])["event_macro"]


# ----------------------------------------------------------------------------- 前置闸门与冒烟


def run_parity_gates(ctx: SimpleNamespace, model_dir: Path) -> dict:
    """LoRA 注入零扰动闸（`B` 全零时与冻结后三层逐位全等）与可微软槽一致性闸。"""
    frozen = build_adapter(model_dir, use_lora=False).eval()
    lora = build_adapter(model_dir, use_lora=True).eval()
    gates: dict[str, object] = {}
    with torch.no_grad():
        for hp, wp in ((24, 36), (36, 24)):
            rows = np.flatnonzero(ctx.shapes_mid[:, 0] == hp)[:4]
            hidden = _restore_hidden(ctx.h8_orig_dir, ctx.h8_orig_norm, rows)
            rope = ctx.rope[f"{hp}x{wp}"]
            u_frozen = frozen(hidden, rope)
            u_lora = lora(hidden, rope)
            gates[f"lora_noop_{hp}x{wp}_max_abs"] = float((u_frozen - u_lora).abs().max().item())
            u_ref = u_frozen.reshape(4, hp, wp, 384)
            cv = _cv_hw(ctx.cv_planes, rows, (hp, wp))
            gp = torch.from_numpy(ctx.global_phys[rows]).cuda()
            centers = F.normalize(torch.randn(16, 384, device="cuda"), dim=-1)
            ref = extract_soft_slot_v2_batch(u_ref, cv, gp, centers)
            with torch.enable_grad():
                u_in = u_ref.detach().clone().requires_grad_(True)
                mine = diff_soft_slot_v2(u_in, cv, gp, centers)
                gates[f"diff_slot_{hp}x{wp}_max_abs"] = float((ref - mine).abs().max().item())
                mine.sum().backward()
                gates[f"diff_slot_{hp}x{wp}_autograd"] = bool(
                    u_in.grad is not None and float(u_in.grad.abs().sum()) > 0
                )
    del frozen, lora
    torch.cuda.empty_cache()
    for key, value in gates.items():
        if key.endswith("_max_abs") and float(value) > 1e-4:
            raise ValueError(f"前置一致性闸未过: {key}={float(value):.3e} > 1e-4")
        if key.endswith("_autograd") and not bool(value):
            raise ValueError(f"可微软槽未回传梯度: {key}")
    print("PARITY GATES PASSED: " + ", ".join(f"{k}={v}" for k, v in gates.items()), flush=True)
    return gates


def run_smoke(ctx: SimpleNamespace, args: argparse.Namespace, folds: list[list[str]], pair_ctx: dict) -> int:
    """冒烟：单折单内半的两臂各若干步，报告每步耗时与显存峰值。"""
    all_events = [ev for fold in folds for ev in fold]
    fit_events = [ev for ev in all_events if ev not in folds[0]]
    sub_fit = fit_events[::2]
    val_hm = np.isin(ctx.event_tr, fit_events[1::2])
    print(f"smoke: fit={len(sub_fit)} events, val={int(val_hm.sum())} photos, steps={args.smoke}", flush=True)
    stats = fold_slot_stats(ctx, sub_fit, seed=26000)
    sampler = BalancedSegmentSampler(
        pair_ctx["sim_l"], pair_ctx["sim_r"], pair_ctx["phys_eq"], pair_ctx["win_l"], pair_ctx["win_r"],
        ctx.tiers_tr, ctx.event_tr, sub_fit,
    )
    for arm in ("arm0", "arm1"):
        if args.smoke_arm and args.smoke_arm != arm:
            continue
        ev_to_id = {ev: i for i, ev in enumerate(sub_fit)}
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        model = train_arm(ctx, arm, sub_fit, stats, 26000, sampler, args.batch_pairs, args.smoke)
        train_secs = time.monotonic() - t0
        peak = torch.cuda.max_memory_allocated() / 1e9
        reserved = torch.cuda.max_memory_reserved() / 1e9
        t1 = time.monotonic()
        pred = predict_arm(ctx, model, val_hm, ev_to_id)
        print(
            f"SMOKE {arm}: steps={args.smoke} train={train_secs:.2f}s ({train_secs / args.smoke * 1000:.0f} ms/step) "
            f"peak={peak:.2f}GB reserved={reserved:.2f}GB predict({int(val_hm.sum())} photos)="
            f"{time.monotonic() - t1:.2f}s ev_head_acc={pred['event_head_acc']:.3f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()
    return 0


# ----------------------------------------------------------------------------- 融合与评估


def mix_z(in_v: np.ndarray, out_v: np.ndarray, event_tr: np.ndarray, fit_m: np.ndarray) -> np.ndarray:
    """同折严格样本外混用：拟合事件用 inner 预测，留出事件用 outer 全折预测（逐事件 z 分数）。"""
    v = zscore_by_event(out_v, event_tr)
    v[fit_m] = zscore_by_event(in_v, event_tr)[fit_m]
    return v.astype(np.float32)


def exp_of(probs4: np.ndarray) -> np.ndarray:
    return (probs4 * np.arange(4)[None, :]).sum(axis=1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mid", type=Path, default=CACHE_ROOT / "native-mid-l8-v1-train-20261127")
    parser.add_argument(
        "--foundation", type=Path, default=CACHE_ROOT / "native-foundation-v1-train-20261125"
    )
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
    parser.add_argument("--batch-pairs", type=int, default=48)
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--smoke", type=int, default=0, help="只跑指定步数的冒烟计时并退出（0 表示正式全量）")
    parser.add_argument("--smoke-arm", type=str, default="", help="冒烟时只测指定臂（arm0/arm1）")
    parser.add_argument("--dev-quick", action="store_true", help="仅用于管线自检：只跑首折、单种子并跳过内层两半（不用于正式结论）")
    parser.add_argument("--cache-dir", type=Path, default=None, help="大缓存（CV 预重采样与冻结 u）目录，默认同 --out")
    parser.add_argument("--resume", action="store_true", help="复用已完成的折级检查点（仅重跑未完成折与融合评估）")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir if args.cache_dir is not None else args.out
    cache_dir.mkdir(parents=True, exist_ok=True)
    timing: list[dict] = []

    # 显存硬上限：超出物理显存会触发 WDDM 共享内存换页（实测慢 5-7 倍），故让缓存分配器提前复用/释放
    torch.cuda.set_per_process_memory_fraction(0.90)

    # ---- 身份与前置校验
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

    f_row_of = {fp: i for i, fp in enumerate(found_fps)}
    order_tr = np.array([f_row_of[fp] for fp in train_fps], dtype=np.int64)

    # ---- 冻结底座与缓存
    shapes_mid = np.load(args.mid / "grid_shapes.i16.npy")
    geom_att_found = np.load(args.foundation / "geom_attitude.f32.npy")
    rigid_found = np.load(args.packed_cv, allow_pickle=False)["rigid_features"].astype(np.float32)
    offsets_found = np.load(args.foundation / "grid_offsets.i64.npy")
    patches_mm = np.load(args.foundation / "patches.f16.npy", mmap_mode="r")
    global_phys = build_clean_global_phys(rigid_found, geom_att_found)
    rigid_tr = rigid_found[order_tr]
    geom_att_tr = geom_att_found[order_tr]

    rope_cpu = torch.load(args.mid / "rope_embeddings.pt", map_location="cpu")
    rope = {key: (cos.cuda(), sin.cuda()) for key, (cos, sin) in rope_cpu.items()}
    if sorted(rope) != ["24x36", "36x24"]:
        raise ValueError(f"RoPE 分辨率桶异常: {sorted(rope)}")

    ctx = SimpleNamespace(
        model_dir=args.model_dir,
        n_tr=n_tr,
        order_tr=order_tr,
        shapes_mid=shapes_mid,
        grid_shapes=shapes_mid[order_tr],
        rope=rope,
        event_tr=event_tr,
        tiers_tr=tiers_tr,
        global_phys=global_phys,
        patches_mm=patches_mm,
        offsets_found=offsets_found,
        fingerprints_sha=hashlib.sha256("\n".join(found_fps).encode()).hexdigest(),
        h8_orig_dir=np.load(args.mid / "h8_orig_dir.f16.npy", mmap_mode="r"),
        h8_orig_norm=np.load(args.mid / "h8_orig_norm.f32.npy", mmap_mode="r"),
        h8_mirror_dir=np.load(args.mid / "h8_mirror_dir.f16.npy", mmap_mode="r"),
        h8_mirror_norm=np.load(args.mid / "h8_mirror_norm.f32.npy", mmap_mode="r"),
    )
    if not (cache_dir / "cv_native_planes.npz").exists():
        prepare_cv_planes(args.packed_cv, shapes_mid, cache_dir)
    ctx.cv_planes, ctx.cv_planes_flip = load_cv_planes(cache_dir)
    if ctx.cv_planes.shape != (n_tr, 7, NATIVE_TOKENS):
        raise ValueError(f"CV 预重采样缓存形状异常: {ctx.cv_planes.shape}")
    build_frozen_u_cache(ctx, cache_dir)
    ctx.u_orig = np.load(cache_dir / "frozen_u_orig.f16.npy", mmap_mode="r")
    ctx.u_mirror = np.load(cache_dir / "frozen_u_mirror.f16.npy", mmap_mode="r")
    if ctx.u_orig.shape != (n_tr, NATIVE_TOKENS, 384) or ctx.u_mirror.shape != (n_tr, NATIVE_TOKENS, 384):
        raise ValueError(f"冻结 u 缓存形状异常: {ctx.u_orig.shape}")

    parity = run_parity_gates(ctx, args.model_dir)

    probe_head = MirrorSpatialCvHead(11, torch.zeros(16, 384), torch.zeros(1, 198), torch.ones(1, 198))
    probe_lora = build_adapter(args.model_dir, use_lora=True)
    param_counts = {
        "head_total": int(sum(p.numel() for p in probe_head.parameters())),
        "head_slot_scorer": int(sum(p.numel() for p in probe_head.slot_scorer.parameters())),
        "head_event_head": int(sum(p.numel() for p in probe_head.event_head.parameters())),
        "lora_trainable": int(sum(p.numel() for p in probe_lora.trainable_parameters())),
        "backbone_frozen": int(sum(p.numel() for p in probe_lora.parameters() if not p.requires_grad)),
    }
    del probe_head, probe_lora
    torch.cuda.empty_cache()
    print(f"PARAM COUNTS: {param_counts}", flush=True)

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

    pair_ctx = {"sim_l": sim_l, "sim_r": sim_r, "phys_eq": strata["phys_equivalent"], "win_l": win_l, "win_r": win_r}
    if args.smoke:
        return run_smoke(ctx, args, [train_events[i::3] for i in range(3)], pair_ctx)

    it3_cache = np.load(args.iter3_branch_cache, allow_pickle=False)
    it4_cache = np.load(args.iter4_dir / "v2bal_branch_cache.npz", allow_pickle=False)
    anchors = np.load(args.iter4_dir / "oof_iter4_1_probs.npz", allow_pickle=False)
    oof_v2_bal = anchors["oof_v2_bal"].astype(np.float32)

    folds = [train_events[fold::3] for fold in range(3)]
    if args.dev_quick:
        folds = folds[:1]
        print("DEV-QUICK: 仅首折 / 单种子 / 跳过内层两半，输出仅供管线自检", flush=True)
    features_tr = {"joint": features["joint"][train_idx]}
    j_scaled = (features_tr["joint"] / math.sqrt(384.0)).astype(np.float32)

    fusion_specs = (
        ("iter5_frozen_add", "arm0"),
        ("iter5_lora_rep", "arm1"),
        ("iter5_lora_add", "arm1"),
    )
    methods = (
        "baseline_joint",
        "iter3_ea_clean_global",
        "iter3_ea_clean_prog10",
        "iter4_1_v2bal_global",
        "iter4_1_v2bal_prog10",
        "iter5_frozen_add_global",
        "iter5_frozen_add_prog10",
        "iter5_lora_rep_global",
        "iter5_lora_rep_prog10",
        "iter5_lora_add_global",
        "iter5_lora_add_prog10",
    )
    oof_probs = {m: np.zeros((n_tr, 4), dtype=np.float64) for m in methods}
    for m in methods:
        if m in anchors.files:
            oof_probs[m] = anchors[m].astype(np.float64)
        elif m.startswith("baseline") or m.startswith("iter3_ea_clean") or m.startswith("iter4_1"):
            raise ValueError(f"参照锚点 {m} 不在 oof_iter4_1_probs.npz 中")

    oof = {"arm0": np.zeros(n_tr, dtype=np.float32), "arm1": np.zeros(n_tr, dtype=np.float32)}
    cache_out: dict[str, np.ndarray] = {}
    fit_acc = {"arm0": [], "arm1": [], "slot_v2_bal_198": []}
    cross_seed: dict[str, dict] = {}
    ev_head_acc = {"arm0": [], "arm1": []}
    state_path = args.out / "iter5_state.npz"
    state_json = args.out / "iter5_state.json"
    done_folds = 0
    if args.resume and state_path.exists() and state_json.exists():
        with np.load(state_path, allow_pickle=False) as arc:
            cache_out = {k: arc[k] for k in arc.files if k.startswith("cache_")}
        cache_out = {k[len("cache_") :]: v for k, v in cache_out.items()}
        with np.load(state_path, allow_pickle=False) as arc:
            oof = {"arm0": arc["oof_arm0"], "arm1": arc["oof_arm1"]}
        prior = json.loads(state_json.read_text(encoding="utf-8"))
        fit_acc = prior["fit_acc"]
        cross_seed = prior["cross_seed"]
        ev_head_acc = prior["ev_head_acc"]
        timing = prior["timing"]
        done_folds = int(prior["done_folds"])
        print(f"RESUME: 已完成 {done_folds} 折，直接复用其分支预测", flush=True)

    def save_state(completed: int) -> None:
        np.savez(
            state_path,
            **{f"cache_{k}": v for k, v in cache_out.items()},
            oof_arm0=oof["arm0"],
            oof_arm1=oof["arm1"],
        )
        state_json.write_text(
            json.dumps(
                {
                    "done_folds": completed,
                    "fit_acc": {k: [float(x) for x in v] for k, v in fit_acc.items()},
                    "cross_seed": cross_seed,
                    "ev_head_acc": {k: [float(x) for x in v] for k, v in ev_head_acc.items()},
                    "timing": timing,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )

    for fid, held_events in enumerate(folds):
        fit_events = [ev for ev in train_events if ev not in held_events]
        fit_m = np.isin(event_tr, fit_events)
        held_m = np.isin(event_tr, held_events)
        inner_halves = [fit_events[::2], fit_events[1::2]]
        print(f"\n=== fold {fid + 1}/3 held={held_events} ===", flush=True)

        if fid < done_folds:
            in_arm = {arm: cache_out[f"f{fid}_in_{arm}"] for arm in ("arm0", "arm1")}
            out_arm = {arm: cache_out[f"f{fid}_out_{arm}"] for arm in ("arm0", "arm1")}
            print(f"  fold {fid + 1} 复用已存分支预测", flush=True)
        else:
            in_arm = {}
            for hid, val_half in enumerate(inner_halves):
                if args.dev_quick:
                    break
                sub_fit = [ev for ev in fit_events if ev not in val_half]
                val_hm = np.isin(event_tr, val_half)
                stats = fold_slot_stats(ctx, sub_fit, seed=26000 + 100 * fid + 10 * hid)
                sampler = BalancedSegmentSampler(
                    sim_l, sim_r, pair_ctx["phys_eq"], win_l, win_r, tiers_tr, event_tr, sub_fit
                )
                for arm in ("arm0", "arm1"):
                    seeds = [26000 + 100 * fid + 10 * hid + 31 * k for k in range(2)]
                    res = run_arm(ctx, arm, sub_fit, stats, seeds, val_hm, sampler, args, timing)
                    in_arm.setdefault(arm, np.zeros(n_tr, dtype=np.float32))[val_hm] = res["mean"][val_hm]
                    if np.isfinite(res["event_head_acc"]):
                        ev_head_acc[arm].append(res["event_head_acc"])

            stats_full = fold_slot_stats(ctx, fit_events, seed=27000 + 100 * fid)
            sampler_full = BalancedSegmentSampler(
                sim_l, sim_r, pair_ctx["phys_eq"], win_l, win_r, tiers_tr, event_tr, fit_events
            )
            outer_seeds = [27000 + 100 * fid + 31 * k for k in range(3 if fid == 0 else 2)]
            if args.dev_quick:
                outer_seeds = outer_seeds[:1]
            for arm in ("arm0", "arm1"):
                in_arm.setdefault(arm, np.zeros(n_tr, dtype=np.float32))
            all_m = np.ones(n_tr, dtype=bool)
            out_arm = {}
            for arm in ("arm0", "arm1"):
                res = run_arm(ctx, arm, fit_events, stats_full, outer_seeds, all_m, sampler_full, args, timing)
                out_arm[arm] = res["mean"]
                oof[arm][held_m] = res["mean"][held_m]
                cache_out[f"f{fid}_in_{arm}"] = in_arm[arm]
                cache_out[f"f{fid}_out_{arm}"] = res["mean"]
                if np.isfinite(res["event_head_acc"]):
                    ev_head_acc[arm].append(res["event_head_acc"])
                if fid == 0:
                    cross_seed[arm] = cross_seed_corr(res["seed_scores"], held_m)
                    cache_out[f"f0_seed_{arm}"] = res["seed_scores"]
                fit_acc[arm].append(
                    fit_sim_acc(zscore_by_event(res["mean"], event_tr), fit_events, tiers_tr, sim_l, sim_r, event_tr)
                )
            fit_acc["slot_v2_bal_198"].append(
                fit_sim_acc(
                    zscore_by_event(it4_cache[f"f{fid}_out_v2bal"], event_tr), fit_events, tiers_tr, sim_l, sim_r,
                    event_tr,
                )
            )
            save_state(fid + 1)
        cache_out[f"f{fid}_in_v2bal"] = it4_cache[f"f{fid}_in_v2bal"]
        cache_out[f"f{fid}_out_v2bal"] = it4_cache[f"f{fid}_out_v2bal"]

        # ---- 嵌套 ExplainAway 融合对决（零样本内泄漏：融合头只在 fit_events 上拟合）
        b_lin = mix_z(it3_cache[f"f{fid}_inner_slot_lin"], it3_cache[f"f{fid}_full_sl_l"], event_tr, fit_m)
        b_tnt = mix_z(it3_cache[f"f{fid}_inner_tech_nt"], it3_cache[f"f{fid}_full_t_nt"], event_tr, fit_m)
        b_v2bal = mix_z(it4_cache[f"f{fid}_in_v2bal"], it4_cache[f"f{fid}_out_v2bal"], event_tr, fit_m)
        b_arm = {
            arm: mix_z(in_arm[arm], out_arm[arm], event_tr, fit_m) for arm in ("arm0", "arm1")
        }
        specs = {
            "iter5_frozen_add": [b_lin, b_v2bal, b_tnt, b_arm["arm0"]],
            "iter5_lora_rep": [b_lin, b_arm["arm1"], b_tnt],
            "iter5_lora_add": [b_lin, b_v2bal, b_tnt, b_arm["arm1"]],
        }
        for prefix, cols in specs.items():
            ext = (np.stack(cols, axis=1) * EXT_SCALE).astype(np.float32)
            pg, pp = train_explain_away_head(
                np.concatenate([j_scaled, ext], axis=1), tiers_tr, event_tr, times_tr, fit_events,
                tourney_alpha=TOURNEY_ALPHA,
            )
            oof_probs[f"{prefix}_global"][held_m] = pg[held_m]
            oof_probs[f"{prefix}_prog10"][held_m] = pp[held_m]
        print(f"  fold {fid + 1} done at {time.monotonic() - started:.0f}s", flush=True)

    np.savez(args.out / "iter5_branch_cache.npz", **cache_out)

    # ---- 评估面板
    pos_of_fp = {fp: idx for idx, fp in enumerate(train_fps)}
    golden_rows = pair_rows(read_groups(args.dataset), pos_of_fp, event_tr, set(train_events))
    g_win = np.array([r["winner"] for r in golden_rows], dtype=np.int64)
    g_los = np.array([r["loser"] for r in golden_rows], dtype=np.int64)
    g_gap = np.array([r["gap"] for r in golden_rows], dtype=np.int64)
    g_ev = np.array([r["event"] for r in golden_rows])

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
        "slot_v2_bal_198": oof_v2_bal,
        "arm0_frozen_head": oof["arm0"],
        "arm1_lora_top3_r4": oof["arm1"],
    }
    fit_key = {"slot_v2_bal_198": "slot_v2_bal_198", "arm0_frozen_head": "arm0", "arm1_lora_top3_r4": "arm1"}
    branch_panel = {}
    aes_only = tiers_tr[l_088] >= 1
    for name, sc in branch_scores.items():
        branch_panel[name] = {
            "sim088_all": macro_and_ci(score_margin_correct(sc, w_088, l_088), ev_088),
            "sim088_aes_1to3": macro_and_ci(
                score_margin_correct(sc, w_088[aes_only], l_088[aes_only]), ev_088[aes_only]
            ),
            "win_reframe": macro_and_ci(score_margin_correct(sc, win_pos, win_neg), win_ev),
            "shallow_aes_1to3": macro_and_ci(
                score_margin_correct(sc, w_088[shallow_aes_088], l_088[shallow_aes_088]), ev_088[shallow_aes_088]
            ),
            "golden_all": macro_and_ci(score_margin_correct(sc, g_win, g_los), g_ev),
            "golden_gap1": macro_and_ci(score_margin_correct(sc, g_win[g_gap == 1], g_los[g_gap == 1]), g_ev[g_gap == 1]),
            "golden_gap_ge3": macro_and_ci(
                score_margin_correct(sc, g_win[g_gap >= 3], g_los[g_gap >= 3]), g_ev[g_gap >= 3]
            ),
            "fit_sim_acc": float(np.nanmean(fit_acc[fit_key[name]])),
            "fit_sim_acc_by_fold": [float(x) for x in fit_acc[fit_key[name]]],
            "heldout_cross_seed_corr": None,
        }
    branch_panel["arm0_frozen_head"]["heldout_cross_seed_corr"] = cross_seed.get("arm0")
    branch_panel["arm1_lora_top3_r4"]["heldout_cross_seed_corr"] = cross_seed.get("arm1")
    branch_panel["event_head_fit_acc"] = {
        "arm0": float(np.nanmean(ev_head_acc["arm0"])) if ev_head_acc["arm0"] else float("nan"),
        "arm1": float(np.nanmean(ev_head_acc["arm1"])) if ev_head_acc["arm1"] else float("nan"),
        "chance_note": "11 或 5-6 类事件分类随机水平约 0.09-0.18",
    }

    paired_arm = {
        key: paired_event_diff(
            {"by_event": branch_panel["arm1_lora_top3_r4"][key]["by_event"]},
            {"by_event": branch_panel["arm0_frozen_head"][key]["by_event"]},
        )
        for key in ("sim088_aes_1to3", "win_reframe", "golden_all")
    }
    paired_slot = {
        key: paired_event_diff(
            {"by_event": branch_panel["arm1_lora_top3_r4"][key]["by_event"]},
            {"by_event": branch_panel["slot_v2_bal_198"][key]["by_event"]},
        )
        for key in ("sim088_aes_1to3", "win_reframe", "golden_all")
    }

    results = {}
    for m_name in methods:
        p4 = oof_probs[m_name]
        results[m_name] = evaluate_probs(
            p4, tiers_tr, event_tr, seg_tr, train_events, w_088, l_088, ev_088, shallow_aes_088, win_pos, win_neg,
            win_ev, g_win, g_los, g_gap, g_ev, retouched_tr, retouched_events, folds, abs_pairs_tr,
        )
    paired_refs = {}
    for m_name in methods:
        if m_name == "baseline_joint":
            continue
        paired_refs[m_name] = {
            ref: paired_event_diff(
                {"by_event": results[m_name]["by_event_ap3"]}, {"by_event": results[ref]["by_event_ap3"]}
            )
            for ref in ("baseline_joint", "iter3_ea_clean_prog10", "iter4_1_v2bal_prog10", "iter5_frozen_add_prog10")
            if ref != m_name
        }

    gates = build_gates(branch_panel, paired_arm, paired_refs, results, cross_seed, ev_head_acc)

    report = {
        "experiment": "iter5_backbone_lora_20261127",
        "scope": "v2 train 14 events 3-fold outer x 2-half inner nested OOF; val/test strictly untouched",
        "design": {
            "backbone": "DINOv3-S fp32, frozen model.layer[0..8] from native-mid-l8-v1 cache; trainable model.layer[9..11] + final norm",
            "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT, "targets": "attention.q/k/v/o_proj", "B_init": "zeros"},
            "head": {
                "path1": "differentiable 198-d soft-slot -> GenreGatedMirrorScorer(198, GENRE_CTX_IDX, 3 genres)",
                "path2": "12-d role projection + 3x3 conv spatial x focus-CV residual + GRL event head",
                "mirror": "u(I) = 0.5 * (s_orig + s_mir), both views always evaluated",
            },
            "optimizer": {
                "lora": {"lr": LORA_LR, "weight_decay": LORA_WD},
                "head": {"lr": HEAD_LR, "weight_decay": HEAD_WD},
                "event_head": {"lr": EVENT_LR, "weight_decay": EVENT_WD},
                "steps": args.steps,
                "warmup": WARMUP_STEPS,
                "schedule": "linear warmup + cosine",
                "clip_grad_norm": CLIP_NORM,
                "grl_alpha": f"{GRL_ALPHA_MAX} * min(1, step/{GRL_WARMUP_STEPS})",
                "batch_pairs": args.batch_pairs,
                "micro_pairs": MICRO_PAIRS,
                "adv_weight": ADV_WEIGHT,
            },
            "folds": {"outer": [list(f) for f in folds], "inner_halves": "fit_events[::2] / fit_events[1::2]", "seeds": {
                "inner": 2, "outer_fid0": 3, "outer_fid1_2": 2}},
        },
        "branch_comparison": branch_panel,
        "arm1_minus_arm0_paired": paired_arm,
        "arm1_minus_slot_v2_bal_paired": paired_slot,
        "methods": results,
        "paired_event_ap3_diffs": paired_refs,
        "gates": gates,
        "parity_gates": parity,
        "param_counts": param_counts,
        "timing": timing,
        "provenance": {
            "script_sha256": digest(Path(__file__)),
            "mid_identity_sha256": digest(args.mid / "identity.json"),
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "git_note": "only train/iter5_backbone_lora.py added; no other file modified",
        },
    }
    report = _finite(report)
    write_json(args.out / "report.json", report)
    print_summary(report)
    return 0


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


def evaluate_probs(
    p4: np.ndarray, tiers_tr: np.ndarray, event_tr: np.ndarray, seg_tr: np.ndarray, train_events: list[str],
    w_088: np.ndarray, l_088: np.ndarray, ev_088: np.ndarray, shallow_aes_088: np.ndarray,
    win_pos: np.ndarray, win_neg: np.ndarray, win_ev: np.ndarray,
    g_win: np.ndarray, g_los: np.ndarray, g_gap: np.ndarray, g_ev: np.ndarray,
    retouched_tr: np.ndarray, retouched_events: list[str], folds: list[list[str]],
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
    ret_ap_by_ev = {
        ev: float(binary_ranking(retouched_tr[event_tr == ev] == 1, p_ge3[event_tr == ev])["ap"])
        for ev in retouched_events
        if binary_ranking(retouched_tr[event_tr == ev] == 1, p_ge3[event_tr == ev])["ap"] is not None
    }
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


def build_gates(
    branch_panel: dict, paired_arm: dict, paired_refs: dict, results: dict, cross_seed: dict, ev_head_acc: dict
) -> dict:
    """预登记闸门自动判定：单变量骨干增益、Prog10 升级、以及背题判死条件。"""
    gain = {}
    for key in ("sim088_aes_1to3", "win_reframe", "golden_all"):
        d = paired_arm[key]
        gain[key] = {
            "mean": d["mean"],
            "event_bootstrap95": d["event_bootstrap95"],
            "positive_events": d["positive_events"],
            "pass": bool(d["mean"] > 0.0 and d["event_bootstrap95"][0] > 0.0),
        }
    gain["pass_any_primary_panel"] = bool(any(gain[k]["pass"] for k in ("sim088_aes_1to3", "win_reframe", "golden_all")))

    def upgrade_block(method: str) -> dict:
        d = paired_refs[method]["iter4_1_v2bal_prog10"]
        return {
            "method": method,
            "ap_ge3": results[method]["ap_ge3"],
            "ap_ge3_threshold": AP3_UPGRADE_THRESHOLD,
            "paired_vs_iter4_1_v2bal_prog10": d,
            "pass": bool(
                results[method]["ap_ge3"] > AP3_UPGRADE_THRESHOLD and d["event_bootstrap95"][0] > 0.0
            ),
        }

    upgrade = upgrade_block("iter5_lora_add_prog10")
    upgrade["diagnostic_rep_variant"] = upgrade_block("iter5_lora_rep_prog10")
    upgrade["pass"] = bool(upgrade["pass"])

    arm0_fit = branch_panel["arm0_frozen_head"]["fit_sim_acc"]
    arm1_fit = branch_panel["arm1_lora_top3_r4"]["fit_sim_acc"]
    arm0_held = branch_panel["arm0_frozen_head"]["sim088_aes_1to3"]["event_macro"]
    arm1_held = branch_panel["arm1_lora_top3_r4"]["sim088_aes_1to3"]["event_macro"]
    corr0 = cross_seed.get("arm0", {}).get("mean", float("nan"))
    corr1 = cross_seed.get("arm1", {}).get("mean", float("nan"))
    event_leak = bool(max(np.nanmean(ev_head_acc["arm0"]), np.nanmean(ev_head_acc["arm1"])) > 0.50)
    in_sample_only = bool((arm1_fit - arm0_fit) > 0.03 and (arm1_held - arm0_held) < 0.0)
    seed_unstable = bool(np.isfinite(corr1) and corr1 < 0.80 and np.isfinite(corr0) and corr0 > 0.90)
    lora_ap3_drop = bool(
        min(results["iter5_lora_rep_prog10"]["ap_ge3"], results["iter5_lora_add_prog10"]["ap_ge3"])
        < results["iter4_1_v2bal_prog10"]["ap_ge3"] - 0.005
        and min(
            paired_refs["iter5_lora_rep_prog10"]["iter4_1_v2bal_prog10"]["event_bootstrap95"][1],
            paired_refs["iter5_lora_add_prog10"]["iter4_1_v2bal_prog10"]["event_bootstrap95"][1],
        )
        < 0.0
    )
    death = {
        "definition": (
            "背题/失效判死：事件身份泄漏(event head fit acc>0.50)、仅样本内增益(fit_sim_acc 提升>0.03 但留出 sim1-3 下降)、"
            "种子不稳定(arm1 跨种子 corr<0.80 而 arm0>0.90)、LoRA 融合 Prog10 AP>=3 显著回退(CI 上界<0)"
        ),
        "event_identity_leak": event_leak,
        "in_sample_only_gain": in_sample_only,
        "seed_instability": seed_unstable,
        "lora_fusion_ap3_regression": lora_ap3_drop,
        "arm1_fit_minus_arm0_fit": float(arm1_fit - arm0_fit),
        "arm1_minus_arm0_heldout_sim1to3": float(arm1_held - arm0_held),
        "any_death_trigger": bool(event_leak or in_sample_only or seed_unstable or lora_ap3_drop),
    }
    return {
        "single_variable_backbone_gain": {"definition": "Arm1 相对 Arm0 在任一主面板事件级配对差 mean>0 且 95%CI 下界>0", **gain},
        "prog10_upgrade": {
            "definition": "iter5_lora_add_prog10 的 AP>=3 > 0.235 且相对 iter4_1_v2bal_prog10 的配对差 95%CI 下界>0",
            **upgrade,
        },
        "death_by_memorization": death,
    }


def _fmt(value, spec: str = ".4f") -> str:
    """指标格式化：非有限或缺失值显示为 n/a。"""
    if isinstance(value, (int, float)) and value == value:
        return format(value, spec)
    return "n/a"


def print_summary(report: dict) -> None:
    """终端摘要：单分支面板、融合方法矩阵与闸门判定。"""
    print("\n=== SINGLE-BRANCH PANEL (v2 train 14-event OOF) ===", flush=True)
    hdr = (
        f"{'branch':22s} | {'fit_acc':7s} | {'corr':6s} | {'SimAll':6s} | {'Sim1-3':6s} | {'WinRef':6s} "
        f"| {'Shal13':6s} | {'Golden':6s} | {'G1':6s} | {'G3':6s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for name, b in report["branch_comparison"].items():
        if name == "event_head_fit_acc":
            continue
        corr = b["heldout_cross_seed_corr"]
        corr_s = _fmt(corr["mean"], ".3f") if corr else "  n/a"
        print(
            f"{name:22s} | {_fmt(b['fit_sim_acc'])} | {corr_s} | {_fmt(b['sim088_all']['event_macro'])} "
            f"| {_fmt(b['sim088_aes_1to3']['event_macro'])} | {_fmt(b['win_reframe']['event_macro'])} "
            f"| {_fmt(b['shallow_aes_1to3']['event_macro'])} | {_fmt(b['golden_all']['event_macro'])} "
            f"| {_fmt(b['golden_gap1']['event_macro'])} | {_fmt(b['golden_gap_ge3']['event_macro'])}",
            flush=True,
        )
    print("\n  arm1 - arm0 paired:", flush=True)
    for key, d in report["arm1_minus_arm0_paired"].items():
        print(f"    {key:18s}: {_fmt(d['mean'], '+.4f')} {d['event_bootstrap95']} ({d['positive_events']}/{d['events']})", flush=True)

    print("\n=== FUSION MATRIX ===", flush=True)
    hdr = (
        f"{'method':28s} | {'AP>=3':6s} | {'AP>=2':6s} | {'AP>=1':6s} | {'Rec4':6s} | {'SegVar':6s} "
        f"| {'Sim1-3':6s} | {'Shal13':6s} | {'Golden':6s} | {'AbsD2':6s} | {'Retouch':7s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for m, r in report["methods"].items():
        print(
            f"{m:28s} | {_fmt(r['ap_ge3'])} | {_fmt(r['ap_ge2'])} | {_fmt(r['ap_ge1'])} | {_fmt(r['balanced_recall_4tier'])} "
            f"| {_fmt(r['between_segment_variance_share'])} | {_fmt(r['sim088_aes_1to3']['event_macro'])} "
            f"| {_fmt(r['shallow_aes_1to3']['event_macro'])} | {_fmt(r['golden_all']['event_macro'])} "
            f"| {_fmt(r['abs_heldout_dstar_ge2'])} | {_fmt(r['retouched_ap'])}",
            flush=True,
        )
    print("\n  paired AP>=3 vs references:", flush=True)
    for m, refs in report["paired_event_ap3_diffs"].items():
        for ref, d in refs.items():
            print(f"    {m:28s} vs {ref:26s}: {_fmt(d['mean'], '+.4f')} {d['event_bootstrap95']}", flush=True)

    print("\n=== GATES ===", flush=True)
    g = report["gates"]
    print(f"  backbone single-variable gain: {g['single_variable_backbone_gain']['pass_any_primary_panel']}", flush=True)
    for key in ("sim088_aes_1to3", "win_reframe", "golden_all"):
        d = g["single_variable_backbone_gain"][key]
        print(f"    {key:18s}: {_fmt(d['mean'], '+.4f')} {d['event_bootstrap95']} pass={d['pass']}", flush=True)
    up = g["prog10_upgrade"]
    print(f"  prog10 upgrade ({up['method']}): AP>=3={_fmt(up['ap_ge3'])} pass={up['pass']}", flush=True)
    death = g["death_by_memorization"]
    flags = {k: v for k, v in death.items() if isinstance(v, bool)}
    print(f"  death_by_memorization: {death['any_death_trigger']} -> {flags}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
