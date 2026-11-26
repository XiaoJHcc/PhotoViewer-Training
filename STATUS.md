# STATUS — 自动选片训练当前进度

> 最近更新：2026-11-26（完成 `v2 val` 单次冻结验真与 `v2 train` 迭代 4/4.1 天花板封板；用户拍板下一会话主攻**路线 A：目标对齐的轻量骨干微调**）。数字真源 → [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §5。
> 用户亲笔真源 → [docs/HUMAN.md](docs/HUMAN.md)；目标 → [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) §3/§4；方法论 → [docs/METHODOLOGY.md](docs/METHODOLOGY.md)；已验证有效经验与墓碑 → [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §2.1/§6；证据与交接契约 → [EXECUTION-LOG.md](EXECUTION-LOG.md) `2026-11-26` 末条。

## 距目标（≥3★ 选出与 0–3★ 准确打分）

正式留出仪表盘只评 `v2 val` 四事件（5437 张，单次冻结评测；迭代 4/4.1 全程在 `train` 封板，未再触碰 `val`）；旧星为代理真值，四档 = 0／1／2／≥3。

| 方法（val 四事件冻结评测） | AP≥3 宏均 (照片加权) | AP≥3 闭合 | AP≥1 (闭合) | 四档平均召回 |
|---|---:|---:|---:|---:|
| 随机 / 均匀随机四档 | 0.1122 (0.1203) | 0 | 0.4451 (0) | 0.2500 |
| 完美排序 / 分档上限 | 1.0000 (1.0000) | 1.0000 | 1.0000 (1.0000) | 1.0000 |
| 名次和直排（固定排序基线） | 0.1638 (0.1667) | 0.0581 | 0.4980 (0.0954) | — |
| **联合视觉头：事件内类别等权（现行 AP≥3 主锚）** | **0.1660** (0.1629) | **0.0605** | 0.4902 (0.0812) | 0.2900 |
| 迭代 3 冻结：`explain_away_clean_global`（脱窗单图） | 0.1644 (**0.1682**) | 0.0588 | 0.5148 (0.1256) | **0.3039** |
| 迭代 3 冻结：`explain_away_clean_prog_tourney10`（套赛制） | 0.1625 (0.1681) | 0.0566 | **0.5202 (0.1353)** | 0.2931 |

- **本阶段已确立的基石与边界（详见 [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §2.1 / §5.1.5–§5.1.8）**：
  1. **已验证可迁移基石**：物理透视坐标归零（`frame_roll`、`v_asym_lean`）+ 原生宽高比（`24×36`/`36×24`）+ 连续软原型积分（消切块抖动）+ 严格左右镜像不变低容量头 + 窄维主体焦点×像素 CV（`tech_no_tie`，高星合焦核心，不可从 `s3` 剔除）+ 100% 同段训练与嵌套内层互评 + 可微 `[-10,+10]` 渐进锦标赛去偏；迭代 4.1 增补散景/合焦边缘截断不变量（`slot_v2_bal`）根治浅景深盲区（单分支 `+17.3pt`）。
  2. **已封板天花板与混杂禁区**：冻结 `576px` DINOv3-S 软原型统计矩在 14 `train` 事件上已触及赛制 `AP≥3 ≈ 0.225–0.227` 天花板（禁继续堆叠同类统计列）；无参 `5×5` 跨帧瞬态动体图虽把 `golden` 推至 `0.644–0.652`，但因“冗余 `0★` 连拍紧聚团中心、跳出连拍团的 `3★` 好片变化更大”，禁无区分混入整场线性头。

## 下一步（2026-11-26 用户已拍板主攻路线 A，新会话直接在 `v2 train` 执行）

1. **主攻路线 A — 目标对齐的轻量骨干微调（突破冻结表征天花板）**：
   - **为什么合法重开**：历史 `m5_lora` 失败源于旧 `render518` 正方形失真、跨段 `derived`/全等平局噪声、无镜像不变、无像素 CV 对位与无渐进赛制去偏；五个旧前提现已全部纠正（[EXECUTION-LOG.md](EXECUTION-LOG.md) `2026-11-26` 交接条目）。
   - **最小证伪设计（仅 `v2 train` 三折留出，禁碰 `val/test`）**：冻结 DINOv3-S 前段，仅低秩微调最后 2–3 层（`r=4` 强正则 + 多种子均值），保持原生宽高比、严格左右镜像不变读出、对齐原图 CV/`tech_no_tie` 与 100% 同段去平局对比，嵌套接入 `ExplainAway` 渐进赛制头。
   - **过闸与转向判据**：预测留出同段 `1–3★ > 0.605`、`golden > 0.635` 且 **`Prog10 AP≥3 > 0.235`**（相对迭代 3 `0.2265` 的事件配对 95% CI `> 0`，过闸才准单次开 `val`）；若再次出现高拟合（`>0.85`）、留出跨零或跨种子相关 `<0.80`，则立判 14 事件下骨干微调触顶，立即转向**备选路线 B**（仅在 `cos≥0.97` 真近重簇内局部调用零参同机位物理+瞬态动体置换）与**路线 C**（导入 2026-05 后新拍摄批次扩充独立事件数）。

## 工程注意与等待用户项

- 环境：`../Tools/.venv-iqa`（带 `PYTHONUTF8=1`，GPU 4080 16GB）；`.py` 为 LF、`.md` 为 CRLF；单图基线复现须 `threadpool_limits(2)`。
- **等待用户项**：无阻塞项（路线 A 已拍板，新会话直接启动）。远期全局精品池/跨组题仍冻结。

## 产物与新会话起点

- 现成可复用底座：仓外 `D:/PhotoDB/dataset/native-foundation-v1-{train-20261125,val-20261126}`、`cv-display-plane-v3-train-20261125`、`cv-preview1024-display-plane-v3-val-20261126`，仓内 `train/out/iter1_tech_factor_20261125/packed_cv_train.npz`、`train/out/iter3_tournament_and_fusion_20261125/branch_cache.npz`、`train/out/iter4_decoupled_and_burst_20261126/stance_transient_train.npz`（全量索引见 [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §8）。`test`、HUMAN、冻结 reviews 与数据库未触碰。
- **明日新会话必读顺序**：本页 → [docs/HUMAN.md](docs/HUMAN.md) 全文 → [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) §3–§6 → [docs/METHODOLOGY.md](docs/METHODOLOGY.md) → [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §2.1/§5.1.5–§5.1.8/§6 → [docs/SUPERVISION.md](docs/SUPERVISION.md) §0.2 #35/#36 → [docs/analysis-story.md](docs/analysis-story.md) §20 → [EXECUTION-LOG.md](EXECUTION-LOG.md) `2026-11-26` 末条。
