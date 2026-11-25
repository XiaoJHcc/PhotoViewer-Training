# STATUS — 自动选片训练当前进度

> 最近更新：2026-11-25（回归自训构图路线后，在 `v2 train` 14 事件三折 OOF 上闭环跑完迭代 1 → 2A → 2B → 3；`val/test` 保持未开，待用户确认后冻结新候选评 `val`）。本文每会话末重写；数字真源 → [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §5，仪表盘为既有冻结 val 快照。
> 用户亲笔真源 → [docs/HUMAN.md](docs/HUMAN.md)；目标 → [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) §3/§4；方法论 → [docs/METHODOLOGY.md](docs/METHODOLOGY.md)；证据与登记 → [EXECUTION-LOG.md](EXECUTION-LOG.md)。

## 距目标（≥3★ 选出与 0–3★ 准确打分）

下表为既有冻结 `v2 val` 四事件基线快照（本轮迭代 1–3 严格守在 `train` 14 事件 OOF，尚未触碰 `val`；四档 = 0／1／2／≥3）。

| 方法（val 既有冻结快照） | AP≥3 | AP 缺口闭合 | 四档平均召回 |
|---|---:|---:|---:|
| 随机 / 均匀随机四档 | 0.1122 | 0 | 0.2500 |
| 完美排序 / 分档上限 | 1.0000 | 1.0000 | 1.0000 |
| 名次和直排（固定排序基线） | 0.1638 | 0.0581 | — |
| 联合视觉头：事件内类别等权 | 0.1660 | 0.0605 | 0.2900 |

- **本轮迭代 1–3 核心实测突破（仅 `v2 train` 14 事件三折 OOF，完整数字与置信区间 → [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §5.1.5–§5.1.6）**：
  1. **迭代 1（空间焦点×原图物理）**：全量对齐 `display-plane-v3` 原图 `[7,32,32]` CV、原生 `24×36`/`36×24` DINOv3-S 分块、竖拍朝向修正 `frame_roll` 与扣除建筑对称内倾的 LSD 直线几何；窄维角色焦点对位 CV 首次在跨事件 `golden` 大星差上显著胜空间打乱与全局统计，并证伪了用 `0v+` 单训独立技术头与无界平局压缩惩罚。
  2. **迭代 2A → 2B（自训构图模型跑通纯空间置换正检验）**：定量锁定 2A 离散 24 节点图失败的两大病根（近重切块阶跃抖动 + 5.2 万参数查表背题），改用无监督 `K=16` 通用原型连续软归属空间矩 + 对位 CV/直线姿态 + 左右镜像严格不变低容量打分器（`SoftSlotCompNet`），近重相关性达 `0.99`、跨种子相关 `0.95+`，在绑定 `(patch, CV)` 同步打乱的最严苛对照下首次在同段 `1–3★` 审美对与滑窗重构图对上统计显著胜出。
  3. **迭代 3（嵌套样本外融合 + 可微 `[-10,+10]` 渐进锦标赛双标尺验证）**：消除内层样本内选权膨胀并剔除有害的原始 384 维 `native_cls` 后，纯单图融合 `clean_self_fused` 与套可微三轮存活锦标赛训练的 `explain_away_clean` 在整场 `AP≥3`、`AP≥1`/`AP≥2`、四档召回、同段 `1–3★` 审美对及 `golden` 盲评上全面显著超越单图基线（`AP≥3` 缺口闭合率相对提升 `+23%` 至 `+30%`）；同时以数据证清同一模型下**套锦标赛算子更合原星与段覆盖均衡，脱窗单图分在破窗同屏 `abs_pairs`/`golden`/`1–3★` 上反超**。

## 下一步

1. **审阅与确认**：请用户审阅迭代 1–3 实测结论与双标尺机制（详见 [docs/analysis-story.md](docs/analysis-story.md) §20.3–§20.5 与 [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §5.1.6）。
2. **可选开启 `v2 val` 一次性检验**：若确认冻结当前最优自训架构（`clean_self_fused` 与 `explain_away_clean` 全局/渐进锦标赛双读出），则为 `val` 4 事件（5437 张）提取对齐原图 CV 与原生画幅底座，在参数 100% 冻结（全 `train` 14 事件拟合）下执行单次正式 `val` 评估并刷新顶部仪表盘。
3. **后续可深挖增量**：在已跑通的连续语义槽+镜像对称框架上，进一步引入显式局部小运动体（路人/车辆面部或肢体遮挡）细粒度特征或轻量端到端骨干高层微调。

## 工程注意

- 环境：统一用 `../Tools/.venv-iqa`（带 `PYTHONUTF8=1`）；单图基线复现须 `threadpool_limits(2)`。
- 写文件：`.py` 为 LF、`.md` 文档为 CRLF；改 CRLF 文档用 Edit 工具，生成 `.py` 显式 `newline="\n"`。

## 等待用户项

- 确认是否提交迭代 2–3 代码与文档，以及是否授权按冻结参数开启 `v2 val`（4 事件）评估。远期全局精品池/跨组题仍冻结。

## 产物与仓库状态

- 仓外底座：`D:/PhotoDB/dataset/cv-display-plane-v3-train-20261125`、`native-foundation-v1-train-20261125`、`partition-graphs-v1-train-20261125`；实验输出：`train/out/iter1_tech_factor_20261125/`、`iter2_partition_comp_20261125/`、`iter2b_soft_slot_comp_20261125/`、`iter3_tournament_and_fusion_20261125/`。
- HUMAN、冻结 reviews、数据库、原片、标签与 `val/test` 未写入。

## 新会话起点

按 AGENTS 阅读纪律：本页 → [docs/HUMAN.md](docs/HUMAN.md) 全文 → [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) §3–§6 → [docs/METHODOLOGY.md](docs/METHODOLOGY.md) → [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §5.1.5–§5.1.6/§6 → [docs/SUPERVISION.md](docs/SUPERVISION.md) §0.2 #35/#36 → [docs/analysis-story.md](docs/analysis-story.md) §20 → [EXECUTION-LOG.md](EXECUTION-LOG.md) `2026-11-25` 各条。
