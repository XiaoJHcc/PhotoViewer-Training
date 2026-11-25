# STATUS — 自动选片训练当前进度

> 最近更新：2026-11-25（路线再纠偏：叫停外借现成模型与手工凑规则，回归自训「原生画幅语义分区 + 原图像素物理通道」构图模型，并确立单图实力与 `[-10, +10]` 渐进锦标赛窗口解耦方案）。本文每会话末重写；数字真源 → [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §5，仪表盘为既有 val 快照。
> 用户亲笔真源 → [docs/HUMAN.md](docs/HUMAN.md)；目标 → [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) §3/§4；方法论 → [docs/METHODOLOGY.md](docs/METHODOLOGY.md)；证据与登记 → [EXECUTION-LOG.md](EXECUTION-LOG.md)。

## 距目标（≥3★ 选出与 0–3★ 准确打分）

只评 v2 val 四事件，旧星为代理真值；随机 AP 为有限样本解析期望；四档 = 0／1／2／≥3（4–5★ 并入 ≥3）。

| 方法（val） | AP≥3 | AP 缺口闭合 | 四档平均召回 |
|---|---:|---:|---:|
| 随机 / 均匀随机四档 | 0.1122 | 0 | 0.2500 |
| 完美排序 / 分档上限 | 1.0000 | 1.0000 | 1.0000 |
| 名次和直排（固定排序基线） | 0.1638 | 0.0581 | — |
| 联合视觉头：事件内类别等权 | 0.1660 | 0.0605 | 0.2900 |

- **当前状态**：本会话完成方向复盘与路线纠偏立项（[docs/SUPERVISION.md](docs/SUPERVISION.md) §0.2 #35/#36、[docs/analysis-story.md](docs/analysis-story.md) §20），未开 val/test。
- **核心认知对齐**：① 拒绝搬现成外部模型/裁剪库与写死无语义/物体规则，回归自训模型（融合跨事件不变语义角色分区、空间关系与原图 CV/倾角几何线像素级输入通道）；② 整场上下文以 [docs/HUMAN.md](docs/HUMAN.md) 的 `[-10, +10]` 渐进锦标赛为 L0 真源，训练中将单图内在实力与渐进锦标赛观测算子解耦，并用 `abs_pairs`、`m2`、`golden`、`is_retouched` 区分超越窗口漂移与审美偏离。

## 下一步（实测驱动三轮迭代，全程仅用 v2 train 14 事件三折 OOF）

> 具体网络细节不预设死板定式，每步先在 [EXECUTION-LOG.md](EXECUTION-LOG.md) 登记预测、对照与判死条件，凭 train OOF 实测决定模块去留；过闸前严禁触碰 val/test 与 golden 考卷（113 团）。

1. **迭代 1：原图像素物理底座对齐 + 监督按成因分层 + 技术因子 $s_{\text{tech}}$ 实测**
   - 用 `DatasetBuilder --dump-technical` 补齐 train 12894 张 `display-plane-v3` 原图 CV 网格 `[7,32,32]`，结合 `preview1024` 提取高分辨率直线倾角/平行度并与 `accel_export.csv` 对齐；
   - 将原星对拆分为像素全等连拍对（转一致性抑噪约束）、近重清晰/抖动/倾角淘汰对与纯净构图对比对，实测内容感知像素技术分支 $s_{\text{tech}}$ 的跨事件留出判别力。
2. **迭代 2：原生宽高比「语义角色分区 + 置换等变关系网络」$s_{\text{comp}}$ 实测消融**
   - 提取原生画幅 DINOv3 patch，逐步消融多尺度视觉分区（含边缘小闯入物节点）、窄维跨事件不变语义角色瓶颈与成对几何/虚实关系注意力；强制通过空间置换对照（Shuffle Control）、train/OOF 泛化差收敛及 `1–3★` 构图对 / `golden` 低星差 / 段内排序检验。
3. **迭代 3：渐进 `[-10, +10]` 锦标赛算子接入与整场 `AP≥3` + 四档分级闭环**
   - 对比纯全局单图分、固定局部滑窗与可微渐进 `[-10, +10]` 锦标赛算子在整场 `AP≥3`、四档平均召回、段间方差份额（目标压低现有基线的 27.4% 题材偏置）及跨窗口 `abs_pairs` 上的表现；全部过闸后再开启 val 验收。

## 工程注意

- 环境：GPU/视觉脚本统一用 `../Tools/.venv-iqa`（torch cu128 + torchvision + scipy + threadpoolctl + openai-clip + scikit-image）；复现单图基线须 `threadpool_limits(2)`。`--dump-technical` 并发建议 `8`（并发 16 偶发 libheif 争用）。
- 写文件：仓内 `.py` 为 LF、`.md` 文档为 CRLF；改 CRLF 文档用 Edit 工具，生成 `.py` 时显式 `newline="\n"`。

## 等待用户项

- 方向重议已完成（2026-11-25）；待确认后即可登记并执行迭代 1。
- 远期全局精品池/跨组题继续冻结；东莞时钟异常与 2025 批 sidecar 口径见 [data/BATCHES.md](data/BATCHES.md)。

## 产物与仓库状态

- 划分：`data/split-v2-20260924.json`（train 14 / val 4 / test 6）；基线特征 `train/out/recovery_work/corrected_features.npz`；既有基线 `train/out/rating_baseline_20261014_{event,balanced}/`。
- 仓外缓存：`D:/PhotoDB/dataset/preview1024-display-plane-v3-train-20261111`（train 保比 1024 预览，18GB）、`patches-display-plane-v3-dinov3s-20261111`（方形 518 patch，14.4GB）、`accel_export.csv`。
- HUMAN、冻结 reviews、数据库、原片、标签与 split 未写入。

## 新会话起点

按 AGENTS 阅读纪律：本页 → [docs/HUMAN.md](docs/HUMAN.md) 全文 → [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) §3–§6 → [docs/METHODOLOGY.md](docs/METHODOLOGY.md) → [docs/SUPERVISION.md](docs/SUPERVISION.md) §0.2 #28–#36 → [docs/analysis-story.md](docs/analysis-story.md) §20 → [EXECUTION-LOG.md](EXECUTION-LOG.md) `2026-11-25` 条目。
