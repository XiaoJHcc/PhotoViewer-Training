# STATUS — 自动选片训练当前进度

> 最近更新：2026-11-25（完成路线再纠偏立项 + 迭代 1 全量 `train` 原图物理/原生画幅底座对齐与实测归因；进入迭代 2 统一区域关系构图网络攻坚）。本文每会话末重写；数字真源 → [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §5，仪表盘为既有 val 快照。
> 用户亲笔真源 → [docs/HUMAN.md](docs/HUMAN.md)；目标 → [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) §3/§4；方法论 → [docs/METHODOLOGY.md](docs/METHODOLOGY.md)；证据与登记 → [EXECUTION-LOG.md](EXECUTION-LOG.md)。

## 距目标（≥3★ 选出与 0–3★ 准确打分）

只评 v2 val 四事件，旧星为代理真值；随机 AP 为有限样本解析期望；四档 = 0／1／2／≥3（4–5★ 并入 ≥3）。

| 方法（val） | AP≥3 | AP 缺口闭合 | 四档平均召回 |
|---|---:|---:|---:|
| 随机 / 均匀随机四档 | 0.1122 | 0 | 0.2500 |
| 完美排序 / 分档上限 | 1.0000 | 1.0000 | 1.0000 |
| 名次和直排（固定排序基线） | 0.1638 | 0.0581 | — |
| 联合视觉头：事件内类别等权 | 0.1660 | 0.0605 | 0.2900 |

- **迭代 1 核心收获（仅评 train OOF，未开 val/test，详见 [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §5.1.5）**：
  1. **全量物理与原生画幅底座已就绪**：`train` 12894 张 `display-plane-v3` 原图 `[7,32,32]` CV 网格、原生宽高比 `24×36`/`36×24` DINOv3-S patch、竖拍朝向修正 `frame_roll` 及扣除对称内倾的 LSD 直线几何全部落盘并通过哈希闸。
  2. **首次跑通跨事件空间置换正检验**：`tech_no_tie`（窄维语义角色焦点 × 对齐原图 CV）在 `golden` 星差≥3 达 `0.6277`，显著胜 CV 位置打乱对照 `+0.1331 [+0.0135,+0.2358]`、胜无空间全局统计 `+0.1912 [+0.0278,+0.3878]`；全体 `golden` 达 `0.6151`（高于单图基线 `0.5916` 与 FGAesQ `0.5705`），门控融合使整场 `AP≥3` 小幅显著正增。
  3. **实测驱动的结构剪枝**：盘点证实幸存库 `cos≥0.95` 的 `0★ vs ≥1★` 中真清糊差仅 `0.3%`、抖动差 `8.2%`（`cos≥0.98` 中 `34.4%` 为物理全等随机平局），大头已是清晰片间的构图/瞬间取舍——故**砍掉独立单训技术头**与**压缩方差的无界平局惩罚**，将验证有效的“对齐区域像素 CV + 纯净倾角/抖动几何”直接装入迭代 2 统一构图关系网络联训。

## 下一步（迭代 2 → 迭代 3，全程仅用 v2 train 14 事件三折 OOF）

1. **迭代 2（当前主攻）：原生画幅「多尺度语义角色分区 + 像素物理融合 + 置换等变关系网络」自训与消融**
   - 直接复用 `native-foundation-v1-train-20261125` 与打包好的原图 CV，将每图切分为主区域 + 边缘/局部高反差小连通岛（保留闯入路人/车辆/杂枝），节点挂载跨事件不变语义角色瓶颈、真实几何属性（面积/长宽比坐标/贴边截断率）与区域原图 CV，经成对空间/虚实关系注意力打分；
   - 过滤掉 `34.4%` 物理全等连拍平局，在全档位构图/瞬间与同段排序监督上跑三折消融，硬卡空间置换对照显著掉点、train/OOF 泛化差收敛及 `1–3★` 构图对 / `golden` 低星差 / 段内跨镜头排序提升。
2. **迭代 3：可微渐进 `[-10, +10]` 锦标赛观测算子与四档分级闭环**
   - 将单图内在分接入渐进 `[-10, +10]` 锦标赛算子与跨场 `abs_pairs` 直连监督，对照纯全局单图分 vs 渐进锦标赛在 `AP≥3`、四档平均召回、段间方差份额与 `abs_pairs` 同屏基准上的表现，全部达标后再开启 val。

## 工程注意

- 环境：统一用 `../Tools/.venv-iqa`（带 `PYTHONUTF8=1`）；单图基线复现须 `threadpool_limits(2)`。
- 写文件：`.py` 为 LF、`.md` 文档为 CRLF；改 CRLF 文档用 Edit 工具，生成 `.py` 显式 `newline="\n"`。

## 等待用户项

- 无阻塞项；可按预登记直接推进迭代 2。远期全局精品池/跨组题仍冻结。

## 产物与仓库状态

- 仓外新底座：`D:/PhotoDB/dataset/cv-display-plane-v3-train-20261125`（train 原图 CV）、`D:/PhotoDB/dataset/native-foundation-v1-train-20261125`（原生画幅 DINOv3-S patch + 修正姿态 + LSD 直线几何）；迭代 1 输出 `train/out/iter1_tech_factor_20261125/`。
- HUMAN、冻结 reviews、数据库、原片、标签与 split 未写入。

## 新会话起点

按 AGENTS 阅读纪律：本页 → [docs/HUMAN.md](docs/HUMAN.md) 全文 → [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) §3–§6 → [docs/METHODOLOGY.md](docs/METHODOLOGY.md) → [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §5.1.5/§6 → [docs/SUPERVISION.md](docs/SUPERVISION.md) §0.2 #35/#36 → [docs/analysis-story.md](docs/analysis-story.md) §20 → [EXECUTION-LOG.md](EXECUTION-LOG.md) `2026-11-25` 各条。
