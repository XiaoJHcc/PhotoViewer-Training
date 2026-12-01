# AGENTS.md — Training

> PhotoViewer 项目的 AI 训练独立子模块手册。跨模块联动（产品算法如何被训练消费、AI 特征如何入库）见主库[架构文档](../Design/architecture.md) §5.4；双仓独立 git 维护说明见 [README.md](README.md)。

## 模块职责

从产品仓库（`PhotoViewer/Core`）复用同一套解码、DINOv3 推理与像素级 CV 网格提取逻辑（C# `ProjectReference`，严禁分叉重写），构建仓外独立训练数据集与特征缓存，支撑个人旅游外拍选片模型的机理验证与自训迭代。

## 子目录与核心入口

| 路径 | 职责 |
|---|---|
| [DatasetBuilder/](DatasetBuilder/) | C# CLI（`net10.0-windows`）：清单扫描 → 指纹聚合（RAW/HIF/JPG 合一）→ 内嵌 XMP 星级与姿态读取 → DINO/CV 入库；`TechnicalExport.cs`（`--dump-technical`）按固定清单导出 `display-plane-v3` 原图 `[7,32,32]` CV 与保持宽高比 sRGB 预览侧缓存（带身份/哈希完成闸，不写库）。 |
| [audit/](audit/) | 数据审计、标注资产与统一评估协议：`data_audit.py`（分布审计与阈值校准）、`m2_offset_fit.py`（跨段盲评偏移拟合）、`m3_pair_gen.py` / `abs_pair_gen.py`（可比对生成与 v2 划分）、`evaluation_protocol.py` / `split_eval.py`（冻结输入哈希、完整事件 `AP/AUC`、四档混淆与预算纯度协议）、`within_scene_audit.py`（段内余弦分带误差拆解）、`event_learning_curve.py`（独立事件数学习曲线）、`plot_paper_v2_figures.py`（论文主叙事图表生成）。 |
| [train/](train/) | **现行正路径自训管线**：① 原生画幅底座缓存提取：`extract_native_foundation.py`（`24×36`/`36×24` DINOv3-S fp32 分块 + 竖拍折算 `frame_roll` + 对称去偏直线几何）、`extract_native_clip_mv.py`（保画幅多视野+补边镜像 CLIP-L/14）、`extract_native_siglip2.py`（原生 `384×576` 镜像 `SigLIP 2 So400M NaFlex`）；② 自训分支与赛制融合：`rating_baseline.py`（单图四档基线）、`iter1_tech_factor.py`（窄维语义焦点 × 对位原图 CV `tech_no_tie`）、`iter2b_soft_slot_comp.py` / `iter4_bokeh_deconfound.py`（`198` 维连续软原型 + 散景合焦边缘截断镜像网 `slot_v2_bal`）、`iter3_tournament_and_fusion.py` / `iter6a_oos_fusion.py`（外层折内嵌套互评 + 可微三轮 `[-10,+10]` 渐进锦标赛算子 `ExplainAway`）、`iter6b_native_clip.py` / `iter7_siglip2_naflex.py`（100% 同段光影分与双图文合流终版 `i7_hybrid_vl_segaes`）；③ 留出里程碑核验：`eval_iter3_val.py`（`v2 val` 单次冻结评测）。*早期探索与受控负向消融脚本保留在目录内供复现，细目见 [docs/archive/historical-trials.md](docs/archive/historical-trials.md)。* |
| [onnx/](onnx/) | DINOv3 双输出（CLS + patch）ONNX 导出与 PyTorch 一致性校验（cosine ≥ 0.999），改动须同步主库 `DinoModelResources.cs`。 |
| [probes/](probes/) / [notebooks/](notebooks/) | 早期特征可行性探针与 CV 网格标量设计归档，已定型不再迭代。 |
| [docs/](docs/) | 递进认知链规范与论文式叙事（阅读顺序与职责见下方文档地图）。 |
| [data/](data/) | [data/README.md](data/README.md)（SQLite schema 与仓外侧缓存契约）+ [data/BATCHES.md](data/BATCHES.md)（24 场入库批次台账）。 |

## 构建与常用运行入口

- **C# 构建与数据导出**：
  - 构建：`dotnet build Training.sln`（独立 sln，勿加入跨平台主 `PhotoViewer.sln`）。
  - 入库 / 姿态导出：`dotnet run --project DatasetBuilder -- --manifest <manifest.json> [--scan-only | --dump-accel <csv>]`（`ILCE-6100` `0x940F` 块全零无姿态角；旧批空 `event_label` 映射 `2024-2-12 雾天风光`）。
  - 原图 CV 与保比预览缓存：`dotnet run --project DatasetBuilder -- --dump-technical <sources.json> --output <缓存目录> --preview-long-edge 1024 --concurrency 8`（实测并发 16 偶发 `libheif "Unsupported codec"` 崩溃；当前像素解码标准为 `display-plane-v3`，严禁混用早期 `render518` 旧缓存）。
- **原生画幅特征底座提取**（PowerShell 统一使用 `$env:PYTHONUTF8=1; ../Tools/.venv-iqa/Scripts/python.exe`；Windows 下单进程 `--workers 0`、禁用 `open_memmap("w+")`，大数组须用 `NpyRowReader` 顺序按行读取，大临时缓存放 `C:\Temp` 用毕即删）：
  - `train/extract_native_foundation.py --out D:/PhotoDB/dataset/native-foundation-v1-train-20261125`
  - `train/extract_native_clip_mv.py --out D:/PhotoDB/dataset/native-clip-vitl14-v1-train-20261127`
  - `train/extract_native_siglip2.py --out D:/PhotoDB/dataset/native-siglip2-so400m-v1-train-20261128`
- **主线模型复现与评估**（协议版本 `photo-rating-v2-20261014`，事件划分 `data/split-v2-20260924.json`）：
  - 单图四档基线：`../Tools/.venv/Scripts/python.exe train/rating_baseline.py --weighting event_class --out train/out/<目录>`（须保持 `threadpool_limits(2)` 确保 L-BFGS 逐位可复现）。
  - 自训分支与双图文合流终版（IQA 环境）：依次或复用分支缓存运行 `train/iter1_tech_factor.py` → `train/iter4_bokeh_deconfound.py` → `train/iter6b_native_clip.py` → `train/iter7_siglip2_naflex.py --out train/out/iter7_siglip2_naflex_20261128`（融合头保持 `allow_tf32=False`；未过预登记升级硬闸严禁开启 `v2 val`，`v2 test` 全程封存）。

## 对产品的契约

- **单向依赖，产品是唯一算法真源**：`PhotoViewer/Core` 是解码、色彩、DINO 与 CV 网格的唯一实现真源；训练侧不得分叉复刻，也不得为训练目的反向要求改变产品可见 UI 行为。
- **星级读取铁律**：只读指纹组实际代表文件（`HIF > JPG > RAW`）自身内嵌 XMP（复用 `XmpRatingReader.ReadDirectories`），不读同名 sidecar 或伴侣文件；冲突、缺失、`Invalid`、`Rejected` 与 `0★` 均不写入原始 `rating`，`0★` 仅按已确认全评批次语义回填（见 [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) §2）。
- **仓库卫生**：原始照片、SQLite 库与大体积特征缓存全部位于仓外 `D:\PhotoDB`；仓内 `*/out/` 为覆盖式输出不入库；`.py` 统一 LF 行尾，`.md` 统一 CRLF 行尾。

## 文档地图与分级阅读纪律

> **上下文去噪原则**：日常开发与新会话只读**活跃主路径文档**，不加载历史归档文档，以免过往试错杂音污染决策与挤占上下文。
> 1. **每会话开工必读**：本文件 → [STATUS.md](STATUS.md)（顶栏仪表盘与真实可用性定位）→ [docs/HUMAN.md](docs/HUMAN.md)（全量重读）→ [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md)。
> 2. **设计新实验或调整监督前必读**：[docs/METHODOLOGY.md](docs/METHODOLOGY.md) → [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md)（实测数据规律、7 条已验证设计准则与 12 条结构边界防线）→ [docs/SUPERVISION.md](docs/SUPERVISION.md)。

| 层级 | 文档 | 职责边界 | 更新时机 |
|---|---|---|---|
| 状态 | [STATUS.md](STATUS.md) | 当前位置、候选成绩与可用性仪表盘、待定方向 | 每会话末原地重写 |
| 真源 | [docs/HUMAN.md](docs/HUMAN.md) | 用户亲笔撰写的核心宗旨、拍摄与标星机理（最高真源） | 仅用户本人修改 |
| 规范 | [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) | 需求锚点、数据语义规则、成功判据与工程约束 | 用户裁定变化时 |
| 方法 | [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | 三条参照线、正交误差拆解、先验→假说→最小证伪规程 | 研究方法更新时 |
| 资产 | [docs/SUPERVISION.md](docs/SUPERVISION.md) | 标注生成落地规则、核心先验总表、各标注/评测集清册 | 新先验或标注资产变动时 |
| 结论 | [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) | 实测数据性质、正路径设计准则、权威成绩/可用性与边界防线 | 新结论确立时 |
| 叙事 | [docs/analysis-story-v2.md](docs/analysis-story-v2.md) | **现行人读主叙事**（类论文风格：从机理推导、自训架构到可用性与瓶颈解剖） | 阶段性里程碑收官时 |
| 规范 | [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md) | 文档分层、唯一真源、归档与口径纪律 | 文档制度调整时 |
| 契约 | [data/README.md](data/README.md) / [data/BATCHES.md](data/BATCHES.md) | 数据集库与侧缓存 schema 契约 / 入库批次台账 | schema 或入库批次变化时 |
| 底账 | [EXECUTION-LOG.md](EXECUTION-LOG.md) | 实验证据链底账（append-only，保留完整命令与原始记录） | 每次实验后追加 |
| **归档** | [docs/archive/historical-trials.md](docs/archive/historical-trials.md) | **默认不读**：早期坏输入探针、池化/外部教材弯路、全量墓碑细账 | 淘汰支线沉降归档时 |
| **归档** | [docs/analysis-story.md](docs/analysis-story.md) / [docs/reviews/](docs/reviews/) / [plans/](plans/) | **默认不读**：第一卷早期探索编年史、阶段审查快照与早期计划档案 | 已冻结，不再更新 |
