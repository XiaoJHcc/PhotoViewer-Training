# AGENTS.md — Training

> 训练模块内手册，该模块为 PhotoViewer 查看器项目的子模块。跨模块联动(产品算法如何被训练消费、AI 特征如何入库)见主库[架构文档](../Design/architecture.md) §5.4；仓库简介与双仓维护注意见 [README.md](README.md)。

## 模块职责

AI 训练一等模块:从产品仓库(`PhotoViewer/Core`)提取 DINOv3 特征 + CV 网格数据,填充独立训练数据集库,支撑照片排序模型的可行性探针与训练迭代。与产品共用一套提取算法(C# `ProjectReference`);本仓已拆分为独立 git 仓库,嵌套在主库工作区 `PhotoViewer/Training/` 下(双仓维护注意见 [README.md](README.md))。

## 子目录索引

| 目录 | 职责 |
|---|---|
| [DatasetBuilder/](DatasetBuilder/) | C# CLI:清单驱动扫描训练用照片文件夹 → 指纹聚合(RAW/HEIF/JPG 合一)→ EXIF/rating → DINO(原片 CLS + 增强 CLS + patch)→ CV grid → 写入独立数据集库 + 覆盖率报告。深度 `ProjectReference` 共享项目 `PhotoViewer/PhotoViewer.csproj`,提取算法与产品共演进,不允许分叉实现。 |
| [probes/](probes/) | Python 特征可行性探针:`feature_probe.py`(线性探针 + t-SNE,判断 backbone/增强/多视图是否够分)、`spatial_probe.py`(空间感知头判别,复用 `feature_probe` 的配对/split 逻辑)、`abs_probe.py`(§1.5 绝对性探针:abs_set 重标星级 × CLS,事件级留出 LOEO 主口径,复用 `feature_probe` 助手)。`out/` 是每次运行的覆盖式输出(不入库)。 |
| [audit/](audit/) | 数据审计与标注集构建:`data_audit.py`(M1 §1.4 分布审计+阈值校准)、`cluster_mine.py`(相似团挖掘+代表资格审计,M2 代表池地基)、`abs_set_sampler.py`/`abs_pair_sampler.py`(§1.5 重标集)、`m2_pool_builder.py`(M2 标注池生成)、`m2_offset_fit.py`(M2 排序制校准拟合+GATE,支持 --exclude-events 锚点反泄漏)、`m3_pair_gen.py`(M3 训练对生成+split)、`split_inventory.py`(事件覆盖盘点与图片概览)、`evaluation_protocol.py` + `protocol_eval.py`(冻结输入/哈希/严格覆盖/固定预算回归；预算支持局部代表分数与全局排序分数分离)、`golden_exam_eval.py`/`tops_exam_eval.py`(统一协议入口)、`band_hybrid.py`(组内上下文混合入口)、`global_pool_sampler.py`/`global_pool_readback.py`/`global_pair_task.py`(全局精品试点池、读回和跨组直接比较)、`gap_audit.py`(距目标差距审计:随机/结构上限/目标三线并排 + 逐门槛 AUC + 雷同阈值曲线 + 拍摄序位统计,探索方向前先跑一次)。`out/` 覆盖式输出(不入库)。 |
| [onnx/](onnx/) | DINOv3 模型导出/校验:`export_dinov3_onnx.py` 从 HuggingFace/ModelScope 权重导出双输出(CLS + patch)ONNX;`verify_onnx_parity.py` 校验 PyTorch vs ONNX 一致性(cosine ≥ 0.999)。改动需同步 `PhotoViewer/Core/AI/DinoModelResources.cs`。 |
| [notebooks/](notebooks/) | `cv_grid_design.ipynb` —— CV 网格设计 PoC(numpy 全量标量验证),已定型归档,不再迭代。 |
| [train/](train/) | 模型训练脚本:`m4_baseline.py`(基线)、`m5_lora.py`(LoRA,含 cvfuse 分块融合头)、`m6_adapt_sim.py`、`m7_extprobe.py`(外部探针)、`m8_ensemble.py`(系综)、`render_cache.py`；`supervision_data.py`/`supervision_ablation.py`(按来源隔离、均衡曝光、事件留出监督对照)、`cache_visual_features.py`(带身份/哈希的可续跑 DINO+CLIP 特征缓存)、`personal_visual_ranker.py`(训练事件三折、来源均衡的个性化视觉排序器)。`out/` 覆盖式输出(不入库)。 |
| [docs/](docs/) | 知识与叙事文档(三章按递进认知链划分,见 [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md) §0):[HUMAN.md](docs/HUMAN.md)(用户亲笔真源,一切冲突以它为准)、[DOCUMENTATION.md](docs/DOCUMENTATION.md)(文档规范)、[METHODOLOGY.md](docs/METHODOLOGY.md)(方法论:三条参照线/先验→假说循环/结论重开条件,探索新方向前必读)、[REQUIREMENTS.md](docs/REQUIREMENTS.md)(链第一环:需求锚点真源)、[SUPERVISION.md](docs/SUPERVISION.md)(链第二/三环:习惯+先验登记+标注资产全录)、[KNOWLEDGE.md](docs/KNOWLEDGE.md)(链第四/五环:实测结论+数据特征+负知识墓碑表+可用信息总账)、[analysis-story.md](docs/analysis-story.md)(人读论文式叙事)、[reviews/](docs/reviews/)(阶段审查归档,写入即冻结)。 |
| [plans/](plans/) | 三期计划文档(历史档案,已冻结):plan-3-0 宪法 + plan-3-1(M1 详案)+ plan-3-2/3-3/3-4 契约册,彼此用文件名相对链接;**现行需求真源已移交 [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md)**。一/二期基建历史与 copilot 原始讨论已归还主仓 [../Plans/](../Plans/)(考古专用;已否定方向收编在 plan-3-0 §3 附录),现行基建状态以主库[架构文档](../Design/architecture.md) §5.4 为准。 |
| [data/](data/) | 数据契约文档([data/README.md](data/README.md)):数据集库 schema、与产品 `photos.db` 的对齐关系、`dataset_meta` 版本化约定;入库批次台账([data/BATCHES.md](data/BATCHES.md)):批次源/题材/分组规则/特殊情况,每入库一批更新。数据本体在仓外 `D:\PhotoDB`。 |
| [EXECUTION-LOG.md](EXECUTION-LOG.md) | 证据链台账(append-only):每次实验的数据/前提/命令/结果/解读/下一步,允许事无巨细,跨会话防遗忘;`probes/out/` 每次覆盖写,靠本台账留档历史结论。 |
| [train/rating_baseline.py](train/rating_baseline.py) | 修复特征上的 0／1／2／≥3 分类基线：事件三折选正则；支持事件等权与事件内类别等权损失；参数冻结后只评 val，历史名次和仅作校准对照，不参与视觉模型选择。 |
| [DatasetBuilder/TechnicalExport.cs](DatasetBuilder/TechnicalExport.cs) | `--dump-technical`：固定 Fingerprint/Path 清单驱动，复用修复 PhotoDecode 与产品 CV/DINO 算法，导出独立 CV/可选 patch/渲染/保持宽高比 sRGB 预览侧缓存；身份/原片/输出哈希与完成闸保护续跑，不写数据集库。 |
| [audit/technical_input_audit.py](audit/technical_input_audit.py) | 训练事件样本的修复渲染/CLS 输入闸、旧 CV/patch 差异和空间采样坐标审计；只读 DB 与原片，输出审计记录。 |
| [audit/within_scene_audit.py](audit/within_scene_audit.py) | 同场景差异定位：复现类别均衡单图头 train OOF，把剩余差距拆到段间/段内相似组（理想重排上界、余弦分带准确率、0★ 近重兄弟）；只读，诊断不作验收。 |
| [train/cache_patch_tokens.py](train/cache_patch_tokens.py) | 从修复 518 渲染提取冻结 DINOv3 patch 网格（fp32 前向、fp16 落盘，train+val，不提 test）；启动前对产品 ONNX 样本逐 token 一致性闸，逐图渲染哈希对修复特征清单核验，可续跑。 |
| [train/scene_comparator.py](train/scene_comparator.py) | 同场景空间比较器登记实验（patch/CLS/置换三臂 × 三折 × 三种子 → 闸门自动判定 → 邻居融合 → 可选 val）；已按登记判死，保留为复现入口，不是候选。 |
| [audit/golden_label_check.py](audit/golden_label_check.py) | 标签还是表征：golden 盲评团内对上比较冻结模型对盲评星/原星两种真值的准确率与原星可重复性；只读 train 事件。 |
| [audit/event_learning_curve.py](audit/event_learning_curve.py) | 独立事件数学习曲线：留一事件、k 个其它事件拟合单图头，看整场 AP 与团内准确率是否随事件数上升。 |
| [audit/within_event_transfer.py](audit/within_event_transfer.py) | 团内取舍是否事件特异：同事件按段分两半学成对方向/互评，对照跨事件模型。 |
| [train/zero_shot_iqa.py](train/zero_shot_iqa.py) / [train/zero_shot_eval.py](train/zero_shot_eval.py) | 外部预训练美学/画质模型（pyiqa 官方权重）在保持宽高比预览上零样本打分，并按登记闸判读团内/golden/整场 AP；过闸才融合与评 val（已判未过闸）。 |
| [train/layout_probe.py](train/layout_probe.py) | 内容无关布局描述：只由单图 patch 两两相似度与网格位置算 52 个构图量（对特征空间旋转不变），线性成对读法按三折留出判读团内/golden，对照位置置换、等维内容摘要、单图头与融合；Stage B 倾斜单图四档看整场 AP；`--control random|truth` 只验证管线。 |
| [train/layout_map_probe.py](train/layout_map_probe.py) | 同一前提的学习式读法：每图 5 通道关系图（显著度、逐图前三主成分投影、相邻边界强度）+ 坐标交给约 1.3 万参数的逐图打分卷积网，三种子、三折留出，闸门与对照沿用 `layout_probe.py`。 |
| [train/fgaesq_score.py](train/fgaesq_score.py) / [train/fgaesq_pair_eval.py](train/fgaesq_pair_eval.py) | FGAesQ（相似序列细粒度美学）零样本：只导入仓外官方推理代码，逐图模式按指纹定种子多次抽样取均值写 `scores.npz`（交 `zero_shot_eval.py`）；成对差分模式在被评对上逐对前向，并统一报团内/1–3★/余弦分带/golden 星差与相对单图头的配对差（已判弱信号、无增量）。 |
| [train/crop_composition.py](train/crop_composition.py) | 自建构图评价器：FGAesthetics 裁剪子集人工取景偏好训练（保持宽高比 + 细节均衡输入的冻结 DINOv3-S 关系图/内容投影 + 小卷积，成对 logit 加 β·log 面积比吸收外延），裁剪 test 正对照后零样本迁移到本库 train 事件，含焦段分组诊断（已判死）。 |
| [train/framing_perturbation.py](train/framing_perturbation.py) | 用户照片的尺度不变取景扰动自监督：≥2★（对照：不看星）锚点生成同裁剪比例的轻/平移/倾斜视图，复用 `crop_composition.py` 的描述、评价器与诊断，事件三折训练后在留出事件做正对照与零样本迁移（已判死）。 |
| [train/extract_native_foundation.py](train/extract_native_foundation.py) | 原生宽高比（长边 576，16 整数倍，如 `24×36`/`36×24`）DINOv3-S fp32 分块提取 + 竖拍朝向修正姿态（`frame_roll`）+ OpenCV LSD 长直线水平/垂直对称透视几何缓存构建（迭代 1–3 共用）。 |
| [train/iter1_tech_factor.py](train/iter1_tech_factor.py) | 迭代 1：`display-plane-v3` 原图 CV `[7,32,32]` 刚体运动/逐格锐度复现、同段相似对物理成因分层审计，以及窄维语义焦点 × 对齐 CV 四臂三折留出验证（证实空间语义对位显著胜置换与全局统计，同时证伪用 `0v+` 单训独立技术头与无界平局惩罚）。 |
| [train/build_partition_graphs.py](train/build_partition_graphs.py) / [train/iter2_partition_comp.py](train/iter2_partition_comp.py) | 迭代 2A：原生网格局部反差小岛 + SLIC 24 节点分区图构建与 5.2 万参数边偏置关系图网五臂三折消融（证实 100% 同段训练压降段间方差与跨场大差异协同，同时定量证伪离散切块近重抖动与高维查表背题）。 |
| [train/iter2b_soft_slot_comp.py](train/iter2b_soft_slot_comp.py) | 迭代 2B：无监督 `K=16` 通用视觉原型上的连续软归属空间构图矩 + 对位区域 CV/姿态直线几何 + 左右镜像严格不变低容量打分器（`~3.2k` 残差网 / `188` 维线性头），五臂三折留出首次通过纯空间构图置换正检验。 |
| [train/iter3_tournament_and_fusion.py](train/iter3_tournament_and_fusion.py) | 迭代 3：外层三折内嵌套两半事件互评（消除样本内选权膨胀）融合自训构图+物理通道，联立可微三轮 `[-10,+10]` 累积存活渐进锦标赛观测算子（`ProgTourney10` / `ExplainAway`），在原事件星级标尺与三把破窗同屏/盲评标尺上做 2×2 受控归因（支持 `--branch-cache` 秒级复跑）。 |
| [train/eval_iter3_val.py](train/eval_iter3_val.py) | 迭代 3 冻结参数在 `v2 val` 四事件（5437 张）上的单次正式里程碑核验入口：启动前强校验 `baseline_joint` 复现闸，全参数 100% 由 14 个 `train` 事件决定，按 `photo-rating-v2-20261014` 输出全套排序/四档/预算与单分支诊断，严禁触碰 `test`。 |
| [train/iter4_decoupled_and_burst.py](train/iter4_decoupled_and_burst.py) / [train/iter4_bokeh_deconfound.py](train/iter4_bokeh_deconfound.py) | 迭代 4 / 4.1：仅 `v2 train` 14 事件嵌套互评下的 `198` 维散景/合焦边缘截断 3 题材软门控构图网（`slot_v2_bal` / `slot_aes`）、无序同段 `5×5` 容差跨帧瞬态动体图（`Transient Change-Map`）与序贯延续比软铰链否决受控消融（根治浅景深特写盲区 `+17.3pt`、推高 `golden` 至 `0.644–0.652`，并定量封板冻结软槽统计表示的整场 `AP≥3` 天花板）。 |
| [train/iter4_2_burst_tiebreak.py](train/iter4_2_burst_tiebreak.py) | 迭代 4.2：同事件同段同原生网格 `cos≥0.96/0.97/0.98` 真固定机位近重簇内的保簇分布置换（`burst_perm`）与零均值累计 logit 残差（`burst_zeromean`）嵌套样本外检验（消除跨团折损但无净泛化增益，已判死封存）。 |
| [train/extract_native_mid_cache.py](train/extract_native_mid_cache.py) / [train/iter5_backbone_lora.py](train/iter5_backbone_lora.py) | 迭代 5：原生画幅 `576px` 双镜像冻结前段（`embeddings+layer[0..8]`）模长分离高保真缓存（逐 token 余弦 `0.9999998`）+ 最后 3 层 `r=4` 镜像对位骨干微调三折嵌套互评（证实零景点泄漏下 14 事件微调仍无超冻结增益且伤 `golden`，已判死封存）。 |
| [train/iter6a_oos_fusion.py](train/iter6a_oos_fusion.py) | 迭代 6A：对等样本外 `ExplainAway` 融合修正四臂三折互评（证伪将 `joint` 预压为 3 维样本外 logit，确立保留高维 `j_scaled` 配低维轻衰减 `decoupled_wd` 的融合机制）。 |
| [train/extract_native_clip_mv.py](train/extract_native_clip_mv.py) / [train/iter6b_native_clip.py](train/iter6b_native_clip.py) | 迭代 6B：保画幅三视野+等比补边镜像对称 `CLIP-L/14` 特征缓存构建与 100% 同段光影氛围分支 `clip_seg_aes` 三折互评（`Golden` 盲评显著 `+6.46pt`）。 |
| [train/extract_native_vitl_foundation.py](train/extract_native_vitl_foundation.py) / [train/iter6c_vitl_soft_slot.py](train/iter6c_vitl_soft_slot.py) | 迭代 6C：单进程非映射流式 `300M` `DINOv3-L/16` 原生分块提取与 `198` 维软槽+空间焦点物理网三折互评（空间置换正检验失败，证伪深骨干末层同质化分块用于软槽构图）。 |
| [train/iter6d_lpft_lora.py](train/iter6d_lpft_lora.py) | 迭代 6D：先足额训满并冻结 `873` 参数景深软槽头、再短步微调 `DINOv3-S` 最后两层 `r=4` LoRA 的纯净两阶段 LP-FT 终裁（消除特征扭曲但净增益严格为零，彻底封存 14 事件骨干微调）。 |
| [train/iter6_combined_audit.py](train/iter6_combined_audit.py) | 迭代 6 收官审计：消费已存样本外分支缓存做零重训正交组合三折互评与预登记 `0.235` 开 `val` 闸门自动核验（确立 `c1_origjoint_segaes` 为迭代 6 最优正交组合）。 |
| [train/extract_native_siglip2.py](train/extract_native_siglip2.py) / [train/iter7_siglip2_naflex.py](train/iter7_siglip2_naflex.py) | 迭代 7：原生保画幅双分辨率镜像对称 `SigLIP 2 So400M NaFlex`（`256` / `864` 格 `384×576`）提取与双图文底座合流三折嵌套互评（全面提振五个余弦分带并确立 `i7_hybrid_vl_segaes` 为 14 事件阶段终版架构）。 |
| [STATUS.md](STATUS.md) | 当前状态真源(每次会话末重写,不追加):当前位置 / 候选数字 / 下一步 / 等待用户项 / 已冻结参数。开工先读。 |

## 构建 / 运行入口

- **技术侧缓存**：`dotnet run --project DatasetBuilder -- --dump-technical <sources.json> --output <缓存目录> --concurrency 4 [--renders] [--patches --model-file <onnx>] [--preview-long-edge N] [--no-cv]`。JSON 为 `[{"Fingerprint":"...","Path":"..."}]`；输出在仓外，身份固定、版本漂移必须换目录。无 UI dispatcher、不写库；patch 提取后显式释放 ONNX 会话。
- **原生画幅与原图物理底座（迭代 1–3）**：先用 `--dump-technical`（`--concurrency 8`）导出 `D:/PhotoDB/dataset/cv-display-plane-v3-train-20261125`，再在 IQA 环境跑 `PYTHONUTF8=1 ../Tools/.venv-iqa/Scripts/python.exe train/extract_native_foundation.py --workers 6 --batch 48 --out D:/PhotoDB/dataset/native-foundation-v1-train-20261125`（约 9 分钟，8.6GB fp16）→ `train/iter1_tech_factor.py --out train/out/iter1_tech_factor_20261125` → `train/iter2b_soft_slot_comp.py --out train/out/iter2b_soft_slot_comp_20261125`（约 2.3 分钟）→ `train/iter3_tournament_and_fusion.py --out train/out/iter3_tournament_and_fusion_20261125 [--branch-cache .../branch_cache.npz]`（首跑约 11 分钟，带缓存复跑 <10 秒）。
- **技术输入核验**：`../Tools/.venv/Scripts/python.exe audit/technical_input_audit.py --cache ... --sources ... --out ...` 要求缓存包含 patch/PNG，检验共享渲染、CLS、旧 CV/patch 差异与采样几何；完整 schema/身份契约 → data/README。
- **修复 patch 网格缓存**：`PYTHONUTF8=1 ../Tools/.venv-iqa/Scripts/python.exe train/cache_patch_tokens.py --model-dir <ModelScope dinov3-vits16 目录> --output D:/PhotoDB/dataset/patches-display-plane-v3-dinov3s-<日期>`（IQA 环境已带 threadpoolctl 并复用 GPU torch；GPU 环境缺 threadpoolctl）。必须 fp32 前向：bf16 autocast 与产品 ONNX 逐 token 最低 cos 0.98，过不了闸。现有 train+val 缓存与布局 → data/README。
- **同场景定位/比较器复现**：`audit/within_scene_audit.py --out audit/out/<目录>`（主 venv）；`train/scene_comparator.py --patches <patch 缓存> --out train/out/<目录> [--open-val] [--steps N]`（IQA 环境，常驻显存约 9GB）。单图基线复现依赖 `threadpool_limits(2)`，BLAS 线程数不同会让 L-BFGS 舍入偏离正式臂而被复现闸拦下。
- **布局描述探针**：`PYTHONUTF8=1 ../Tools/.venv-iqa/Scripts/python.exe train/layout_probe.py --patches <patch 缓存> --out train/out/<目录> [--descriptors <既有 descriptors.npz>] [--control random|truth] [--open-val]`。首跑校验 14GB 缓存哈希并逐图提取描述（写 `descriptors.npz`），之后用 `--descriptors` 复用；val 只在两道闸均过且显式授权时提取与评价。`train/layout_map_probe.py` 参数相同（复用开关为 `--maps <maps.npz>`）。
- **零样本外部模型**：先 `dotnet run --project DatasetBuilder -- --dump-technical <sources.json> --output D:/PhotoDB/dataset/preview1024-... --preview-long-edge 1024 --no-cv --concurrency 8`（并发 16 实测偶发 libheif “Unsupported codec”，8 稳定），再 IQA 环境 `train/zero_shot_iqa.py --previews <目录> --out <目录>` 与 `train/zero_shot_eval.py --scores <scores.npz> --out <目录>`；`audit/golden_label_check.py`、`audit/event_learning_curve.py`、`audit/within_event_transfer.py` 均只读 train 事件。
- **构图/细粒度外部资源**：仓外 `D:/PhotoDB/dataset/models/FG-IAA`（官方代码，不改）+ `models/fgaesq/FGAesQ.pt`，`D:/PhotoDB/dataset/external/FGAesthetics`（裁剪子集与标签）；IQA 环境自带 `openai-clip`/`scikit-image`，无需另装。`PYTHONUTF8=1 ../Tools/.venv-iqa/Scripts/python.exe train/fgaesq_score.py --previews <预览目录> --out <目录>/single` → `train/fgaesq_pair_eval.py --single <目录>/single --previews ... --out <目录>/pairs`（成对 3 万对约 25 分钟，CPU SSIM 为瓶颈）；`train/crop_composition.py --previews ... --out <目录>`（约 18 分钟，描述缓存可续跑）；`train/framing_perturbation.py --previews ... --out <目录>`（约 25 分钟，视图前向 3.5 万次）。CLIP 底座首次需 curl 下到 `~/.cache/clip`（Python 直连 SSL 失败），GitHub 克隆用 `git -c http.sslBackend=schannel`。

- **四档基线**：`../Tools/.venv/Scripts/python.exe train/rating_baseline.py --weighting event|event_class --out train/out/<本次目录>`（二选一，默认 event）。消费带身份哈希的 `corrected_features.npz`，训练事件三折拟合 0／1／2／≥3 分类头；固定参数后只评 val，不评 test。使用统一协议的完整事件 AP、各边界 AUC、四档混淆矩阵与预算精度/召回；类别均衡头输出不宣称真实频率校准。时间窗是可验证的方法，目标边界以 REQUIREMENTS §3/§4 为准。
- **评估版本**：当期输出 `photo-rating-v2-20261014`；`budget_metrics` 默认完整事件直排/≥3★，不筛团顶。历史冻结输入仍是 `culling-evaluation-v1`，`protocol_eval.py` 另报 `legacy_cluster_budget_proxy` 供历史回归；旧输出与新指标不得混读。`personal_visual_ranker.py` 的参数选择改为训练事件 OOF ≥3★ AP，旧 fold 不能复用；`supervision_ablation.py` 同步输出新版本/AP，局部考卷指标仍为诊断。

- **v2 开发协议**：事件配置 `data/split-v2-20260924.json`；`audit/m3_pair_gen.py --split-json ... --derived-splits train`；`audit/abs_pair_gen.py` 按原始/扩充会话隔离横评并合并复测区间。`audit/split_eval.py` 复用统一协议作逐事件与固定预算评估；`train/split_supervision_probe.py` 运行固定 CLS、等步数、三种子的原监督/去派生/直接横评供料对照。当前训练输入解码版本为 `display-plane-v3`，不得把旧 `render518` 与修复缓存混用。

- **构建**:`dotnet build Training.sln`(独立解决方案,仅含 `DatasetBuilder`;**不要**把它加进主 `PhotoViewer.sln`——`DatasetBuilder` 是 `net10.0-windows`,加进跨平台主 sln 会连累 Mac/iOS 头的构建)。
- **运行提取**:`dotnet run --project DatasetBuilder -- --manifest <manifest.json>`(清单驱动,见 [DatasetBuilder/manifest.sample.json](DatasetBuilder/manifest.sample.json))或 `dotnet run --project DatasetBuilder -- <folder>... --scan-only`(只扫描不建库,快速核验批次分布)。
- **姿态导出**:`dotnet run --project DatasetBuilder -- --manifest <manifest.json> [附加文件夹...] --dump-accel <csv>`(逐指纹组读机型 + Sony 0x940F → CSV;三轴恒有,俯仰/横滚仅已校准机型 ILCE-7CM2/ILCE-6700;ILCE-6100 的 0x940F 为全零块=无数据;纯 EXIF 读取不建库、不悬挂)。全库产物 `D:/PhotoDB/dataset/accel_export.csv`。
- **探针**:Python 侧用主库仓根的 `../Tools/.venv`(独立虚拟环境,首轮探针即用它;新建则 `pip install -r probes/requirements.txt`),例如 `../Tools/.venv/Scripts/python.exe probes/feature_probe.py --db D:/PhotoDB/dataset/photos_dataset.db`(从本仓根执行)。
- **训练(GPU)**:`../Tools/.venv-gpu/Scripts/python.exe`(torch cu128,4080),须带 `PYTHONUTF8=1`;**训练在飞时禁改 `train/m5_lora.py`**(spawn worker 重载崩毁过);固定 epoch 预算不早停,每轮全库打分留 `scores_ep*.csv`(系综/考卷原料)。
- **渲染缓存正路**:`dotnet run --project DatasetBuilder -- <文件夹或 --manifest> --dump-render D:/PhotoDB/dataset/render518-display-plane-v3`(与 DINO 预处理同一解码+缩放路径;Python 复刻已证伪 cos 0.90,勿用)。DatasetBuilder 主流程与 dump-render 跑完可能悬挂,GATE 打印后 kill 即可。DatasetBuilder 已不依赖 Avalonia(2026-10-19):解码与 518 缩放全走 Core `SkiaImageCodec`,主线程直接等待管线,不再初始化 UI 平台或 pump dispatcher;像素口径未变(自 `6276c6b` 起即为 Skia 路径),在 Windows 上首跑可用小文件夹 `--dump-render` 与既有缓存逐文件比对哈希确认。
- **权重缓存**:DINOv3 走本机 ModelScope 缓存(`~/.cache/modelscope/hub/models/facebook/dinov3-vit*16-pretrain-lvd1689m`,直接当 `--model-id`;HF 门控 repo 401 绕行);CLIP-L/14 同缓存(`AI-ModelScope/clip-vit-large-patch14`);LAION 美学头 `D:/PhotoDB/dataset/models/sac_logos_ava1-l14-linearMSE.pth`。
- **DB 访问**:只读用 `mode=ro` URI;`photos.source_rel_path` + `event_label` → manifest 根目录解析源文件(旧批空事件名映射 `2024-2-12 雾天风光`,见 [data/BATCHES.md](data/BATCHES.md))。

## 对产品的契约

- **单向依赖,产品是唯一真源**:`PhotoViewer/Core`(DINOv3 推理、CV 网格提取、EXIF 读取、增强算法等)是训练侧提取逻辑的唯一真源;`DatasetBuilder` 通过 `ProjectReference` 直接复用,不重新实现、不分叉。
- **训练消费产品,不反向影响产品行为**:训练侧的数据集 schema、探针结论、模型训练不得要求产品代码为训练目的改变用户可见行为;产品功能(如控制栏增强 toggle)独立立项,训练侧只是复用其确定性算法。
- **Python 只吃数据集库 schema**:`probes/` 与产品之间没有代码耦合,仅通过 SQLite 数据集库的表结构契约(见 [data/README.md](data/README.md))交互——产品与提取算法可以自由演进,只要 schema 契约(表名/列名/`model_id`/`cv_grid_spec` 版本化规则)不破坏,探针脚本不需要跟着改。
- **训练星级只读实际选用文件的内嵌 XMP**(2026-10-25 用户裁定,语义真源 → [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) §2):`PhotoDecode` 直接复用产品 `XmpRatingReader.ReadDirectories`;不读同名 sidecar、不读指纹组内伴侣文件、不跨来源取 max。多份内嵌 XMP 冲突、缺失、`Invalid`、`Rejected` 与 0★ 都不写入 `photos.rating`,不任选一个值。
- **数据在仓外**:训练用原始照片与生成的数据集库位于 `D:\PhotoDB`(仓外,不受仓库大小/清理影响,便携)。仓内只有代码、脚本、计划与文档。

## 文档地图

> **阅读纪律（强制，不可省略；2026-10-13 改为分级）**：
> 1. **每会话开工**（含上下文压缩续接后）：本文件 → [STATUS.md](STATUS.md)（**先看顶部"距目标"仪表盘**，那里是唯一可一眼读出"离目标多远"的地方）→ [docs/HUMAN.md](docs/HUMAN.md) 全量重读 → [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) §3–§6——需求锚点错了则全盘走偏，禁止凭记忆/摘要跳过。
> 2. **探索新方向前**（新实验设计、新标注发起、新架构/新监督尝试）：必读 [docs/METHODOLOGY.md](docs/METHODOLOGY.md)（三条参照线、先验→假说循环、结论重开条件）→ [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md)（实测结论 + §6 负知识墓碑表，**含重开条件**）→ [docs/SUPERVISION.md](docs/SUPERVISION.md) §0（先验登记）——新方向的启发与已证否的经验都在这里，重复已证死方向 = 浪费；**提出任何方向前先写出"预测 + 最小证伪实验 + 判死条件"三项**（METHODOLOGY §4）。

| 文档 | 一句话职责 | 何时读 | 何时写 |
|---|---|---|---|
| [STATUS.md](STATUS.md) | 当前状态真源:位置/候选数字/下一步/等待项/冻结参数 | 每会话开工 | 每会话末重写 |
| [EXECUTION-LOG.md](EXECUTION-LOG.md) | 实验证据链底账(append-only,允许事无巨细) | 追溯某次实验细节 | 每次实验追加 |
| [docs/HUMAN.md](docs/HUMAN.md) | 用户亲笔真源（需求/先验/数据解读核心，不可漂移） | **每会话开工必读**（与 STATUS/REQUIREMENTS 同列强制） | 仅用户本人 |
| [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) | 需求锚点与成功判据真源（认知链第一环） | **每会话全量重读**（含压缩续接） | 用户裁定变化时 |
| [docs/SUPERVISION.md](docs/SUPERVISION.md) | 认知地基（§0.1 标注习惯 / §0.2 先验登记）+ 标注资产全录（各集含"得到了什么/中途启发"） | **探索新方向前必读**；用任何标注数据或引用先验前必读 | 新标注集、规则变化、新先验出现时 |
| [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) | 实测数据特征 + 已确立结论 + 负知识墓碑表 + 已修正结论 + 可用信息总账 | **探索新方向前必读**（墓碑表防重开已证死方向） | 结论确立或被推翻时（先验状态回流 SUPERVISION §0.2） |
| [docs/analysis-story.md](docs/analysis-story.md) | 人读论文式叙事:怎么走到现在 | 想理解项目来龙去脉 | 重大阶段节点 |
| [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md) | 文档规范(写法/归属/推翻规程) | 写/改任何文档前 | 规范本身修订时 |
| [docs/reviews/](docs/reviews/) | 阶段性审查归档(写入即冻结) | 需要审查原文时 | 新审查完成时(带日期) |
| [plans/](plans/) | 宪法与契约册(历史档案;需求部分已移交 REQUIREMENTS) | 考古决策语境 | 冻结,不再更新 |
| [data/README.md](data/README.md) / [data/BATCHES.md](data/BATCHES.md) | 数据集库 schema 契约 / 入库批次台账 | 动库结构或入库前 | schema/批次变化时 |

## 文档维护纪律(每次实验收尾必做)

- 规范真源:[docs/DOCUMENTATION.md](docs/DOCUMENTATION.md)(分层职责、各文档该写/不该写、推翻规程、新建文档规程、数字口径纪律)。
- **[STATUS.md](STATUS.md)**:当前状态,每次会话末**重写**(不追加)。
- **[EXECUTION-LOG.md](EXECUTION-LOG.md)**:证据链台账,**append-only**;每次实验记录数据/前提/命令/结果/解读/下一步。
- **[data/BATCHES.md](data/BATCHES.md)**:每入库一批更新;标注资产或协议变化更新 [docs/SUPERVISION.md](docs/SUPERVISION.md);结论确立或被推翻更新 [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md)。
- **重大阶段节点**:更新 [docs/analysis-story.md](docs/analysis-story.md)。
- **本文件**:目录职责、构建入口、契约、文档地图变化时同步更新;新建/删除/移动文档必须同笔更新上方文档地图。

## 仓库卫生

- 原始照片与数据集库(SQLite)在**仓外** `D:\PhotoDB`,仓库只含代码、脚本、计划与文档;
- `probes/out/`、`audit/out/`、`train/out/` 为覆盖式输出目录,不入库;
- 数据集库 schema 只许加列(additive),禁止破坏性变更(见 [data/README.md](data/README.md));
- 提取算法与产品仓库共用一套 C# 实现(`ProjectReference`),不允许在训练侧分叉重写。
