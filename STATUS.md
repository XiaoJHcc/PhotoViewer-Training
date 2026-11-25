# STATUS — 自动选片训练当前进度

> 最近更新：2026-11-17（构图专用教材三试：FGAesQ 零样本、FGAesthetics 裁剪监督、用户照片取景扰动自监督，均未过闸；本页即下一会话的交接页）。本文每会话末重写；数字真源 → [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §5，仪表盘为既有 val 快照。
> 用户亲笔真源 → [docs/HUMAN.md](docs/HUMAN.md)；目标 → [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) §3/§4；方法论 → [docs/METHODOLOGY.md](docs/METHODOLOGY.md)；证据与登记 → [EXECUTION-LOG.md](EXECUTION-LOG.md)。

## 距目标（≥3★ 选出与 0–3★ 准确打分）

只评 v2 val 四事件，旧星为代理真值；随机 AP 为有限样本解析期望；四档 = 0／1／2／≥3（4–5★ 并入 ≥3）。

| 方法（val） | AP≥3 | AP 缺口闭合 | 四档平均召回 |
|---|---:|---:|---:|
| 随机 / 均匀随机四档 | 0.1122 | 0 | 0.2500 |
| 完美排序 / 分档上限 | 1.0000 | 1.0000 | 1.0000 |
| 名次和直排（固定排序基线） | 0.1638 | 0.0581 | — |
| 联合视觉头：事件内类别等权 | 0.1660 | 0.0605 | 0.2900 |

- **整体未达标**；本会话无新 val 成绩，三试都停在 train 闸，val/test 未打开。
- **最大缺口**仍是同段同对象不同构图/时机的取舍（train OOF 理想段内相似组重排 AP≥3 0.206→0.337；其中 cos≥0.95 组内 0.250）；同段相似跨档对上最好的读法仍是单图头 0.565（随机 0.5、上限 1）。
- **整场粗排序**随独立事件数缓慢上升（7→13 事件 AP≥3 +0.0115），新拍摄事件仍是持续杠杆。

## 本会话确立的事实（KNOWLEDGE §1/§5.1.4/§6）

- **FGAesQ 零样本 = 弱信号、无增量**：团内 0.562 [0.541,0.583]、golden 0.571；与单图头持平。信号在技术类（golden 星差 ≥3 0.725），路人/瞬间类（星差 1）0.526。
- **公开裁剪构图标注主要在教“别裁太紧”**（面积大者胜 0.839），**用户方向相反**：同场景焦段更短者胜仅 0.455（1–3★ 0.433）。裁剪监督自建评价器判死（正对照不胜置换，迁移 0.508）。
- **用户照片取景扰动自监督判死**：平移 6–10% 只能逐图背下（拟合 0.999、留出 0.562），倾斜可迁移（0.770）但不转成真实取舍；迁移团内 0.492。
- **合判**：不占用户时间的构图教材（星级对 × 内容无关表示、外部零样本、外部裁剪监督、用户照片扰动）都读不出同场景取舍；可迁移的只有技术类。
- **用户裁定（11-17）**：不接受“团内终选交给人”，不做理由标注；公开构图偏好模型本不抱期望。

## 下一步（用户 11-17：认为方向可能偏离，先收尾，后续再议——**不要自行开工下列任一项**）

> 用户原话：“我认为接下来的方向可能偏离，所以现在先收尾提交，后续再议。”以下仅留档候选，等用户重新定方向后再登记执行。

1. **物体层面的随机事件取舍（候选，未登记）**：HUMAN 明写“同机位多拍时对车辆、路人、动物取最佳位置/神态或尽量避开”，也是 11-11 误判样例与 golden 星差 1 的主类；此前所有尝试都没有物体层面的表示。做法：torchvision Mask R-CNN v2 COCO（`download.pytorch.org` 可达）在保持宽高比预览上分割人/车/动物，构造低维、可跨事件的量（数量、面积、与显著主体重叠、被画框截断、到边缘/中心距离），在同段 cos≥0.95 的近重组内比较，线性读法 + 三折留出；判读对象为 cos≥0.95 跨档对与 golden 星差 1，闸门沿用既有口径，过闸才融合 Stage B。
2. **需用户先表态的候选**：把“拍摄者在同一场景里的后续调整方向”（后拍者相对先拍者）当监督，教一个只看画面的评价器。它与 SUPERVISION §0.2 #28“取末张不是美学评价”相邻：评价器推理时看不到顺序，但教材来自拍摄行为。是否允许由用户裁定；若允许，判读须按“胜者先拍 / 胜者后拍”分层，两层都要高于随机，防止把序位换个名字学回来。
3. **不建议**：FGAesthetics 自然序列子集、GAICD（与裁剪子集同源）、CADB（跨内容整图分）、再换骨干或加深同类读法（全部读法都已证实能背不能带）。

## 工程注意

- 环境：IQA 环境 `../Tools/.venv-iqa`（torch cu128 + torchvision + scipy + threadpoolctl + openai-clip + scikit-image）跑本仓 GPU 脚本；单图基线复现须 `threadpool_limits(2)`（`within_scene_audit.baseline_oof` 已内置）。HF 走 `hf-mirror.com`；GitHub 克隆 `git -c http.sslBackend=schannel`；Google Drive/Dropbox 不通。
- 复用：`train/fgaesq_pair_eval.py` 的对构造与诊断函数；`train/crop_composition.py` 的保持宽高比输入、可变网格关系图与 `diagnose`（团内/1–3★/分带/焦段/golden/配对差）；`train/framing_perturbation.py` 的同路径仿射视图生成与事件三折训练骨架。
- 写文件：仓内 `.py` 为 LF、文档为 CRLF；改 CRLF 文档用 Edit 工具（Write 的 append 不转换换行）；Windows 上 Python `write_text` 默认写 CRLF，生成脚本时显式 `newline="\n"`。
- 后台任务默认 600 秒超时，长任务用 `disable_timeout`。

## 等待用户项

- **方向重议**：用户 11-17 认为接下来的方向可能偏离，暂停探索，后续再议。恢复时需先由用户给出新方向。
- “下一步”第 2 项：是否允许以拍摄行为（后续调整方向）作为评价器的训练教材。
- 全局精品池/跨组题仍冻结；东莞时钟异常与 2025 批 sidecar 标签载体见 data/BATCHES.md。

## 产物与仓库状态

- 划分 `data/split-v2-20260924.json`；输入 `train/out/recovery_work/corrected_features.npz`；仓外缓存 patch 网格 `D:/PhotoDB/dataset/patches-display-plane-v3-dinov3s-20261111`（train+val，14.4GB）、预览 `D:/PhotoDB/dataset/preview1024-display-plane-v3-train-20261111`（train，18GB）；外部模型与数据 `D:/PhotoDB/dataset/models/{FG-IAA,fgaesq}`、`D:/PhotoDB/dataset/external/FGAesthetics`（裁剪子集，约 1.6GB 含压缩包）。
- 本会话产物：`train/out/fgaesq_20261117/`、`train/out/crop_composition_20261117/`（描述缓存约 1.1GB）、`train/out/framing_perturbation_20261117/`（描述缓存 + 报告 + 候选判读）。基线 `train/out/rating_baseline_20261014_{event,balanced}/`。
- HUMAN、冻结 reviews、数据库、原片、标签与 split 未写入。

## 新会话起点

按 AGENTS 阅读纪律：本页 → HUMAN 全文 → REQUIREMENTS §3–§6 → METHODOLOGY → KNOWLEDGE §1、§5.1.2–§5.1.4、§6、§8 → SUPERVISION §0.2 #8/#28/#33/#34 → LOG 2026-11-17 各条。方向由用户重议后给出，不要自行从“下一步”清单开工。
