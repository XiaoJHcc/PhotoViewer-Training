# STATUS — 自动选片训练当前进度

> 最近更新：2026-11-28（完成 `v2 train` 迭代 6［6A 融合纠偏 / 6B 保画幅多视野镜像 `CLIP-L/14` 与同段光影分 / 6C `300M` `DINOv3-L/16` 原生软槽 / 6D 纯净两阶段 LP-FT］及零重训正交组合审计；14 训练事件下的全部表征、融合与微调轴已实测收官，未达预登记 `0.235` 开 `val` 硬门槛，严守纪律未再触碰 `val/test`）。数字真源 → [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §5。
> 用户亲笔真源 → [docs/HUMAN.md](docs/HUMAN.md)；目标 → [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) §3/§4；方法论 → [docs/METHODOLOGY.md](docs/METHODOLOGY.md)；已验证有效经验与墓碑 → [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §2.1/§6；证据链 → [EXECUTION-LOG.md](EXECUTION-LOG.md) `2026-11-28` 条目。

## 距目标（≥3★ 选出与 0–3★ 准确打分）

正式留出仪表盘只评 `v2 val` 四事件（5437 张，迭代 3 单次冻结评测；迭代 4→6 全程在 `train` 14 事件闭环封板，未再碰 `val`）；旧星为代理真值，四档 = 0／1／2／≥3。

| 方法（val 四事件冻结评测） | AP≥3 宏均 (照片加权) | AP≥3 闭合 | AP≥1 (闭合) | 四档平均召回 |
|---|---:|---:|---:|---:|
| 随机 / 均匀随机四档 | 0.1122 (0.1203) | 0 | 0.4451 (0) | 0.2500 |
| 完美排序 / 分档上限 | 1.0000 (1.0000) | 1.0000 | 1.0000 (1.0000) | 1.0000 |
| 名次和直排（固定排序基线） | 0.1638 (0.1667) | 0.0581 | 0.4980 (0.0954) | — |
| **联合视觉头：事件内类别等权（现行 AP≥3 主锚）** | **0.1660** (0.1629) | **0.0605** | 0.4902 (0.0812) | 0.2900 |
| 迭代 3 冻结：`explain_away_clean_global`（脱窗单图） | 0.1644 (**0.1682**) | 0.0588 | 0.5148 (0.1256) | **0.3039** |
| 迭代 3 冻结：`explain_away_clean_prog_tourney10`（套赛制） | 0.1625 (0.1681) | 0.0566 | **0.5202 (0.1353)** | 0.2931 |

- **14 `train` 事件开发闭环收官总结（详见 [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §5.1.8–§5.1.10 / §6）**：
  1. **现行 14 事件最优自训收官架构 = `c1_origjoint_segaes`（`iter4_1_v2bal + clip_seg_aes`）**：在 `[baseline_joint + slot_lin + slot_v2_bal_198 + tech_no_tie]` 上增量合入 6B 保画幅三视野镜像 `CLIP-L/14` 同段光影分支 `clip_seg_aes`（独立 `Golden` 净增 `+6.46pt*`）：原正则版 `orig_prog10` 实现全切片零退步提升（`AP≥3 = 0.2277`、浅景深 `0.6327`、`Golden 0.6229`），解耦正则版 `dec_prog10` 创下 `train` OOF 最高整场纪录（**`AP≥3 = 0.2314`**，闭合率 `10.77%` vs 单图基线 `7.84%`，`AP≥1 = 0.5692`，`Rec4 = 0.3083`，`P@12.5% = 0.2455`；相对 `iter4_1_v2bal_prog10` 显著正增 `+0.0070 [+0.0001, +0.0144]`，但未过 `0.235` 开 `val` 门槛且套窗浅景深为 `0.5771`［脱窗 `dec_global` 达 `0.6428`］）。
  2. **四项边界彻底封死**：① 预压缩 `joint` 为 3 维样本外 logit 损失可微赛制去混杂自由度（6A，`0.2186`）；② `300M` `DINOv3-L/16` 末层分块跨位置语义同质化，空间置换正检验失败（6C，纯替换融合跌至 `0.2070`）；③ 零扭曲纯净两阶段 LP-FT 微调 `DINOv3-S` 后两层 LoRA 净增益严格为零（6D，`0.2229 → 0.2230`）；④ 真近重簇零漂移置换无跨场净增益（4.2）。**在现有 14 个独立训练事件规模下停止继续折腾模型变体。**

## 下一步可选方向（待用户择一定调）

1. **方向 ① — 冻结收官模型进入直观选片审计 / 产品预览筹备（推荐）**：基于 `c1_origjoint_segaes`（同时输出脱窗硬实力分 `Global` 与均衡代表覆盖分 `Prog10`），导出逐事件保留集与淘汰集的直观同屏检视页，执行 [REQUIREMENTS.md](docs/REQUIREMENTS.md) §6 台阶①“自动判对、人工只复核多少”的可用性体验核验。
2. **方向 ② — 独立事件数扩充（长期唯一模型主杠杆，暂缓）**：待未来新外拍批次完成标星入库（将 `train` 从 14 场扩至 `22+` 场）后，原样复跑 `c1_origjoint_segaes` 并执行单次 `v2 val` 正式验真。

## 工程注意与产物索引

- 环境与资源纪律：`../Tools/.venv-iqa`（带 `PYTHONUTF8=1`，RTX 4080 16GB）；Windows 下统一单进程 `--workers 0` + `NpyRowReader` 普通句柄按行读取（禁 `open_memmap("w+")` 与多并发 DataLoader，大临时文件放致态 TLC `C:\Temp` 用毕即删）；`.py` 为 LF、`.md` 为 CRLF；单图基线复现须 `threadpool_limits(2)` 且融合头 `allow_tf32=False`。
- 仓外/仓内现成底座：`D:/PhotoDB/dataset/native-foundation-v1-{train-20261125,val-20261126}`、`native-mid-l8-v1-train-20261127`、`native-clip-vitl14-v1-train-20261127`，`train/out/iter6{a,b,c,d}_*/` 与 `train/out/iter6_combined_audit_20261128/`（全量索引 → [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) §8）。`test`、HUMAN、冻结 reviews 与数据库未触碰。
