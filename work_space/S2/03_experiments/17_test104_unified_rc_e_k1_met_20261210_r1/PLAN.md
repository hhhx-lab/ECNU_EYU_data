# S2 锁定 104 例七路线统一推理与 MET 评分方案

日期 2026-12-10（Asia/Shanghai）。批次 `17_test104_unified_rc_e_k1_met_20261210_r1`。研究状态 `experimental_unvalidated`，`operator_approved=false`，`formal_gate_status=not_run_not_passed`。

## 队列与模型

- 固定使用 104 例、61 个患者组的 [test_locked.txt](../../02_datasets/undated_fixed_split_contracts/completion_warmstart/test_locked.txt)。清单 SHA-256 `d763fb4d1eb798a46670079a0e148ba5ce0e0cc15de174f93effb1c741cb114b`，G2 master mapping SHA-256 `b1ff36ea927a3d5c8d4aa976ce5533d320e16c7801a9a30db22e8ecbb6d64672`。本地映射中 104 例均为真实四模态、原始参考标签，固定 1035 训练例和 103 验证例与 test104 的病例、患者组交集均为 0。
- B0、B0p、BL、BU、BUL 各使用五个已完成的 300 epoch 同折 checkpoint。保持 [fixed103 R9 模型清单](../16_rc_five_route_fixed103_met_20261202_r9_label_schema_fix/EXECUTION_PLAN.json) 的 25 个训练作业、fold 与 SHA。
- 原始比赛 E 使用 `nnUNetTrainerBraTS2026RCFocalCompletionFineTune` 的 epoch 200，SHA `4e5ff8d4a29fc498e4d91f9b0a71c34b818da6cd07d359ccabcc72dcb49e4267`。K1 使用作业 `3919543` 的 epoch 175，SHA `28e81950b675cd0f5ca26cc1509f9271b2fa827b524f379024b417c0a5402204`。共 27 个 checkpoint，每个 checkpoint 推理相同的 104 例，共 2,808 份病例预测。

## 队列资格

1. 合并锁定清单、G2 master 和实际训练用病例映射，按精确扫描 ID 和患者组比较。追溯每个 RC 折和对应 P3 初始化、原 E 与实际 warm-start、K1 与上游 E、实际输入清单及训练增强来源。逐条记录证据的路径和 SHA-256。当实际训练、验证或使用的供体与锁定患者重叠，暂停七路线放行并报告范围。关键谱系缺证据时明确列出未核验环节。
2. [RC 逐折审计](../16_rc_five_route_fixed103_met_20261202_r9_label_schema_fix/comparison/source_audit_20261208T103447Z/REPORT.md)已核实 25/25 个 RC run 同折 P3 来源，病例及患者交集均为 0，checkpoint 本体另验。历史病灶表含 101/104 例的 697 条标签衍生统计，决定本批定位为一次性内部回顾性比较。报告披露这项历史暴露及来源核验的覆盖范围。
3. 在 ECNU 按清单绑定四通道 `T1N/T1C/T2W/T2F` 和原始参考分割，逐项检查 520 份文件目标路径、大小、SHA 和病例身份。核查四模态与参考的原始尺寸、方向、原点和体素间距，检查图像 finite、分割为整数且标签在 0 至 4。所有路线只读共享同一份输入清单，标签仅供校验和评分。

### 污染边界

- 训练样本/患者成员审计不等同于“完全未接触任何 test 标签衍生信息”。既有 `lesion_pool.csv` 对 test104 的 101 例含 697 条标签摘要已被记录，故本任务只称一次性内部回顾性评价，不称盲测或独立外部验证。
- 原 E 继续训练实际使用 Dataset264 的 1035 train / 103 val 划分；212 条合成 T2W 仅替换训练病例，全部接受记录标记 source split=train 且 validation_leakage=False。Dataset263 初始化权重及 Dataset264 train/val 患者组均需与 test104 精确核对。
- T2W 补全的生成上游 VAE、EncDec、BBDM 共享 G1 `data_csv.csv`，其中虽列有 train/val/test 三个split，训练代码以 `split="train"` 生成训练 dataloader；生成检查点、训练代码、CSV 成员清单及组级交集都必须纳入提交前远端核验。validation/test 的出现于共享索引本身不等同进入训练 dataloader。
- K1 的 Dataset264 续训清单、直接/历史病灶 donor 清单、E 初始化权重以及全部 fold/checkpoint 标记均按样本ID与患者组重算。任何训练成员或供体与锁定 test104 患者组相交即停止提交；历史标签摘要暴露作为不同的评价限制照实披露。
- Dataset264 中两个 corrected-label 病例若存在，必须按 G2 materialization manifest 与 master mapping 中登记的 corrected 来源逐例核验，不得因为标签路径不同而静默丢弃，也不得将其误判为 test 污染。

## 执行与提交

1. 利用现有 `segmamba` Conda 环境和 R9 已跑通的顺序推理流程。每个 checkpoint 保持自己的 `plans.json`、`dataset.json`、网络形状、trainer 名称和 checkpoint 文件名。预检校验全部权重的 SHA 和严格加载结果。统一 `3d_fullres`、步幅 0.5、Gaussian 和镜像，关闭概率输出，预处理和导出均为进程内串行。
2. GPU 运行检查使用固定验证集中的非 test104 病例，覆盖 RC、原 E、K1 的 checkpoint 入口，并实际产生分割与 MET 输出。完成标记绑定本批的计划、模型与环境。正式运行与检查用不同产物目录。
3. 各路线的全量作业使用单 A100、4 CPU、64 GiB、绝对日志路径含 `%j`。RC 五折在各自路线作业内顺序执行，原 E 和 K1 各执行单 checkpoint。由最近一次同类实测和当次 Slurm 配额确定 walltime。容量按预测与评分产物估算，保留集群存储余量。运行 `bash -n`、实际导入与 `sbatch --test-only`。全量以 `afterok` 依赖前置检查，完成汇总依赖全部路线。提交使用 `--hold`，立即保存 JobID，核验用户名、资源、日志和依赖后释放原 JobID。提交结果以 `squeue`、`sacct` 及释放回执为准。
4. 为每个 checkpoint 保留 104 份标签预测和完整文件身份。核对覆盖、几何、有限整数、标签值和 SHA，通过后在现有 `brats_eval` 环境运行 `BraTS-evaluation==0.0.8`、`panoptica==2.1.0`、`numpy==1.26.4` 的 `mets` 评分，体积阈值 27，匹配重叠阈值 0.2。每份 CSV 必须含恰好相同的 104 个病例 ID、`mean/std/median` 三行及 72 指标列。验收需要 `sacct` 对应作业 `COMPLETED 0:0`、评分完成标记与产物 SHA 一致。

## 汇总与交付

- 主表列出七路线 RC 病灶 Dice 和全量、小、大 RC 病灶 F1，另列 RC 阳性扫描检出与无 RC 扫描的误检。保留 ET、TC、WT 及 RC 的完整 72 指标和病例级结果。病例有多个时间点时保留病例级评分，区间估计按 61 个患者组配对重采样。
- RC 每路线报告五折均值、折间离散程度、逐折结果和对原 E、K1 的同病例差值。该均值描述五个 checkpoint 的表现，模型推理输出不做融合。固定这些比较后一次性读取结果。
- 服务器保留影像、预测和 checkpoint，本地保留 CSV、汇总、轻量日志、运行清单、Slurm 和审计回执。失败及部分结果随原批次留存。记录本地与远端 UTC，呈现 Asia/Shanghai 时间。更新 S2 索引、总纲、知识登记及更新记录，运行 Conda base catalog `build/check`。
