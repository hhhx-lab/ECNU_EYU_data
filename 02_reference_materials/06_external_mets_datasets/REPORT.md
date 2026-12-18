---
artifact_status: experimental_unvalidated
operator_approved: false
formal_gate_status: not_run_not_passed
---

# 脑转移瘤 MRI 外部测试数据调研

目标：给冻结的 K1、比赛版原 E 和五条 RC 路线找新的测试患者。若把 2025 冠军成品和 Bio-Intel 纳入，同一外部队列还要分别对这两套成品及其上游权重做来源审计。本文核对的是官方网页、原始数据论文、发布页和少量公开元数据；未下载影像或掩膜、未重划分、未跑新评分。

## 结论与推荐顺序

1. **先做外部肿瘤分割：首选 PROTEAS，其次 MOLAB/OpenBTAI。** 前者是塞浦路斯四序列纵向队列，可在来源、标注覆盖和标签映射验收后比较 ET（增强肿瘤）、TC（肿瘤核心）、WT（全肿瘤）。后者有多模态原始 DICOM 及增强、非增强/坏死两类病灶掩膜，更适合作为 ET/TC 补充；能否算全脑检测指标，要先确认同次四模态及所有目标病灶均有参考。两者都不能直接回答谁的 RC 更好，也不能用不含 RC 的三分区结果替代原四区综合分。
2. **验证 RC：优先向 BraTS/UCSD 询问病例对应表和真正未见的术后患者，同时询问 Minnesota BCBM 是否可提供四序列和独立腔标签。** UCSD 确有 RC 标注规范，但同一发布页也把下载掩膜称为二值，且该中心已向赛事供数。BCBM 有术后腔/瘤床轮廓，但公开影像仅增强 T1。ReMIND 已查到两名转移瘤患者有既往腔的分割索引，同次均缺 T1N。
3. **目前没有核实可直接用于全四区 MET、且对所有模型独立的公开队列。** “可公开下载”“有术后 MRI”“有放疗轮廓”和“有可评估的 RC 金标准”是四件不同的事。不要用空 RC、填零通道或放疗 PTV 把不符合条件的资料硬拼进主结果。

当前项目 [test104 横评](../../work_space/S2/03_experiments/17_test104_unified_rc_e_k1_met_20261210_r1/comparison/REPORT_20261211.md) 和 [K1 审计](../../work_space/S2/03_experiments/17_test104_unified_rc_e_k1_met_20261210_r1/comparison/K1_AUDIT_20261211.md) 显示：104 次扫描来自 61 个患者组，RC 阳性 25 次扫描来自 10 个组。K1 与原 E 均检出 16/25 次阳性扫描，阴性误报 1/79 对 3/79；RC 病灶 Dice 差 +0.0312，患者组配对区间跨零，一组贡献约 85% 净差。101/104 例存在历史标签衍生摘要，仍是内部回顾性对比。因此首要目标是**新增独立的 RC 阳性患者**，不是增加同患者随访次数或单纯加无 RC 扫描。

## 赛事官方入口

| 年份 | 官方资料 | 标签、获取与独立性 |
|---|---|---|
| 2023 | [METS 官网页](https://www.synapse.org/Synapse:syn51156910/wiki/622553)；[组织者最终论文](https://www.melba-journal.org/papers/2025%3A011.html) | 治疗前四模态，主要是 NETC、SNFH、ET。最终论文表 2 列 402 训练（含另行托管的 NYU 164）、31 验证、59 最终测试，另有非正式可选训练来源 UCSF/Stanford 474 次。旧站归档；统计不可当成新增有标签测试量。不评 RC。 |
| 2024 | [METS 官方归档](https://www.synapse.org/Synapse:syn53708249/wiki/627504)；[新增训练集公告](https://www.synapse.org/Synapse:syn53708249/discussion/threadId=11120) | 旧页把获取指向 2025 Lighthouse。管理员公告的第二训练批有 324 例，含 101 例治疗后，部分 T2 为合成；101 不是 RC 阳性人数。公开模型仓库的五折共有 652 个病例键，650 个命中本地总池；它不是官方隐藏集的成员清单。 |
| 2025 | [Task 4](https://www.synapse.org/Synapse:syn64153130/wiki/631058)；[Data Access](https://www.synapse.org/Synapse:syn64153130/wiki/631048)；[授权数据目录](https://www.synapse.org/Synapse:syn64377310) | 治疗前后，RC 为 4；1,296 标注训练、179 验证无公开 GT；任务页列 305 隐藏 test，组织者预印本 v3 列 303。赛后数据页说将把训练和无 GT 验证托管到 TCIA，未核到完整比赛 METS 包的独立公开发行。TCIA 有 UCSD、Yale 等来源队列，不能和该承诺画等号。 |
| 2026 | [Task 1](https://challenges.synapse.org/Challenges/DetailsPage/Task1?id=syn74274097)；[组织者首批说明](https://www.synapse.org/Synapse:syn74274097/discussion/threadId=12731)；[UCSD 训练标签 QC 公告](https://www.synapse.org/Synapse:syn74274097/discussion/threadId=14058) | Playwright 实读官方正文：复用 2025，表列 1,296 标注训练、179 验证、303 隐藏测试。T2W 可为真实、合成或缺失。组织者确认首批与 2025 同源，修订掩膜另发；赛中另修订了部分 UCSD 训练标签，不是公开新测试集。Ulm 无标签，任务页计 245，一篇[参赛者论文](https://arxiv.org/html/2609.24769v1#S2.SS1)计 200，未查到可核对两种口径的完整实发清单，均不能评分。挑战页显示 Closed，下载须注册，明确不公开常规隐藏测试和验证 GT；不能推断两年隐藏集或标签逐例相同。 |

**单独追问的官方线索：** [2025 Lighthouse 官网](https://www.synapse.org/Synapse:syn64153130/wiki/) 和[组织者预印本 v3](https://arxiv.org/pdf/2504.12527v3) 都提到 75 例脑转移瘤多标注者子集，拟赛后公开。预印本设计为每例 8 份标注，[组织者的会议摘要](https://academic.oup.com/neuro-oncology/article/27/Supplement_3/iii12/8271992?searchresult=1)报告 75 例、300 份分割；未取得可解释标注版本与数量的实际发行清单。常规隐藏测试、验证 GT 不对公众发布，不等于这项 75 例专项计划已取消，也不等于已能下载 75 例 RC 阳性。应问何处获取、真实四模态和 RC 阳性患者数、能否统一代评、各参赛成品此前是否见过该组，以及能否提供用于排重的匿名患者对应表。2023–2025 旧文件队列 [11 月 17 日的只读核查](../05_brats_metrics_camyla/20261117_validation_availability/REPORT.md) 未发现开放轮次；本轮未重查认证后状态，也没有上传验证。

## 外部候选清单

表中人数、扫描数、标注数口径各不相同，不可相加报成新增可用病例。开放或受限以原始版本发布页和机构政策为准；没有验证文件可下载或真实标签值的项目列为候选。

| 数据 / 原始链接 | 已核实的范围和标签 | 我们可以怎么用 / 不能怎么用 |
|---|---|---|
| **PROTEAS-Brain-Mets**（塞浦路斯）· [论文](https://www.nature.com/articles/s41597-025-06131-0) · [Zenodo v5](https://zenodo.org/records/23171182) · [论文引用 v3](https://doi.org/10.5281/zenodo.17253793) | 40 名患者、65 个病灶。论文摘要列 744 个 MRI 序列影像，Methods 的 Image acquisition 单列 185 次 `MRI studies`；都不是已验收的有效测试例数。提供 T1N、T1C、T2W、FLAIR，以及增强、坏死和水肿分区；未列独立 RC。v5 发布于 2026-10-05，页面列约 15.1 GB、CC BY 4.0；各版本是同一队列。 | **最优先的 ET/TC/WT 外测候选**。中心未见于官方 2026 供数表，仍须排查各模型是否接触过此队列。论文的影像分析排除小于 3 mm 的病灶；不能把参考不覆盖的小灶直接判假阳性。先验收每次真实四通道、实际图像与掩膜数、参照的全脑覆盖和纳入病灶范围。 |
| **MOLAB / OpenBTAI**（西班牙多中心）· [论文](https://doi.org/10.1038/s41597-023-02123-0) · [作者入口](https://molab.es/datasets-brain-metastasis-1/) · [Figshare 合集](https://doi.org/10.6084/m9.figshare.c.6194104.v1) | 75 名患者、637 次影像研究、260 个转移灶，593 份增强 T1 对应分割覆盖其中 154 个不同病灶。标注数值末位 `1` 是增强、末位 `2` 是非增强/坏死。公开多序列原始 DICOM 与 NIfTI 病灶掩膜；没有相容的水肿与 RC 参考。 | **ET/TC 补充候选**，也可另报合并的二值肿瘤核。必须筛同次真实四模态、对齐和全脑标注覆盖；若参考只标了部分靶灶，只能做已标病灶的分割，不计算全脑漏检/误报，不能拿其他随访补模态。 |
| **UCSD-BMETS-Longitudinal** · [TCIA](https://www.cancerimagingarchive.net/collection/ucsd-bmets-longitudinal/) · [数据 DOI](https://doi.org/10.7937/5ejb-9g94) | **300 人，59 人接受过切除手术**。扫描 TSV 的 1,065 个检查时间点四序列均标 `Yes`；网页下载表另写 1,066，需核对发布清单。规范列 RC=4，下载说明又称二值掩膜，未读实际掩膜；公开下载页列 163 GB、CC BY 4.0、Aspera。 | **首要 RC 核实对象，但先别整套下载当外测。** 2025 组织者预印本表 2 列 UCSD 来源训练/验证/测试 646/91/213 次，2026 又沿用该数据；须请发布者确认 `BMETS` 到 `BraTS-MET` 的匿名患者/时间点映射、实际标签与 RC 阳性/阴性覆盖。59 是手术史人数，不是可用 RC 金标准人数；不能用两个发布口径的扫描数差值估算独立病例。 |
| **BCBM-RadioGenomics**（University of Minnesota）· [TCIA](https://www.cancerimagingarchive.net/collection/bcbm-radiogenomics/) · [论文](https://doi.org/10.1038/s41597-025-06066-6) | 165 名乳腺癌脑转移患者，有术后腔/瘤床轮廓。TCIA 公开版列 268 次增强 T1，作者文中记 297 张；不据差额扩充样本。公开 NIfTI 只有增强 T1；未取得逐例可核验的解剖腔计数。 | **优先的非 BraTS 来源 RC 合作线索**。向团队索取伴随三序列和单独腔掩膜，确认无外扩放疗边界、术后瘤床等混称。原公开版经核验可用于独立的单模态研究，不能直接给冻结四通道权重做主比较。 |
| **ReMIND**（Brigham and Women's Hospital）· [TCIA](https://www.cancerimagingarchive.net/collection/remind/) · [论文](https://doi.org/10.1038/s41597-024-03295-1) | 114 名混合病种手术患者。公开表核实脑转移瘤 11 人，4 人记为曾开颅；对照公开 DICOM SEG 序列索引，仅 2 名转移瘤患者有名为 `previous_resection_cavity` 的分割序列，对应同次 MRI 均无 T1N 序列记录。 | 真实腔标注的微型旁证；未打开标签文件，不证明其几何、腔来源或标注完整性。只勾选手术所需区域的病例不可将未标注当阴性。两名不足以支持七路线排名。 |
| **Yale Pretreat-MetsToBrain-Masks** · [TCIA](https://www.cancerimagingarchive.net/collection/pretreat-metstobrain-masks/) · [论文](https://doi.org/10.1038/s41597-024-03021-9) | 200 名治疗前病例，有四序列和增强、坏死、水肿人工掩膜，没有术后 RC。**公开对照表与本地有 195 组重叠，其中 156 组在训练。** | 不可整包作为外测；剩余 5 组只是当前组 ID 没匹配，不证明影像/患者或成品未见。可用于来源确认及标签方法参考。 |
| **NYUMets** · [作者申请说明](https://nyumets.org/2022/03/29/nyumets-brain-v1/) · [论文](https://doi.org/10.1038/s41467-024-52414-2) | 1,429 名患者；v1 页面列 8,003 次 MRI、2,367 份专家分割，论文队列列 8,366 次 MRI。总体模态和标注计数不等于逐次满足四通道加标签，也未验收 RC 掩膜。 | 可按 NYU 官网流程申请清单或四通道、有参考的新患者子集。NYU 曾供给 BraTS 数据；须区分研究原库、实际发放版本和历史已见病例。 |
| **UCSF-BMSR** · [UCSF 数据页](https://imagingdatasets.ucsf.edu/dataset/1) · [论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10982817/) · [AWS 登记](https://registry.opendata.aws/ucsf-bmsr/) | 原研究 412 人、560 次 MRI；原版是 T1 增强、T1 平扫、FLAIR 及 T1 减影，不是四个标准序列。掩膜主要描绘增强病灶，切除腔处若有结节强化标的是结节，不是腔。论文初始开放 461 次，非商业协议。 | 原论文列 324 张曾提供给 2023，2025/2026 官网上 UCSF 训练为 322 例。不能把原版、扩展标注或另一研究按相同患者切的子集当独立；原论文补表有 2023 对照可用于进一步排查。 |
| **Stanford BrainMetShare** · [AIMI 发布页](https://aimi.stanford.edu/datasets/brainmetshare) | 发布页列 156 次全脑 MRI，其中 **105 次有放射科标注、51 次未给标签**。多种 T1、FLAIR，不含标准 T2W，也未核到兼容 RC 参考。 | 可在按 AIMI 协议获取并逐模型排重后，做单独的肿瘤检测实验。不能把 156 都当有 GT，也不能替换冻结四通道网络的真实 T2W。 |
| **Yale-Brain-Mets-Longitudinal** · [TCIA](https://www.cancerimagingarchive.net/collection/yale-brain-mets-longitudinal/) | 1,430 人、11,892 次 MRI，每次至多四序列；发布表只有影像和临床/扫描元数据，没有逐体素参考。 | 适合向作者申请对照后另做盲标；不能直接评分，也不能假设与 Yale 标注库或 BraTS 无交集。 |
| **Yale Brain-Mets-Lung-MRI-Path-Segs** · [TCIA](https://www.cancerimagingarchive.net/collection/brain-mets-lung-mri-path-segs/) | 103 人、111 次肺癌脑转移病例，术前 T1 增强/FLAIR 与切除或活检病灶的标注；另有 BraTS2023 预处理版本，非不同队列。 | 只有两个公开 MR 模态，围绕被切病灶标注，不是全脑四模态 RC 金标准。与 Yale 既有来源需排重；不直接进本项目外测主表。 |
| **BEAMSTER**（捷克 Ostrava）· [Figshare](https://doi.org/10.6084/m9.figshare.29365844) · [论文](https://doi.org/10.1038/s41597-026-07777-0) | 140 例，T1 增强与作者提供的二值放疗分割，含专门富集小病灶的 27 例子队列，作者标为 CC BY 4.0。未提供可直接映射为 RC 的独立分区。 | 好的单模态、小病灶补充，不能直接输入冻结四通道网络。Hugging Face 同名再发布不新增病例。 |
| **RFUds** · [Zenodo](https://doi.org/10.5281/zenodo.14525197) | 44 人，NIfTI 放疗计划 CT/MRI、计划轮廓与随访 MRI。轮廓不保证对应每次随访；未核到四模态完整或术后腔专门标注。 | 可作放疗后纵向研究候选；未确认有同次全脑分割 GT，不用来给 RC 打分。 |
| **Brain-TR-GammaKnife / GammaKnife-Hippocampal** · [TCIA 47 人队列](https://www.cancerimagingarchive.net/collection/brain-tr-gammaknife/) · [TCIA 混合队列](https://www.cancerimagingarchive.net/collection/gammaknife-hippocampal/) | 前者增强 T1、转移灶轮廓与计划/随访；后者 390 人含非肿瘤病种，以 CT、MR、放疗和海马轮廓为主。影像按 TCIA/NIH 受控流程，不是匿名开放四模态。 | 用于特定靶区或放疗对照候选。RTSTRUCT 有轮廓不等于每例有全脑转移灶标注，更不等于 RC。 |

其他检索：以 `brain metastases / SRS / resection cavity / postoperative + MRI + segmentation + dataset` 为主，查了官方 Synapse 赛事和论坛、TCIA、原始论文及 Europe PMC、Zenodo、Figshare、大学门户和 AWS 公共数据登记，以及 OpenNeuro、Dryad、Dataverse、Mendeley Data、GitHub、Hugging Face、Kaggle 的公开索引。未核到更多同时具备四序列和 RC 参考的原始发布；不能把索引、论文、镜像或数据版本计成新患者。[MOLAB 第 2 队列网页](https://molab.es/datasets-brain-metastasis-2/)仍显示占位例数，未核到可用病例清单。术后放疗 [AURORA 论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11376458/)用的是术前 MRI 作影像分析，并明确原影像不能公开共享。[Wake Forest 队列论文](https://doi.org/10.1186/s12885-025-15222-5)记录 148 人有增强 T1 肿瘤人工掩膜，未找到可获取的公开 RC 参考，列为合作询问而非现成外测。结论仅限已查范围。

## 病例重叠的实际核对

**2023 与本地：** 读取 BrainMVP 作者公开的 [BraTS2023_MET 划分 JSON](https://huggingface.co/datasets/shaohao011/BrainMVP-ds/blob/main/BraTS2023_MET/dataset_BraTS2023_MET_ds.json)，只提取标注文件路径的病例键。该项目将 238 个不同病例再分 142/23/73。238/238 精确命中本地 master 和真实四序列清单：train 191、fixed103 27、test104 20；两份本地清单各匹配 238 患者组。第三方 JSON 的 `test` 是 BrainMVP 自身划分，**不是** BraTS 隐藏测试；不能把本次结果外推到全部官方 402 或隐藏测试。没有下载其影像。

**2024 与本地：** [MIC-DKFZ 公开模型仓库的冻结五折 `splits_final.json`](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-met/blob/b80235b1f9548a5c7fe1f379fa0b206567fecf4b/Dataset087_BraTS2024_Task04_BrainMetastases/splits_final.json) 按病例去重后是 **652 次扫描、551 个患者组键**。五折均覆盖同一总池，折内训练/验证病例无交集，每例恰有一次出现在验证折。与本地 QC 后 master 精确匹配 **650/652 次扫描、549/551 个患者组**，扫描落在 train/fixed103/test104 的分布为 **514/71/65**。在本地真实四模态清单中精确匹配 385 次扫描、380 组，分布为 302/44/39；真实四模态外未匹配不表示患者独立。此前 [组织者 2024 MET 数据更正日志](https://www.synapse.org/Synapse:syn53708249/discussion/threadId=11258) 的定向样例也有 6/6 在本地真实四序列池，分布为 4/1/1。这些都不是官方隐藏测试成员清单；未匹配的两组也没有完成匿名换号、影像同一性及模型来源核验，不计为独立外测。

**Yale 与本地：** 在 TCIA 公开的 43,404 字节 [临床元数据表](https://www.cancerimagingarchive.net/wp-content/uploads/Pretreat-MetsToBrain-Masks_clin_20240410.xlsx) 中，仅取 `BraTS_MET_ID` 200 个非空且唯一值，规范化为 `BraTS-MET-xxxxx` 患者组，再与 [QC 后 master](../../work_space/G2/02_dataset_release/20260919_archived_local_release/splits/splits_master_train_val_test_membership.csv) 与 [真实四模态划分](../../work_space/G2/02_dataset_release/20260919_archived_local_release/splits/splits_final_train_val_test_membership.csv) 求交。两个范围均匹配 195 组，每组对应本地 1 次扫描：train 156、fixed103 21、test104 18。发布表只给患者组，不给匹配到时间点的 MRI 内容；这里不声称完成体素级同一性鉴定。原比赛发放 1,296、QC 后 master 1,295、real-only 1,030 的区别见 [既有核查](../../work_space/S2/03_experiments/15_external_mets_fixed103/s2_external_mets_fixed103_20261104_r1/COHORT_YEAR_AND_SPLIT_CLARIFICATION_20261106.md)；首次直接对 QC 后 master 断言 1,296 失败并停止，纠正对象后复核通过，未改动数据。

## 公开元数据复核

| 输入 | 核对键与结果 | SHA-256 |
|---|---|---|
| BrainMVP 238 例 JSON（100,277 字节） | 各划分 `label` 文件名去 `-seg.nii.gz`，精确匹配本地 `source_case_id`；238/238 | `bd4f744b9d8832fd6b1015064a2ed3df14d911803b25c7ad47ca6c82767959da` |
| MIC-DKFZ 2024 五折 JSON（114,442 字节，Git revision `b80235b1f9548a5c7fe1f379fa0b206567fecf4b`） | 合并每折 `train`/`val` 集按病例去重，从病例规范键去掉末段得到患者组；病例键与组键分别求交。master 匹配 650 次、549 组；real-only 匹配 385 次、380 组。 | `565fd0e2273563cf309c901ae7bcb18fc888ecca0e26245ec75178d8a33b8b8e` |
| Yale 临床表 | `BraTS_MET_ID` 规范化后匹配 `patient_group`；195/200 | `9e6da8fa8a0043dbd9ff091656ed567f5ac6b471b6e7c2cce19fabc3482fbe9b` |
| master membership / real-only membership | 本地冻结清单，含 `source_case_id`、`patient_group`、`split` | `1c829e7f7cc77505cb487b072bb58b6e9e8ac26ea770f7f938404d6d779f5673` / `0a533791617d44d1ffe1afefe04b1154db2e7f8cf6db9f3421a8c1ff1aec7f9a` |
| UCSD [临床 TSV](https://www.cancerimagingarchive.net/wp-content/uploads/UCSD-BMETS-Longitudinal_TCIA_Clinical_Data.tsv)，43,195 字节 | 保留有 `Case ID` 的 300 唯一行，`Resection` 为 59 Yes、241 No；170 行无 `Case ID` 不计。首次 UTF-8 读取失败，按 CP1252 解码后复核通过。 | `d701179cba86124d833de30bed496337c19f054c49e48d6ebc25137542daf0a2` |
| UCSD [MRI TSV](https://www.cancerimagingarchive.net/wp-content/uploads/UCSD-BMETS-Longitudinal_TCIA_MRImetadata.tsv)，90,829 字节 | 1,065 个 `Study ID` 均唯一，`t1n/t1c/t2w/t2f` 全记 `Yes`。两张表均没有 `BraTS-MET` 对照列。 | `53ac850fcd31094b2fc131cad08b23497b9539bbf75cf2b3679b7e7108fa41c7` |
| ReMIND [临床 XLSX](https://www.cancerimagingarchive.net/wp-content/uploads/ReMIND-Dataset-Clinical-Data-September-2023.xlsx)，118,221 字节 | `Histopathology` 筛 11 人，`Previous Craniotomy` 为 4 Yes / 7 No | `5c416ec4a4aa40247feee993af8af017e73ec3455fd05bab8c30ee03627343e8` |
| ReMIND TCIA [SEG 索引](https://services.cancerimagingarchive.net/nbia-api/services/v1/getSeries?Collection=ReMIND&Modality=SEG) 和 [MR 索引](https://services.cancerimagingarchive.net/nbia-api/services/v1/getSeries?Collection=ReMIND&Modality=MR) | 356 SEG / 670 MR 序列。先用 `Case Number` 和 `ReMIND-###` 的数字部分一对一匹配 114 人；再按 `StudyInstanceUID` 核对同次 MR 的序列名。21 人有既往 RC 分割索引，其中仅 2 人是脑转移瘤；这两次研究的索引都只有 T1C、T2W、FLAIR。 | SEG `7605eec8c3de9224d6b63d219f909f975934e4aea5ba0d520779b41f9134217b`；MR `83b5fa912a33de1fc9b93981f84d0ed2858eeb1d81a85b857c85227fed027b76` |

ReMIND 的原始字符串直接求交没有通过，因为临床表用数字病例编号。按明确格式转换后才计算分母。临床开颅字段与分割索引没有一一对应，不能用前者代替标签。BCBM 的放射组学表不能提供可核验的 RC 分母；猜测补表路径返回 404 后使用了发布页的实际链接。Figshare API 返回 403 时使用作者论文和公开数据页，不尝试规避限制。Zenodo 直连一度失败，改用 Chrome 读取公开 v5 页面；PROTEAS 论文全文 API 超时后，用已有的作者论文 PDF 复核检查次数、3 mm 规则和编码。公开 TSV / JSON / XLSX 仅在内存解析（Conda `base` 标准库 `csv`、`json`、`hashlib` 及已有 `openpyxl`），报告只保留聚合和 SHA，不保存患者级元数据。没有访问受限下载、ECNU 或用户凭据。

## 用来做统一分数的条件

1. **冻结队列前先审计独立性。** 拿版本、中心、来源研究、授权的匿名患者键和时间点，逐权重查训练折、验证/选模、预训练/生成器、增强供体、阈值拟合、故障复跑所接触的样本。查患者组交集和原图内容指纹；重压缩、重采样和匿名换号可改变文件 SHA，因此不能只看文件名或压缩文件 SHA。来源未闭合的模型不能纳入共同“独立”结论。
2. **只筛同次真实模态。** 核对四序列、体素大小、方向、affine、配准和掩膜映射；模型预处理保持可复现。缺模态场景要另立实验，不用填零、复制另一个通道或未冻结的合成图冒充四模态主结果。
3. **按标签语义分别评分。** PROTEAS 数据论文的编码是 `1=坏死/非增强核心、2=增强、3=水肿`，与 [本项目 MET 配置](../../work_space/S2/03_experiments/14_k1_small_lesion_refinement/s2_k1_small_lesion_p0_20261013_r1/operator/readonly_inventory_20261013T125306Z/installed_source/brats_evaluation/configs/config_mets.yaml) 的 `1/3/2` 编码不同。把这作为待专家和实际文件验收的映射，不能用原标签数字直接评分。先比较 ET/TC/WT；小灶覆盖与合并分歧须在看模型输出前确定，不能仅按 MET 的体积门槛推定与原标注纳入一致。RC 必须是独立的解剖腔标签，不用瘤床、术后强化、放疗坏死或 PTV/GTV 代替。仅在参考覆盖完整时定义 RC 阴性，分开报告 RC 阳性 Dice/NSD、病灶 TP/FP/FN 与阴性误报；不可判定记 NA，不是 0 分或阴性。
4. **把统计单位放回患者。** 按患者组报告有效分母、术后阶段、RC 阳性患者、扫描、大小灶、各中心和配对置信区间；对重复随访做患者组配对 bootstrap。阈值与检出规则在看外部标签/输出前冻结；需要 MET 一致性就使用锁定实现并明确标签定义和尺寸例外，标签不相容的二值任务不得与七路四区 MET 排名合并。

建议实施顺序：先取得 PROTEAS v5 的逐次模态、标注与时间点清单，完成来源和语义预审后再申请外部 ET/TC/WT 评估；MOLAB 单独验收，先不要合并。并行向赛事方/UCSD 索取映射、独立术后病例或统一代评，向 BCBM/Taha 团队询问四序列和解剖腔标注。若这两条渠道不足，请未参与模型开发的新中心按 BraTS 标注规则建术后队列，以独立 RC 阳性患者与经确认的阴性对照为取样单位，再根据目标置信区间和预期组内相关性估算样本量。模型、预处理、后处理和指标在看外部标签或输出前冻结；本轮不下载影像、不传输数据、不提交 Slurm 或联系第三方。
