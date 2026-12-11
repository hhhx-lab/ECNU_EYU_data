# S2 / 03_experiments

按研究路线分组的独立实验及其原始结果

- [01_baselines_and_original_e](01_baselines_and_original_e)
- [02_small_lesion_and_focal](02_small_lesion_and_focal)
- [03_route_a](03_route_a)
- [04_fix_v2](04_fix_v2)
- [05_fix_v3](05_fix_v3)
- [06_btof_screen125](06_btof_screen125)
- [07_screen125_official_met](07_screen125_official_met)
- [08_bef_extend175](08_bef_extend175)
- [09_epoch175_official_met](09_epoch175_official_met)
- [10_g1r4_endpoint](10_g1r4_endpoint)
- [11_table7_microf1](11_table7_microf1)
- [12_k1245_rc_aware](12_k1245_rc_aware)

11/12 RC 五版本训练重排的即时状态见[维护记录](../../../01_project_documents/05_maintenance/20261124_rc_noshm_retry/REPORT.md)。定位说明不改变原实验的批准或失败状态；新说明为experimental_unvalidated。

- [16_rc_five_route_fixed103_met](16_rc_five_route_fixed103_met/PLAN.md)：五条 RC 路线在统一 fixed103 上按 BraTS MET 评分，并与原 E、K1 配对比较。R9 评分已完成；[逐折来源与锁定 test104 隔离审计](16_rc_five_route_fixed103_met_20261202_r9_label_schema_fix/comparison/source_audit_20261208T103447Z/REPORT.md)确认病例/患者组成员无交集，同时记录历史标签摘要暴露限制。
- [第0折普通 CE / 加权 CE 对照](../../../s2_rc_ce_fold0_20261203_handoff/交接说明.md)：修复 attempt `r3` 的 CPU 预检和冒烟已重提，尚待队列验收；执行记录见[修复报告](../../../01_project_documents/05_maintenance/20261203_rcce_repair/REPORT.md)。正式训练尚未提交。
- B0、B0p、BL、BU、BUL 五折与原始 E、K1 的 test104 推理和 MET 评分于 2026-12-11 完成。27 个 checkpoint 均覆盖同一批 104 例，轻量产物已拉回并通过 SHA 核验。 [七路线横评](17_test104_unified_rc_e_k1_met_20261210_r1/comparison/REPORT_20261211.md) · [状态记录](17_test104_unified_rc_e_k1_met_20261210_r1/STATUS_20261210.md)
