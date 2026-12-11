# S2

- [01_code](01_code/README.md)
- [02_datasets](02_datasets/README.md)
- [03_experiments](03_experiments/README.md)
- [04_models](04_models/README.md)
- [05_documents](05_documents/README.md)
- [06_operations](06_operations/README.md)
- [07_submissions](07_submissions/README.md)

原 E 比赛基座与 E-SNFH 不同。Screen125等预算、Extend175收敛实验及官方MET评估保持分组，不能混作同一比较。
源数据、模型和实验包未改写。代码脚本按用途拆分；历史服务器操作包仅作复核，不直接执行。

test104 的 K1 来源、选模和 MET 独立复算已登记。K1 对原 E 的阳性检出相同，阴性误报更少，RC Dice 差值的患者组置信区间跨零。 [K1 审计](03_experiments/17_test104_unified_rc_e_k1_met_20261210_r1/comparison/K1_AUDIT_20261211.md)

11/12 RC 五版本训练的 17 个 NOSHM 折于 11/24 按原包排除失败节点后重排；最新快照仍全为 PENDING，未见训练 STARTED。见[执行与状态记录](../../01_project_documents/05_maintenance/20261124_rc_noshm_retry/REPORT.md)。


整理时间：2026-09-19。本地整理标记：experimental_unvalidated；operator_approved=false；formal_gate_status=not_run_not_passed。
