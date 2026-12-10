"""Summarize all seven routes and retain the 27 individual MET results."""

import csv
import math
import statistics

import contract as c

RC_METRICS = ("lesionwise_dsc_mean_rc", "all_instance_f1_rc", "small_instance_f1_rc", "large_instance_f1_rc")


def finite(value):
    if value.strip().lower() in ("", "nan", "none"):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_rc(routes, case_groups):
    import numpy as np

    groups = sorted(set(case_groups.values()))
    index = {group: i for i, group in enumerate(groups)}
    rng = np.random.default_rng(20261210)
    drawn = rng.integers(0, len(groups), size=(10000, len(groups)))
    rows = []
    for route in c.ROUTES[:5]:
        for baseline in ("original_E", "K1"):
            for metric in RC_METRICS:
                totals = np.zeros(len(groups))
                counts = np.zeros(len(groups), dtype=int)
                for case, group in case_groups.items():
                    values = [finite(fold[case][metric]) for fold in routes[route]]
                    base = finite(routes[baseline][0][case][metric])
                    if base is None or any(value is None for value in values):
                        continue
                    totals[index[group]] += statistics.fmean(values) - base
                    counts[index[group]] += 1
                sample_counts = counts[drawn].sum(axis=1)
                usable = sample_counts > 0
                samples = totals[drawn[usable]].sum(axis=1) / sample_counts[usable]
                interval = np.quantile(samples, (0.025, 0.975)).tolist() if len(samples) else [None, None]
                rows.append({"route": route, "baseline": baseline, "metric": metric, "n_paired_cases": int(counts.sum()),
                             "n_patient_groups": int((counts > 0).sum()),
                             "paired_delta": float(totals.sum() / counts.sum()) if counts.sum() else None,
                             "ci_2_5": interval[0], "ci_97_5": interval[1],
                             "valid_bootstrap_draws": len(samples)})
    return rows


def aggregate(plan, job, deps):
    case_groups = {case["source_case_id"]: case["patient_group"] for case in c.cases(plan)}
    cols = None
    fold_means, cases_by_route = [], {route: [] for route in c.ROUTES}
    refs = None
    receipt = c.checked(c.run(["sacct", "-n", "-P", "-X", "-j", ",".join(deps.values()),
                              "-o", "JobIDRaw,State,ExitCode"]))
    terminal = {tuple(line.split("|")[:3]) for line in receipt.splitlines()}
    c.require(all((dep, "COMPLETED", "0:0") in terminal for dep in deps.values()), "route completion evidence incomplete")
    for route in c.ROUTES:
        route_evidence = c.check_stage(route, deps[route])
        models = [model for model in plan["models"] if model["route"] == route]
        c.require(set(route_evidence["checkpoints"]) == {model["run"] for model in models}, "route fold coverage drift")
        for model in models:
            run = model["run"]
            src = c.ROOT / "results/test104" / run
            metric_file = src / "evaluation/leaderboard_metrics.csv"
            pred_file = src / "PREDICTIONS.json"
            model_evidence = route_evidence["checkpoints"][run]
            c.require(model_evidence["checkpoint_sha256"] == model["checkpoint_sha256"], f"model identity drift: {run}")
            c.check_sha(metric_file, model_evidence["metrics_sha256"])
            c.check_sha(pred_file, model_evidence["predictions_sha256"])
            fields, scored, mean = c.validated_metrics(metric_file, case_groups)
            if cols is None:
                cols = fields
            c.require(fields == cols, f"MET columns drift: {run}")
            cases_by_route[route].append(scored)
            predictions = c.read(pred_file)["files"]
            c.require(set(predictions) == set(case_groups), f"prediction manifest case drift: {run}")
            observed_refs = {case for case, record in predictions.items() if record["reference_rc"]}
            if refs is None:
                refs = observed_refs
            c.require(refs == observed_refs, f"reference RC counts differ: {run}")
            fp_cases = sum(record["predicted_rc"] for case, record in predictions.items() if case not in refs)
            positive_detected = sum(float(scored[case]["all_instance_tp_rc"] or "0") > 0 for case in refs)
            no_rc = len(case_groups) - len(refs)
            fold_means.append({"route": route, "fold": model["fold"], "checkpoint_sha256": model["checkpoint_sha256"],
                               "metric_csv_sha256": c.sha(metric_file), "rc_positive_cases": len(refs),
                               "rc_detected_positive_cases": positive_detected,
                               "rc_detected_positive_case_rate": positive_detected / len(refs) if refs else None,
                               "rc_negative_cases": no_rc, "rc_false_positive_cases": fp_cases,
                               "rc_false_positive_case_rate": fp_cases / no_rc if no_rc else None,
                               **{field: finite(mean[field]) for field in cols}})
    out = c.ROOT / "comparison"
    out.mkdir(exist_ok=False)
    write_rows(out / "checkpoint_metrics.csv", fold_means)
    measures = [*cols, "rc_detected_positive_case_rate", "rc_false_positive_case_rate"]
    summaries = []
    for route in c.ROUTES:
        for metric in measures:
            values = [row[metric] for row in fold_means if row["route"] == route and row[metric] is not None]
            summaries.append({"route": route, "metric": metric, "finite_folds": len(values),
                              "mean": statistics.fmean(values) if values else None,
                              "fold_sd": statistics.stdev(values) if len(values) > 1 else None,
                              "fold_min": min(values) if values else None, "fold_max": max(values) if values else None})
    write_rows(out / "route_metrics.csv", summaries)
    write_rows(out / "paired_patient_bootstrap_rc.csv", paired_rc(cases_by_route, case_groups))
    c.evidence("aggregate_COMPLETE", status="pass", job_id=job, route_job_ids=deps,
               case_count=len(case_groups), patient_groups=len(set(case_groups.values())), rc_positive_cases=len(refs),
               checkpoint_count=len(fold_means), metrics_per_checkpoint=len(cols),
               comparison_files={path.name: c.sha(path) for path in out.glob("*.csv")}, **c.identity())
