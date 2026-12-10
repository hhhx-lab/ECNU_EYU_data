"""Validate and release the single test104 Slurm dependency graph."""

import getpass
import importlib.metadata
import json
import os
import re
from pathlib import Path

import contract as c
import provenance
from workflow import metric_environment

JOB_PREFIX = "s2t104-1210r1-"


def result(argv, timeout=60):
    return c.run(argv, timeout=timeout)


def scheduler_fields(data):
    return dict(re.findall(r"(?:^|\s)([A-Za-z][A-Za-z0-9]*)=(\S+)", data))


def dependency_ids(field):
    if field in ("(null)", "None", "N/A"):
        return set()
    ids = set()
    for batch in field.split(","):
        kind, *targets = batch.split(":")
        c.require(kind == "afterok" and targets, f"unexpected dependency type: {field}")
        for target in targets:
            matched = re.fullmatch(r"(\d+)(?:\((?:unfulfilled|fulfilled)\))?", target)
            c.require(matched is not None, f"unexpected dependency target: {target}")
            ids.add(matched[1])
    return ids


def duration_seconds(value):
    days, separator, rest = value.partition("-")
    hours, minutes, seconds = map(int, (rest if separator else value).split(":"))
    return (int(days) * 24 + hours if separator else hours) * 3600 + minutes * 60 + seconds


def memory_mib(value):
    matched = re.fullmatch(r"(\d+)([MGT])", value)
    c.require(matched is not None, f"unrecognized Slurm memory: {value}")
    amount, unit = matched.groups()
    return int(amount) * {"M": 1, "G": 1024, "T": 1024**2}[unit]


def command(stage, settings, ids=None, dry=False):
    prefix = ["sbatch", "--test-only"] if dry else ["sbatch", "--hold", "--parsable"]
    logs = c.ROOT / "logs"
    args = [*prefix, "--job-name=" + JOB_PREFIX + stage, "--partition=" + settings["partition"],
            "--account=zqchen", "--qos=user_zqchen", "--nodes=1", "--ntasks=1", "--no-requeue",
            f"--cpus-per-task={settings['cpus']}", f"--mem={settings['memory_gib']}G", "--time=" + settings["walltime"],
            "--chdir=" + str(c.ROOT), f"--output={logs}/%x_%j.out", f"--error={logs}/%x_%j.err",
            "--kill-on-invalid-dep=yes"]
    if settings["gpu"]:
        args.append(f"--gres=gpu:{settings['gpu']}")
    if ids:
        args.append("--dependency=afterok:" + ":".join(ids.values()))
    return [*args, str(c.ROOT / "slurm/test104.slurm"), stage]


def verify_held(raw, stage, job, settings, parents, account):
    fields = scheduler_fields(raw)
    name = JOB_PREFIX + stage
    summary = {"JobId": job, "JobName": name, "Partition": settings["partition"], "JobState": "PENDING",
               "Priority": "0", "NumCPUs": str(settings["cpus"]), "NumTasks": "1", "QOS": "user_zqchen",
               "WorkDir": str(c.ROOT), "Command": str(c.ROOT / "slurm/test104.slurm")}
    for key, value in summary.items():
        c.require(fields.get(key) == value, f"held {stage} field {key}: {fields.get(key)} != {value}")
    c.require(fields.get("UserId", "").split("(")[0] == account and fields.get("Account") == account,
              f"held {stage} owner/account drift")
    observed = dict(part.split("=", 1) for part in fields.get("ReqTRES", fields.get("TRES", "")).split(",")
                    if "=" in part)
    gpu_count = sum(int(value) for key, value in observed.items() if key.startswith("gres/gpu"))
    c.require(fields.get("Reason") == "JobHeldUser", f"held {stage} is not user-held: {fields.get('Reason')}")
    c.require(duration_seconds(fields["TimeLimit"]) == duration_seconds(settings["walltime"]),
              f"held {stage} TimeLimit drift")
    c.require(observed.get("cpu") == str(settings["cpus"]) and memory_mib(observed.get("mem", "")) == settings["memory_gib"] * 1024 and
              observed.get("node") == "1" and gpu_count == settings["gpu"],
              f"held {stage} CPU/memory/node/GPU drift: {observed}")
    c.require(dependency_ids(fields.get("Dependency", "(null)")) == set(parents.values()), f"held {stage} dependencies drift")
    for label, suffix in (("StdOut", "out"), ("StdErr", "err")):
        path = str(c.ROOT / "logs" / f"{name}_{job}.{suffix}")
        rendered = fields.get(label, "").replace("%x", name).replace("%j", job)
        c.require(rendered == path, f"held {stage} {label} drift: {rendered}")
    return fields


def admission(plan, account):
    free = c.check_space(plan)
    bins = ("sinfo", "sbatch", "sacct", "sacctmgr", "scontrol", "squeue")
    c.require(os.environ.get("SLURM_JOB_ID") is None and account == "zqchen", "submission account drift")
    c.checked(result(["bash", "-n", str(c.ROOT / "slurm/test104.slurm")]))
    c.checked(result(["bash", "-n", str(c.ROOT / "runtime/run_official_met_eval.sh")]))
    for program in bins:
        c.require(c.shutil.which(program), f"Slurm command missing: {program}")
    runtime = {name: importlib.metadata.version(name) for name in plan["inference_distributions"]}
    c.require(runtime == plan["inference_distributions"], f"inference environment drift: {runtime}")
    met = metric_environment(plan)
    for name in c.read(c.ROOT / "STATIC_SHA256.json")["files"]:
        if name.endswith(".py"):
            path = c.ROOT / name
            compile(path.read_bytes(), str(path), "exec")
    for model in plan["models"]:
        checkpoint = Path(model["checkpoint_path"])
        c.require(checkpoint.is_file() and checkpoint.stat().st_size > 0, f"missing checkpoint: {checkpoint}")
    membership = provenance.check_provenance(plan)
    training = c.checked(result(["sacct", "-X", "-n", "-P", "-j", ",".join(m["training_job_id"] for m in plan["models"]),
                                 "-o", "JobIDRaw,State,ExitCode"]))
    terminal = {tuple(line.split("|")[:3]) for line in training.splitlines()}
    c.require(all((m["training_job_id"], "COMPLETED", "0:0") in terminal for m in plan["models"]),
              "training terminal states do not match the frozen checkpoints")
    partitions = {}
    for partition in ("cpu_192G", "a100"):
        data = c.checked(result(["scontrol", "show", "partition", partition]))
        nodes = c.checked(result(["sinfo", "-N", "-h", "-p", partition, "-o", "%N|%T|%G|%C"]))
        c.require("State=UP" in data and nodes.strip(), f"partition not available: {partition}")
        partitions[partition] = {"partition": data, "nodes": nodes}
    assoc = c.checked(result(["sacctmgr", "-n", "-P", "show", "assoc", "where", "user=" + account,
                              "format=User,Account,Partition,QOS,DefaultQOS"]))
    c.require(any(line.split("|")[:2] == [account, account] and "user_zqchen" in line.split("|")[3].split(",")
                  for line in assoc.splitlines()), "missing Slurm association or QoS")
    qos = c.checked(result(["sacctmgr", "-n", "-P", "show", "qos", "where",
                            "name=user_zqchen,partition_a100,partition_cpu_192G",
                            "format=Name,Flags,GrpTRESMins,GrpTRESRunMins,MaxTRESMinsPerJob,MaxWall,MaxSubmitPU"]))
    c.require({line.split("|", 1)[0].lower() for line in qos.splitlines()} ==
              {"user_zqchen", "partition_a100", "partition_cpu_192g"}, "missing Slurm QoS information")
    active = c.checked(result(["squeue", "-h", "-u", account, "-o", "%i|%j|%P|%T|%R"]))
    c.require(not any(line.split("|")[1].startswith(JOB_PREFIX) for line in active.splitlines() if "|" in line),
              "a job for this attempt already exists")
    return {"free_bytes": free, "minimum_free_bytes": plan["minimum_free_bytes"], "partitions": partitions,
            "association": assoc, "qos": qos, "membership": membership, "training_accounting": training,
            "inference_distributions": runtime, "met_distributions": met}


def submit():
    plan = c.plan_check()
    account = getpass.getuser()
    ident = c.identity()
    order = ["prepare", "smoke", *c.ROUTES, "aggregate"]
    c.require(set(order) == set(plan["jobs"]), "unexpected Slurm stages")
    audit = admission(plan, account)
    c.evidence("ADMISSION", status="pass", **audit, **ident)
    for stage in order:
        probe = result(command(stage, plan["jobs"][stage], dry=True), timeout=90)
        c.evidence(f"DRYRUN_{stage}", status="pass" if probe["returncode"] == 0 else "failed", result=probe, **ident)
        c.checked(probe)
    c.evidence("SUBMISSION_RESERVED", status="reserved", order=order, **ident)
    jobs, released = {}, {}
    for stage in order:
        settings = plan["jobs"][stage]
        parents = {dep: jobs[dep] for dep in settings["deps"]}
        submitted = result(command(stage, settings, parents), timeout=90)
        c.evidence(f"SBATCH_{stage}", result=submitted, **ident)
        job = c.checked(submitted).strip().split(";", 1)[0]
        c.require(job.isdecimal() and job not in jobs.values(), f"invalid JobID for {stage}: {job}")
        jobs[stage] = job
        inspected = c.checked(result(["scontrol", "show", "job", "-o", job]))
        fields = verify_held(inspected, stage, job, settings, parents, account)
        c.evidence(f"HELD_{stage}", status="held_verified", job_id=job, job_name=JOB_PREFIX + stage,
                   deps=parents, scontrol=fields, **ident)
    for stage in reversed(order):
        job = jobs[stage]
        release = result(["scontrol", "release", job])
        c.evidence(f"RELEASE_{stage}", job_id=job, result=release, **ident)
        c.checked(release)
        released[stage] = job
    id_list = ",".join(jobs.values())
    queue = c.checked(result(["squeue", "-h", "-j", id_list, "-o", "%i|%j|%P|%T|%R"]))
    accounting = c.checked(result(["sacct", "-X", "-n", "-P", "-j", id_list,
                                   "-o", "JobIDRaw,JobName,Partition,State,ExitCode,Start,End"]))
    q = {fields[0]: fields[1:] for fields in map(lambda line: line.split("|"), queue.splitlines())}
    a = {fields[0]: fields[1:] for fields in map(lambda line: line.rstrip("|").split("|"), accounting.splitlines())}
    c.require(all(job in q or job in a for job in jobs.values()), "released jobs absent from scheduler snapshot")
    summary = {"status": "released", "jobs": jobs, "released_jobs": released, "squeue": q, "sacct": a,
               "free_bytes": audit["free_bytes"], **ident}
    c.evidence("SUBMISSION_RECEIPT", **summary)
    print("TEST104_RECEIPT=" + json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        submit()
    except Exception as error:
        c.evidence("SUBMISSION_FAILED", status="failed", error_type=type(error).__name__, error=str(error))
        raise
