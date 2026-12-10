"""Perform the frozen test104 source and scheduler checks without remote writes."""

import base64
import json
import os
import runpy
import subprocess
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
import contract as c

ACCESS = ROOT.parent / "16_rc_five_route_fixed103_met_20261202_r9_label_schema_fix/operator/submit_once.py"
ENV_FILE = "/Users/hwaigc/比赛+课题/服务器登陆/服务器登陆的env"
VPN = "/Users/hwaigc/比赛+课题/服务器登陆/ecnu-vpn-split.sh"
EXPECTED_REMOTE_ROOT = (
    "/public/home/zqchen/projects/ECNU_EYU_data/work_space/S2/results/experimental_unvalidated/"
    "s2_test104_unified_rc_e_k1_met_20261210_r1"
)
TAG = "TEST104_READONLY="


def remote_code(plan):
    modules = {name: (ROOT / "runtime" / f"{name}.py").read_text()
               for name in ("contract", "provenance")}
    payload = base64.b64encode(zlib.compress(json.dumps(
        {"plan": plan, "modules": modules}).encode())).decode()
    return f"import base64,json,zlib\npayload=json.loads(zlib.decompress(base64.b64decode({payload!r})))\n" + '''\
import getpass,importlib.metadata,json,os,shutil,subprocess,sys,types
from datetime import datetime,timezone
from pathlib import Path

plan=payload['plan']
root=Path(plan['remote_root'])
if getpass.getuser()!='zqchen': raise RuntimeError('unexpected remote account')
for name,source in payload['modules'].items():
    module=types.ModuleType(name)
    module.__file__=str(root/'runtime'/(name+'.py'))
    sys.modules[name]=module
    exec(compile(source,module.__file__,'exec'),module.__dict__)
import contract as c
import provenance
def command(argv):
    result=subprocess.run(argv,text=True,capture_output=True,timeout=60)
    return {'argv':argv,'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr}
info={'remote_utc':datetime.now(timezone.utc).isoformat(),
      'available_bytes':shutil.disk_usage(root.parent).free,'attempt_root_exists':root.exists()}
info['inference_versions']={name:importlib.metadata.version(name) for name in plan['inference_distributions']}
met=Path(plan['met_environment'])/'bin'
info['met_executables']={name:os.access(met/name,os.X_OK) for name in
                         ('python','brats-evaluate','brats-parse-metrics')}
met_code="import importlib.metadata as m,json; print(json.dumps({p:m.version(p) for p in ('BraTS-evaluation','panoptica','numpy')}))"
check=subprocess.run([str(met/'python'),'-B','-c',met_code],text=True,capture_output=True,timeout=60)
info['met_version_probe']={'returncode':check.returncode,'stdout':check.stdout,'stderr':check.stderr}
commands={
 'a100_partition':['scontrol','show','partition','a100'],
 'cpu_partition':['scontrol','show','partition','cpu_192G'],
 'association':['sacctmgr','-n','-P','show','assoc','where','user=zqchen','format=User,Account,Partition,QOS,DefaultQOS'],
 'qos':['sacctmgr','-n','-P','show','qos','where','name=user_zqchen,partition_a100,partition_cpu_192G','format=Name,Flags,GrpTRESMins,GrpTRESRunMins,MaxTRESMinsPerJob,MaxWall,MaxSubmitPU'],
 'queue':['squeue','-h','-u','zqchen','-o','%i|%j|%P|%T|%R'],
 'training_accounting':['sacct','-X','-n','-P','-j',','.join(m['training_job_id'] for m in plan['models']),'-o','JobIDRaw,State,ExitCode'],
 'slurm_version':['sbatch','--version']}
for name,argv in commands.items():
    result=command(argv)
    if name=='queue':
        result['stdout']='\\n'.join(row for row in result['stdout'].splitlines()
                                     if '|s2t104-1210r1-' in row)
    info[name]=result
try:
    info['provenance']=provenance.check_provenance(plan)
    info['status']='pass'
except Exception as error:
    info['status']='failed'
    info['error_type']=type(error).__name__
    info['error']=str(error)
print('TEST104_READONLY='+json.dumps(info,sort_keys=True),flush=True)
'''


def main():
    c.package_files()
    plan = c.read(ROOT / "EXECUTION_PLAN.json")
    c.require(plan["remote_root"] == EXPECTED_REMOTE_ROOT and
              all(plan[key] == value for key, value in c.META.items()),
              "frozen plan destination/status drift")
    expected_runs = {(route, fold) for route in c.ROUTES
                     for fold in range(5 if route in c.ROUTES[:5] else 1)}
    c.require(len(plan["models"]) == 27 and
              {(model["route"], model["fold"]) for model in plan["models"]} == expected_runs,
              "frozen model coverage drift")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    audit = ROOT / "operator" / f"precheck_{timestamp}"
    audit.mkdir(mode=0o700, exist_ok=False)
    access = runpy.run_path(str(ACCESS))
    vpn_env = dict(os.environ, ECNU_ATRUST_BROWSER="bridge")
    owned = False
    stop_code = None
    success = False
    try:
        credentials = access["load_ssh_env"]()
        owned, started, checked = access["start_vpn"](vpn_env)
        c.receipt(audit / "VPN.json", vpn_session_owned=owned,
                  start_returncode=started["returncode"], check_returncode=checked["returncode"])
        c.require(started["returncode"] == checked["returncode"] == 0,
                  "aTrust start or split-route check failed")
        plan["remote_root"] = c.read(ROOT / "EXECUTION_PLAN.json")["remote_root"]
        helper = runpy.run_path(str(ROOT / "operator/operate.py"))
        output = helper["remote_python"](
            access["Remote"](credentials), plan, remote_code(plan), timeout=900)
        line, = [item for item in output.splitlines() if item.startswith(TAG)]
        result = json.loads(line.removeprefix(TAG))
        c.receipt(audit / "REMOTE_PRECHECK.json", **result, **c.identity())
        print(json.dumps({"audit": str(audit), "remote_utc": result["remote_utc"],
                          "available_bytes": result["available_bytes"],
                          "attempt_root_exists": result["attempt_root_exists"],
                          "inference_versions": result["inference_versions"],
                          "met_version_probe": result["met_version_probe"],
                          "status": result["status"],
                          "error": result.get("error")}, ensure_ascii=False), flush=True)
        c.require(result["status"] == "pass", "remote provenance audit failed")
        success = True
    except BaseException as error:
        c.receipt(audit / "PRECHECK_STOPPED.json", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        try:
            if owned:
                stop_code = subprocess.run([VPN, "stop"], env=vpn_env, text=True,
                                           capture_output=True, timeout=60).returncode
        finally:
            c.receipt(audit / "LOCAL_OPERATION.json", status="pass" if success and stop_code in (None, 0) else "failed",
                      started_at_utc=timestamp, vpn_session_owned=owned,
                      vpn_stop_returncode=stop_code, ssh_helper_sha256=c.sha(ACCESS), **c.identity())


if __name__ == "__main__":
    main()
