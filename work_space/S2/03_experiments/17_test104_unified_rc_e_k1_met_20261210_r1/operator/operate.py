"""Deploy the frozen test104 package once or collect its current Slurm evidence."""

import argparse
import io
import json
import os
import runpy
import shlex
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))

import contract as c

ACCESS = ROOT.parent / "16_rc_five_route_fixed103_met_20261202_r9_label_schema_fix/operator/submit_once.py"
TAG = "TEST104_RESULT="


def decode(output):
    matches = [line for line in output.splitlines() if line.startswith(TAG)]
    c.require(len(matches) == 1, "missing or duplicate test104 response")
    return json.loads(matches[0].removeprefix(TAG))


def remote_python(remote, plan, code, timeout=120):
    executable = str(Path(plan["inference_environment"]) / "bin/python")
    env = ["env", "PYTHONNOUSERSITE=1", "PYTHONDONTWRITEBYTECODE=1", executable, "-B"]
    return remote.ssh(shlex.join([*env, "-c", code]), timeout=timeout)


def deploy(remote, plan, files):
    destination = plan["remote_root"]
    create = f"from pathlib import Path\np=Path({destination!r})\np.mkdir(mode=0o700, exist_ok=False)"
    remote_python(remote, plan, create)
    with tempfile.TemporaryDirectory(prefix="s2-test104-static-") as temporary:
        archive = Path(temporary) / "static.tar.gz"
        with tarfile.open(archive, "w:gz") as bundle:
            for relative in sorted(files):
                source = ROOT / relative
                c.require(source.is_file() and not source.is_symlink(), f"invalid package file: {relative}")
                bundle.add(source, arcname=relative, recursive=False)
        remote.scp(archive, destination + "/.static.tar.gz")
        extract = f"root={destination!r}\nexpected={files!r}\narchive_sha={c.sha(archive)!r}\n"
        extract += '''from pathlib import Path
import hashlib, json, tarfile
p = Path(root)
archive = p / '.static.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest() == archive_sha, 'upload SHA mismatch'
with tarfile.open(archive, 'r:gz') as bundle:
    members = bundle.getmembers()
    assert len(members) == len(expected) and {m.name for m in members} == set(expected), 'package members drift'
    for member in members:
        target = p / member.name
        assert member.isfile() and target.resolve().is_relative_to(p), 'invalid package member'
        payload = bundle.extractfile(member).read()
        assert hashlib.sha256(payload).hexdigest() == expected[member.name], f'package SHA drift: {member.name}'
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write(payload)
for directory in ('logs', 'evidence'):
    (p / directory).mkdir(mode=0o700, exist_ok=False)
archive.unlink()
print('TEST104_RESULT=' + json.dumps({'file_count': len(expected), 'archive_sha256': archive_sha, 'status': 'pass'}))
'''
        return decode(remote_python(remote, plan, extract))


def snapshot(remote, plan, expected, timeout=150):
    code = f"root={plan['remote_root']!r}\nexpected={expected!r}\n"
    code += '''from pathlib import Path
from datetime import datetime, timezone
import getpass, hashlib, json, os, re, shutil, subprocess
p = Path(root)
d = {'remote_utc': datetime.now(timezone.utc).isoformat(), 'free_bytes': shutil.disk_usage(p.parent).free,
     'remote_root_exists': p.is_dir(), 'files': {}, 'evidence': {}}
if p.is_dir():
    for name, digest in expected.items():
        f = p / name
        d['files'][name] = f.is_file() and not f.is_symlink() and hashlib.sha256(f.read_bytes()).hexdigest() == digest
    for f in sorted((p / 'evidence').glob('*.json')):
        if f.is_file() and not f.is_symlink() and f.stat().st_size < 2**20:
            data = f.read_bytes()
            d['evidence'][f.name] = {'sha256': hashlib.sha256(data).hexdigest(), 'data': json.loads(data)}
user = getpass.getuser()
if user != 'zqchen':
    raise SystemExit('unexpected remote account')
def query(cmd):
    result = subprocess.run(cmd, text=True, capture_output=True, timeout=35, check=False)
    return {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}
d['squeue'] = query(['squeue', '-h', '-u', user, '-o', '%i|%j|%P|%T|%R'])
d['squeue']['stdout'] = '\\n'.join(line for line in d['squeue']['stdout'].splitlines() if '|s2t104-1210r1-' in line)
job_ids = {x['data']['job_id'] for name,x in d['evidence'].items() if name.startswith('HELD_')}
for name, x in d['evidence'].items():
    if name.startswith('SBATCH_'):
        job = x['data']['result']['stdout'].strip().split(';',1)[0]
        if job.isdecimal():
            job_ids.add(job)
if job_ids:
    d['sacct'] = query(['sacct','-X','-n','-P','-j',','.join(sorted(job_ids)),
                        '-o','JobIDRaw,JobName%60,Partition,State%32,ExitCode,Start,End,Elapsed,NodeList'])
else:
    accounting = query(['sacct','-X','-n','-P','-S','2026-12-10T00:00:00','-u',user,
                        '-o','JobIDRaw,JobName%60,Partition,State%32,ExitCode,Start,End,Elapsed,NodeList'])
    accounting['stdout'] = '\\n'.join(line for line in accounting['stdout'].splitlines() if '|s2t104-1210r1-' in line)
    d['sacct'] = accounting
print('TEST104_RESULT=' + json.dumps(d, sort_keys=True))
'''
    return decode(remote_python(remote, plan, code, timeout))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("submit", "snapshot"))
    mode = parser.parse_args().mode
    files = c.package_files()
    files["STATIC_SHA256.json"] = c.sha(ROOT / "STATIC_SHA256.json")
    plan = c.read(ROOT / "EXECUTION_PLAN.json")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    audit = ROOT / "operator" / f"{mode}_{stamp}"
    audit.mkdir(mode=0o700, exist_ok=False)
    access = runpy.run_path(str(ACCESS))
    env = dict(os.environ, ECNU_ATRUST_BROWSER="bridge")
    started = c.utc()
    owned, status = False, "failed"
    cleanup = None
    try:
        credentials = access["load_ssh_env"]()
        start = subprocess.run([access["VPN"], "start"], env=env, text=True, capture_output=True, timeout=180)
        owned = "VPN_SESSION_OWNED=1" in start.stdout
        c.receipt(audit / "VPN_START.json", session_owned=owned, returncode=start.returncode)
        c.require(start.returncode == 0, "aTrust split VPN startup failed")
        checked = subprocess.run([access["VPN"], "check"], env=env, text=True, capture_output=True, timeout=90)
        c.receipt(audit / "VPN_CHECK.json", returncode=checked.returncode)
        c.require(checked.returncode == 0, "aTrust split routing check failed")
        remote = access["Remote"](credentials)
        if mode == "submit":
            before = snapshot(remote, plan, files)
            c.receipt(audit / "BEFORE.json", **before)
            c.require(not before["remote_root_exists"] and before["squeue"]["returncode"] == 0 and
                      before["sacct"]["returncode"] == 0 and not before["squeue"]["stdout"].strip() and
                      not before["sacct"]["stdout"].strip(), "attempt root or scheduler records already exist, or lookup failed")
            c.receipt(audit / "DEPLOYED.json", **deploy(remote, plan, files))
            destination = Path(plan["remote_root"])
            code = f"import runpy,sys\nsys.path.insert(0,{str(destination / 'runtime')!r})\n"
            code += f"runpy.run_path({str(destination / 'runtime/submit.py')!r},run_name='__main__')"
            try:
                output = remote_python(remote, plan, code, timeout=900)
                line, = [line for line in output.splitlines() if line.startswith("TEST104_RECEIPT=")]
                c.receipt(audit / "SUBMISSION_RECEIPT.json", **json.loads(line.removeprefix("TEST104_RECEIPT=")))
            finally:
                after = snapshot(remote, plan, files)
                c.receipt(audit / "AFTER.json", **after)
        else:
            after = snapshot(remote, plan, files)
            c.receipt(audit / "SNAPSHOT.json", **after)
        c.require(after["squeue"]["returncode"] == after["sacct"]["returncode"] == 0 and
                  all(after["files"].values()), "scheduler or deployed package snapshot failed")
        status = "pass"
        print(json.dumps({"mode": mode, "audit": str(audit), "remote_utc": after["remote_utc"],
                          "free_bytes": after["free_bytes"], "squeue": after["squeue"]["stdout"],
                          "sacct": after["sacct"]["stdout"]}, ensure_ascii=False), flush=True)
    except Exception as error:
        c.receipt(audit / "STOPPED.json", error_type=type(error).__name__, error=str(error))
        print(f"audit={audit}", file=sys.stderr)
        raise
    finally:
        try:
            if owned:
                cleanup = subprocess.run([access["VPN"], "stop"], env=env, text=True, capture_output=True,
                                         timeout=60).returncode
        finally:
            c.receipt(audit / "LOCAL_OPERATION.json", mode=mode, status=status, started_utc=started,
                      vpn_session_owned=owned, vpn_stop_returncode=cleanup, ssh_helper_sha256=c.sha(ACCESS),
                      **c.identity())


if __name__ == "__main__":
    main()
