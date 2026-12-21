"""
run_dynamic.py - download -> convert -> check, one dataset after another.
Run from C:\\Users\\pakhi\\Desktop\\our with the same python you use for mgn.py:
    python run_dynamic.py
You can stop it (Ctrl+C) and start it again: finished datasets are skipped and
an interrupted download resumes.
"""
import subprocess
import sys
from pathlib import Path

DATASETS = ["sphere_dynamic", "flag_dynamic", "sphere_dynamic_sizing", "flag_dynamic_sizing"]
DELETE_RAW_AFTER_CHECK = True   # True = delete the raw .tfrecord files once the check passed
RAW_FILES = ["meta.json", "train.tfrecord", "valid.tfrecord", "test.tfrecord"]


def run(*args):
    return subprocess.run([sys.executable, *args]).returncode


status = {}
for name in DATASETS:
    print(f"\n################ {name} ################", flush=True)
    marker = Path("converted") / f"{name}.ok"
    raw = Path("meshgraphnets") / "data" / name
    if marker.exists():
        status[name] = "already done"
        continue
    if run("download_dynamic.py", name) != 0:
        status[name] = "DOWNLOAD did not complete (not hosted, no disk space, or failed)"
        continue
    if run("mgn.py", "convert", name) != 0:
        status[name] = "CONVERSION failed"
        continue
    if run("mgn.py", "check", name) != 0:
        status[name] = "CHECK failed (raw files kept)"
        continue
    marker.write_text("ok")
    status[name] = "converted and checked"
    if DELETE_RAW_AFTER_CHECK:
        for f in RAW_FILES:
            (raw / f).unlink(missing_ok=True)
        status[name] += ", raw deleted"

print("\n================ SUMMARY ================")
for k, v in status.items():
    print(f"{k:24s} {v}")