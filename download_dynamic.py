"""
download_dynamic.py - download MeshGraphNets raw datasets (resumable).
  python download_dynamic.py sphere_dynamic
Files go to meshgraphnets\\data\\<dataset>\\ , which is where mgn.py reads them.
Exit code 0 = everything downloaded; 1 = something was skipped or failed.
"""
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://storage.googleapis.com/dm-meshgraphnets"
FILES = ["meta.json", "valid.tfrecord", "test.tfrecord", "train.tfrecord"]
OUT = Path("meshgraphnets") / "data"
CONVERT_FACTOR = 1.3   # mgn.py needs this many times the raw size free in order to convert


def remote_size(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            return int(r.headers["Content-Length"])
    except urllib.error.HTTPError as e:
        print(f"   {url.split('/')[-2]}/{url.split('/')[-1]}: HTTP {e.code}")
        return None


def fetch(url, dest, total):
    for attempt in range(1, 31):
        have = dest.stat().st_size if dest.exists() else 0
        if have == total:
            return True
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=60) as r:
                resume = have > 0 and r.status == 206
                done = have if resume else 0
                last = done
                with open(dest, "ab" if resume else "wb") as out:
                    while chunk := r.read(1 << 20):
                        out.write(chunk)
                        done += len(chunk)
                        if done - last > 500 * 1024 * 1024:
                            print(f"   {dest.name}: {done / 1e9:.1f} / {total / 1e9:.1f} GB", flush=True)
                            last = done
        except Exception as e:
            print(f"   connection problem ({e}); retry {attempt}/30", flush=True)
    return dest.exists() and dest.stat().st_size == total


if len(sys.argv) < 2:
    sys.exit("usage: python download_dynamic.py <dataset> [<dataset> ...]")

OUT.mkdir(parents=True, exist_ok=True)
all_ok = True
for name in sys.argv[1:]:
    print(f"\n== {name} ==")
    sizes = {f: remote_size(f"{BASE}/{name}/{f}") for f in FILES}
    if any(s is None for s in sizes.values()):
        print("   not available on the server, skipping")
        all_ok = False
        continue
    total = sum(sizes.values())
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    already = sum((d / f).stat().st_size for f in FILES if (d / f).exists())
    free = shutil.disk_usage(OUT).free / 1e9
    need = (total - already) / 1e9
    print(f"   total {total / 1e9:.1f} GB, still to download {need:.1f} GB, free disk {free:.1f} GB")
    if free < need + CONVERT_FACTOR * total / 1e9:
        print("   NOT ENOUGH DISK SPACE to download and then convert, skipping")
        all_ok = False
        continue
    for f in FILES:
        print(f"   downloading {f}", flush=True)
        if not fetch(f"{BASE}/{name}/{f}", d / f, sizes[f]):
            print("   FAILED, run again to resume")
            all_ok = False
            break

sys.exit(0 if all_ok else 1)