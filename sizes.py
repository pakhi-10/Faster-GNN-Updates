"""sizes.py - how big are the PDEBench files we want? Run from the 'our' folder."""
import csv
import shutil
import urllib.request
from pathlib import Path

CSV = Path("PDEBench") / "pdebench" / "data_download" / "pdebench_data_urls.csv"
WANT = {"darcy", "2d_reacdiff", "swe", "ns_incom"}


def size(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
            return int(r.headers.get("Content-Length", 0))
    except Exception:
        return 0


with open(CSV, newline="", encoding="utf-8") as fh:
    rows = [r for r in csv.DictReader(fh) if r["PDE"].lower() in WANT]

totals = {}
for r in rows:
    gb = size(r["URL"]) / 1e9
    key = r["PDE"].lower()
    totals[key] = totals.get(key, 0) + gb
    print(f'{key:12s} {gb:8.2f} GB  {r["Filename"]}')

print()
for k, v in totals.items():
    print(f"{k:12s} total {v:8.1f} GB")
print(f"{'ALL':12s} total {sum(totals.values()):8.1f} GB")
print(f"free disk here: {shutil.disk_usage('.').free / 1e9:.1f} GB")