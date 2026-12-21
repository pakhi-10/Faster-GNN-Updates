import os, shutil, h5py
def dir_gb(p):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs) / 1e9

for n in ["flag_simple", "flag_minimal", "cylinder_flow", "sphere_simple", "deforming_plate"]:
    raw = os.path.join("meshgraphnets", "data", n)
    h5p = os.path.join("converted", n + ".h5")
    line = f"{n:15s} raw: {dir_gb(raw):6.2f} GB" if os.path.isdir(raw) else f"{n:15s} raw: gone  "
    if os.path.exists(h5p):
        try:
            with h5py.File(h5p, "r") as f:
                parts = []
                for s in ("train", "valid", "test"):
                    if s in f:
                        first = next(iter(f[s]))
                        parts.append(f"{s}={len(f[s])}" + ("+tree" if "tree" in f[s][first] else " NO-TREE"))
            line += f" | h5 {os.path.getsize(h5p)/1e9:.2f} GB  " + " ".join(parts)
        except OSError:
            line += f" | h5 {os.path.getsize(h5p)/1e9:.2f} GB, busy (still being written?)"
    elif os.path.isdir(os.path.join("converted", n)):
        line += " | only old converted folder (no quadtree)"
    else:
        line += " | NOT CONVERTED"
    print(line)

p = os.path.join("converted", "sfem.h5")
if os.path.exists(p):
    try:
        with h5py.File(p, "r") as f:
            first = next(iter(f["train"]))
            print(f"sfem: h5 {os.path.getsize(p)/1e9:.2f} GB, train={len(f['train'])}, "
                  f"{'has tree' if 'tree' in f['train'][first] else 'NO tree yet'}")
    except OSError:
        print("sfem: file busy")
else:
    print("sfem: no converted\\sfem.h5")
print("free on C: %.1f GB" % (shutil.disk_usage(".").free / 1e9))