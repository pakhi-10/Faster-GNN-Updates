# verify_all.py
import glob, os, h5py

def audit(path):
    total = with_tree = 0
    missing = []

    def visit(name, obj):
        nonlocal total, with_tree
        parts = name.split("/")
        if not isinstance(obj, h5py.Group) or "tree" in parts or "shared" in parts or "normalizer" in parts:
            return
        if not any(isinstance(c, h5py.Dataset) for c in obj.values()):
            return
        total += 1
        if "tree" in obj:
            with_tree += 1
        elif len(missing) < 3:
            missing.append(name)

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    return total, with_tree, missing

for p in sorted(glob.glob("converted/**/*.h5", recursive=True)):
    t, w, m = audit(p)
    gb = os.path.getsize(p) / 1e9
    print(f"{'OK ' if t == w else 'BAD'} {p}  {gb:.2f} GB  {w}/{t} samples have a tree", m or "")