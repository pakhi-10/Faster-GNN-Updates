# python sfem_tree.py add     then     python sfem_tree.py check
import sys, random, hashlib, h5py
from mgn import build_tree, check_tree

H5 = r"converted\sfem.h5"

def write(tg, k, arr):
    kw = dict(compression="gzip", compression_opts=4, shuffle=True) if arr.nbytes > 4096 else {}
    tg.create_dataset(k, data=arr, **kw)

def add():
    built = {}                                   # hash of node positions -> path of its tree group
    with h5py.File(H5, "a") as f:
        for split in ("train", "val"):
            names = list(f[split])
            for i, name in enumerate(names):
                g = f[split][name]
                pos = g["pos"][()]
                key = hashlib.blake2b(pos.tobytes(), digest_size=16).hexdigest()
                if "tree" in g:                  # already done (safe to re-run)
                    built.setdefault(key, g["tree"].name)
                    continue
                if key in built:
                    g["tree"] = f[built[key]]    # same mesh: link, don't rebuild
                else:
                    tg = g.create_group("tree")
                    for k, arr in build_tree(pos).items():
                        write(tg, k, arr)
                    built[key] = tg.name
                if i % 2000 == 0:
                    print(split, i, "/", len(names), flush=True)

def check():
    random.seed(0)
    with h5py.File(H5, "r") as f:
        for split in ("train", "val"):
            names = list(f[split])
            assert all("tree" in f[split][n] for n in names), "some samples have no tree"
            for n in random.sample(names, 300) + [names[0], names[-1]]:
                g = f[split][n]
                check_tree(g["tree"], g["pos"][()])
            print(split, "OK: every sample has a tree, 302 checked and valid")

{"add": add, "check": check}[sys.argv[1]]()