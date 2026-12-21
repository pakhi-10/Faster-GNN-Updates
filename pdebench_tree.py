"""
pdebench_tree.py - build one quadtree for the grid of a PDEBench .h5 file and
write it to converted/pdebench_<name>.h5 (the big source file is NOT copied).
  python pdebench_tree.py raw_pdebench\\2D\\diffusion-reaction\\2D_diff-react_NA_NA.h5
"""
import sys
from pathlib import Path

import h5py
import numpy as np

from mgn import build_tree, LEAF_SIZE   # reuse the same tree builder

src = Path(sys.argv[1])
out = Path("converted") / f"pdebench_{src.stem}.h5"
out.parent.mkdir(exist_ok=True)

with h5py.File(src, "r") as f:
    print("datasets in file:", {k: f[k].shape for k in f.keys()})
    axes = [np.asarray(f[k]) for k in sorted(f.keys())
            if k.endswith("-coordinate") and not k.startswith("t-")]
    if not axes:
        raise SystemExit("No x/y coordinate arrays found; paste the line above and I'll adapt this.")

grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(axes))
tree = build_tree(grid.astype(np.float64))
with h5py.File(out, "w") as g:
    g.attrs["source_file"] = str(src)
    g.attrs["leaf_size"] = LEAF_SIZE
    g.attrs["grid_shape"] = [len(a) for a in axes]
    g.attrs["tree_space"] = "grid coordinates"
    tg = g.create_group("tree")
    for k, v in tree.items():
        tg.create_dataset(k, data=v, compression="gzip")
print("grid points:", len(grid), "tree nodes:", len(tree["level"]), "->", out)