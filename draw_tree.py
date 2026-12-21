# draw_tree.py
import h5py
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

with h5py.File("converted/cylinder_flow.h5", "r") as f:
    traj = f["train"][next(iter(f["train"]))]
    pos = traj["mesh_pos"][:]
    c, h = traj["tree/center"][:], traj["tree/half"][:]
    leaf = traj["tree/is_leaf"][:].astype(bool)

fig, ax = plt.subplots(figsize=(10, 4))
for (x, y), hh in zip(c[leaf], h[leaf]):
    ax.add_patch(Rectangle((x - hh, y - hh), 2 * hh, 2 * hh,
                           fill=False, lw=0.4, ec="tab:blue"))
ax.scatter(pos[:, 0], pos[:, 1], s=2, c="k")
ax.set_xlim(pos[:, 0].min(), pos[:, 0].max())
ax.set_ylim(pos[:, 1].min(), pos[:, 1].max())
ax.set_aspect("equal")
ax.set_title("cylinder_flow: mesh nodes and quadtree leaves (≤ 8 nodes each)")
plt.savefig("cylinder_quadtree.png", dpi=200, bbox_inches="tight")