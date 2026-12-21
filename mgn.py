# mgn.py   python mgn.py convert flag_minimal [outdir]   |   python mgn.py check flag_minimal [outdir]
import sys, os, json, hashlib, random, shutil
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np, h5py
import tensorflow as tf                      # only used to read the TFRecords

LEAF_SIZE = 8      # max mesh nodes per leaf
MAX_DEPTH = 24     # stops runaway splitting if points coincide
SPLITS = ["train", "valid", "test"]

def paths(name, outdir):
    return os.path.join("meshgraphnets", "data", name), os.path.join(outdir, f"{name}.h5")

def read_split(src, meta, split):
    path = os.path.join(src, f"{split}.tfrecord")
    if not os.path.exists(path):
        return
    spec = {k: tf.io.VarLenFeature(tf.string) for k in meta["field_names"]}
    for rec in tf.data.TFRecordDataset(path):
        parsed = tf.io.parse_single_example(rec, spec)
        raw = lambda k: b"".join(parsed[k].values.numpy().tolist())
        out = {}
        for key, f in meta["features"].items():
            arr = np.frombuffer(raw(key), dtype=np.dtype(f["dtype"])).reshape(f["shape"])
            if f["type"] == "static":
                arr = arr[0]
            elif f["type"] == "dynamic_varlen":
                out["length_" + key] = np.frombuffer(raw("length_" + key), dtype=np.int32)
            out[key] = arr
        yield out

def build_tree(pos):
    """Linear 2^d-tree on pos (N,d); every node covers order[start:start+count]."""
    N, d = pos.shape
    K = 2 ** d
    lo, hi = pos.min(0), pos.max(0)
    center0 = (lo + hi) / 2
    half0 = float((hi - lo).max()) / 2 * (1 + 1e-6) + 1e-12
    order = np.arange(N, dtype=np.int32)
    centers, halves, level, parent, start, count, children = [], [], [], [], [], [], []

    def new(center, half, lev, par, s, c):
        centers.append(center); halves.append(half); level.append(lev)
        parent.append(par); start.append(s); count.append(c); children.append([-1] * K)
        return len(centers) - 1

    stack = [new(center0, half0, 0, -1, 0, N)]
    while stack:
        t = stack.pop()
        s, c, lev = start[t], count[t], level[t]
        if c <= LEAF_SIZE or lev >= MAX_DEPTH:
            continue
        seg = order[s:s + c]
        code = ((pos[seg] >= centers[t]) * (1 << np.arange(d))).sum(1)
        order[s:s + c] = seg[np.argsort(code, kind="stable")]
        counts = np.bincount(code, minlength=K)
        off = s
        for k in range(K):
            if counts[k] == 0:
                continue
            sign = np.array([1 if (k >> j) & 1 else -1 for j in range(d)])
            ch = new(centers[t] + sign * halves[t] / 2, halves[t] / 2, lev + 1, t, off, int(counts[k]))
            children[t][k] = ch
            stack.append(ch)
            off += int(counts[k])
    ch = np.array(children, np.int32)
    return dict(order=order, level=np.array(level, np.uint8),
                center=np.array(centers, np.float32), half=np.array(halves, np.float32),
                parent=np.array(parent, np.int32), children=ch,
                start=np.array(start, np.int32), count=np.array(count, np.int32),
                is_leaf=(ch == -1).all(1).astype(np.uint8))

seen = {}
def put(f, g, name, arr, dedup, chunks=None):
    arr = np.ascontiguousarray(arr)
    if dedup:                                    # identical content is stored once, hard-linked
        h = hashlib.blake2b(arr.tobytes(), digest_size=16)
        h.update(repr((arr.shape, str(arr.dtype))).encode())
        key = h.hexdigest()
        if key in seen:
            g[name] = f[seen[key]]
            return
        path = f"shared/{key}"
        seen[key] = path
    else:
        path = f"{g.name}/{name}"
    kw = {}
    if arr.nbytes > 4096:
        kw = dict(compression="gzip", compression_opts=4, shuffle=True, chunks=chunks or True)
    f.create_dataset(path, data=arr, **kw)
    if dedup:
        g[name] = f[path]

def build_dynamic_trees(traj):
    """One tree per timestep. Arrays are concatenated over timesteps.
    tree_node_offsets[t]:tree_node_offsets[t+1] = slice of timestep t in the per-tree-node arrays;
    node_offsets[t]:node_offsets[t+1] = slice of timestep t in 'order'.
    parent / children / start hold indices LOCAL to their own tree."""
    pm = traj["mesh_pos"]
    pos_all = pm.reshape(-1, pm.shape[-1])
    lengths = traj["length_mesh_pos"].astype(np.int64)
    assert lengths.sum() == len(pos_all), "length_mesh_pos does not match mesh_pos"
    node_off = np.concatenate([[0], np.cumsum(lengths)])
    parts = [build_tree(pos_all[node_off[t]:node_off[t + 1]]) for t in range(len(lengths))]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["tree_node_offsets"] = np.concatenate(
        [[0], np.cumsum([len(p["level"]) for p in parts])]).astype(np.int64)
    out["node_offsets"] = node_off
    return out

def convert(name, outdir):
    MAX_TRAJ = int(os.environ.get("MAX_TRAJ", 10**9))
    src, dst = paths(name, outdir)
    meta = json.load(open(os.path.join(src, "meta.json")))
    os.makedirs(outdir, exist_ok=True)
    src_gb = sum(os.path.getsize(os.path.join(src, x)) for x in os.listdir(src)) / 1e9
    free_gb = shutil.disk_usage(outdir).free / 1e9
    print(f"source {src_gb:.2f} GB | free on output drive {free_gb:.2f} GB")
    if free_gb < src_gb * 1.3:
        sys.exit("Not enough free space for worst-case output. Free space or pass another outdir.")
    with h5py.File(dst, "w") as f:
        f.attrs["meta_json"] = json.dumps(meta)
        f.attrs["leaf_size"] = LEAF_SIZE
        f.attrs["tree_space"] = "mesh_pos"
        for split in SPLITS:
            n = 0
            for i, traj in enumerate(read_split(src, meta, split)):
                if i >= MAX_TRAJ: break
                if split not in f:
                    f.create_group(split)
                g = f[split].create_group(f"{i:05d}")
                for key, arr in traj.items():
                    ftype = meta["features"].get(key, {"type": "static"})["type"]
                    chunks = (1,) + arr.shape[1:] if ftype == "dynamic" else None
                    put(f, g, key, arr, dedup=(ftype == "static"), chunks=chunks)
                tg = g.create_group("tree")
                dynamic = "length_mesh_pos" in traj
                trees = build_dynamic_trees(traj) if dynamic else build_tree(traj["mesh_pos"])
                for key, arr in trees.items():
                    put(f, tg, key, arr, dedup=not dynamic)
                tg.attrs["per_timestep"] = dynamic
                n = i + 1
                if n % 100 == 0:
                    print(f"  {split} {n}", flush=True)
            print(split, n, "trajectories")
    print("output GB:", round(os.path.getsize(dst) / 1e9, 2))

def check_tree(t, pos):
    order, start, count = t["order"][()], t["start"][()], t["count"][()]
    children, center, half = t["children"][()], t["center"][()], t["half"][()]
    leaf, level = t["is_leaf"][()].astype(bool), t["level"][()]
    assert np.array_equal(np.sort(order), np.arange(len(pos)))
    assert count[leaf].sum() == len(pos)
    assert (level[leaf & (count > LEAF_SIZE)] >= MAX_DEPTH).all()
    for n in np.where(leaf)[0]:
        pts = pos[order[start[n]:start[n] + count[n]]]
        assert (np.abs(pts - center[n]) <= half[n] * (1 + 1e-4) + 1e-9).all()
    for n in np.where(~leaf)[0]:
        ks = children[n][children[n] >= 0]
        ks = ks[np.argsort(start[ks])]
        assert start[ks][0] == start[n] and count[ks].sum() == count[n]
        assert (start[ks][1:] == (start[ks] + count[ks])[:-1]).all()

def check_any_tree(tg, traj):
    if "length_mesh_pos" not in traj:
        return check_tree(tg, traj["mesh_pos"])
    pm = traj["mesh_pos"]
    pos_all = pm.reshape(-1, pm.shape[-1])
    node_off, tn = tg["node_offsets"][()], tg["tree_node_offsets"][()]
    T = len(node_off) - 1
    for t in sorted({0, T // 2, T - 1}):
        sl, ns = slice(tn[t], tn[t + 1]), slice(node_off[t], node_off[t + 1])
        sub = {k: tg[k][sl] for k in
               ("level", "center", "half", "parent", "children", "start", "count", "is_leaf")}
        sub["order"] = tg["order"][ns]
        check_tree(sub, pos_all[ns])

def check(name, outdir):
    src, dst = paths(name, outdir)
    meta = json.load(open(os.path.join(src, "meta.json")))
    random.seed(0)
    with h5py.File(dst, "r") as f:
        for split in SPLITS:
            if split not in f:
                continue
            n = len(f[split])
            idx = set([0, 1, n - 1] + random.sample(range(n), min(n, 20)))
            cnt = 0
            for i, traj in enumerate(read_split(src, meta, split)):
                cnt += 1
                if i in idx:
                    g = f[split][f"{i:05d}"]
                    for k, a in traj.items():
                        assert np.array_equal(g[k][()], a), (split, i, k)
                    check_any_tree(g["tree"], traj)
            assert cnt == n, f"{split}: {cnt} records vs {n} groups"
            print(split, "OK:", len(idx), "trajectories checked, tree invariants hold")

if __name__ == "__main__":
    out = sys.argv[3] if len(sys.argv) > 3 else "converted"
    {"convert": convert, "check": check}[sys.argv[1]](sys.argv[2], out)