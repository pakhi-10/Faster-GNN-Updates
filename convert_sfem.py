# convert_sfem.py
import os, h5py, hashlib, posixpath, numpy as np, torch

KEEP_NORMALIZER = True
SRC = r"sfem\Pytorch_Geometric_Files\processed"
DST = r"converted\sfem.h5"
os.makedirs("converted", exist_ok=True)

seen = {}          # content hash -> dataset path in /shared
stats = {"stored": 0, "linked": 0, "bytes_saved": 0}

def put(f, g, name, arr):
    """Write arr into group g as `name`; if identical content exists, hard-link it."""
    if arr.dtype == np.float64: arr = arr.astype(np.float32)
    if arr.dtype == np.int64:
        assert arr.size == 0 or arr.max() < 2**31
        arr = arr.astype(np.int32)
    h = hashlib.blake2b(arr.tobytes(), digest_size=16)
    h.update(str((arr.shape, arr.dtype)).encode())
    key = h.hexdigest()
    if key in seen:
        g[name] = f[seen[key]]                     # hard link, no new data
        stats["linked"] += 1; stats["bytes_saved"] += arr.nbytes
    else:
        path = f"shared/{key}"
        kw = dict(compression="gzip", compression_opts=4) if arr.nbytes > 4096 else {}
        f.create_dataset(path, data=arr, **kw)
        seen[key] = path
        g[name] = f[path]
        stats["stored"] += 1

def tensor_attrs(obj):
    out = {}
    for k, v in vars(obj).items():
        if torch.is_tensor(v): out[k] = v.detach().cpu().numpy()
        elif isinstance(v, np.ndarray): out[k] = v
        elif isinstance(v, (int, float)): out[k] = np.asarray(v, dtype=np.float32)
    return out

ARRAY_KEYS = ["x", "y", "y_original", "pos", "sdf", "norm"]

with h5py.File(DST, "w") as f:
    for split in ["train", "val"]:
        data, slices = torch.load(os.path.join(SRC, f"{split}_data.pt"),
                                  weights_only=False, mmap=True)[:2]
        data = data if isinstance(data, dict) else data.to_dict()
        n = len(slices["pos"]) - 1
        print(split, n, "graphs")

        if KEEP_NORMALIZER and split == "train":
            for k, v in tensor_attrs(data["normalizer"][0]).items():
                print("  normalizer attr:", k, v.shape, v.dtype)

        grp = f.create_group(split)
        for i in range(n):
            stem = posixpath.basename(data["file_path"][i]).rsplit(".", 1)[0]
            g = grp.create_group(f"{i:06d}")
            g.attrs["source_file"] = stem
            sp = [int(slices["pos"][i]), int(slices["pos"][i + 1])]
            num_nodes = sp[1] - sp[0]

            for k in ARRAY_KEYS:
                s0, s1 = int(slices[k][i]), int(slices[k][i + 1])
                put(f, g, k, data[k][s0:s1].numpy())
            for k in ["face", "edge_index"]:
                s0, s1 = int(slices[k][i]), int(slices[k][i + 1])
                a = data[k][:, s0:s1].numpy()
                assert a.max() < num_nodes, f"{split} {i} {k}: indices not local"
                put(f, g, k, a)

            if KEEP_NORMALIZER:
                ng = g.create_group("normalizer")
                for k, v in tensor_attrs(data["normalizer"][i]).items():
                    put(f, ng, k, v)

            if i % 2000 == 0:
                print(f"  {split} {i}/{n}  stored={stats['stored']} linked={stats['linked']}", flush=True)

print(stats, "| saved GB via dedup:", round(stats["bytes_saved"] / 1e9, 2))
print("output GB:", round(os.path.getsize(DST) / 1e9, 2))