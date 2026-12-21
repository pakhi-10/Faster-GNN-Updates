# check_sfem.py
import os, random, posixpath, h5py, numpy as np, torch

SRC = r"sfem\Pytorch_Geometric_Files\processed"
random.seed(0)

with h5py.File(r"converted\sfem.h5", "r") as f:
    for split in ["train", "val"]:
        data, slices = torch.load(os.path.join(SRC, f"{split}_data.pt"),
                                  weights_only=False, mmap=True)[:2]
        data = data if isinstance(data, dict) else data.to_dict()
        n = len(slices["pos"]) - 1
        assert len(f[split]) == n, f"{split}: {len(f[split])} groups vs {n} graphs"

        idx = sorted(set([0, 1, n - 2, n - 1] + random.sample(range(n), 300)))
        for i in idx:
            g = f[split][f"{i:06d}"]
            for k in ["x", "y", "y_original", "pos", "sdf", "norm"]:
                s0, s1 = int(slices[k][i]), int(slices[k][i + 1])
                assert np.array_equal(g[k][()], data[k][s0:s1].numpy()), (split, i, k)
            for k in ["face", "edge_index"]:
                s0, s1 = int(slices[k][i]), int(slices[k][i + 1])
                src = data[k][:, s0:s1].numpy().astype(np.int32)
                assert np.array_equal(g[k][()], src), (split, i, k)
            nm = data["normalizer"][i]
            for k in ["mean", "std", "eps"]:
                ref = torch.as_tensor(getattr(nm, k)).numpy().astype(np.float32)
                assert np.array_equal(g["normalizer"][k][()], ref), (split, i, k)
            stem = posixpath.basename(data["file_path"][i]).rsplit(".", 1)[0]
            assert g.attrs["source_file"] == stem, (split, i)
        print(split, "OK:", len(idx), "samples checked")