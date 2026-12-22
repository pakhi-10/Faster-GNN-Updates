## Status (update before ending a session)
Done: Inspected converted/cylinder_flow.h5 layout. Top groups shared/test/train/valid; train=1000, valid=100, test=100 samples. Each sample has mesh_pos (N,2), cells (Nt,3), node_type (N,1), velocity (600,N,2), pressure (600,N,1), tree/ quadtree. N varies ~733-2057 per sample. shared/ holds 14392 deduped mesh topology arrays. Step 1 complete: added read-only loader data_loader.py (mesh_pos, cells, node_type, velocity only; no pressure/tree), computed train normalization stats for velocity and velocity_delta from train/00000..00049 (50 trajectories) saved to sidecar norm_stats.json (refuses writes inside converted/), added test_data_loader.py (6/6 passing). Verified train/00000: velocity (600,1876,2) float32, cells (3518,3) int32, node_type (1876,1) int32, unique node_type [0, 4, 5, 6] (counts [1642, 17, 17, 200]). Verified across first 50 train, all 100 valid, all 100 test: unique node_type=[0, 4, 5, 6], N=[1748, 2057], no NaNs/infs. Stats: velocity mean=[0.394377, 0.001084] std=[0.381367, 0.096027] (n=56502600); velocity_delta mean=[-0.000219, 1.966e-6] std=[0.004890, 0.003565] (n=56408429). Revised-plan alignment for step 1: loader excludes pressure/tree (flat model, cells-only edges, no padding; edges built in step 2); target is velocity_delta=velocity[t+1]-velocity[t] with output (N,2); inputs/targets normalized with train stats saved to sidecar JSON (not h5).
Working on: (none)
Known problems: (none)
Next step: Step 2 — build undirected deduped mesh edges once from cells (flat, no tree edges, no padding), implement batching without padding, and add a test (and edge-feature normalization stats if needed for step 3).

Data loader
Open h5 via h5py, read-only; never write to converted/.
Per trajectory (sample): build mesh edges once from cells (undirected, deduped). No tree edges. No padding.
Node features at timestep t: velocity[t] (2) + one-hot node_type.
Edge features: relative mesh_pos (pos[dst]-pos[src]) + distance.
Train pairs: (t, t+1); target = velocity[t+1] - velocity[t], output (N,2).
Add Gaussian noise std 0.02 to velocity of normal nodes at t; correct the target for the added noise.
Loss computed on normal + outflow nodes only (per node_type).
Normalize inputs and targets using train-set statistics; apply same stats to valid/test. Save stats to sidecar JSON (not h5).
Split: use file's train/valid/test groups as-is.
4-layer flat GNN
Input projection: node features → width 64; edge features → width 64.
4 message-passing layers (width 64), residual connections, no tree edges.
Readout per node: MLP 64 → 2 predicting velocity delta.
Train on (t,t+1) pairs; teacher forcing across the 600-timestep sequence.
Incremental test (must match full recomputation within 1e-5)
Cache every layer's embeddings.
Perturb a few input nodes; update only the affected k-hop region.
Compare against full recomputation on the perturbed input; max abs diff ≤ 1e-5.
Training sequence
Overfit one trajectory first.
Then train on 50 trajectories.
Stepwise plan (each with a test)
Read-only loader for one trajectory + normalization stats from train → test shapes/dtypes.
Build edges once from cells; batch without padding → test edge validity and mask-free batching.
Single forward of 4-layer GNN width 64 → test output shape (N,2).
Incremental k-hop update vs full recomputation → test ≤ 1e-5.
Training loop with noise + target correction + normal/outflow loss → test loss decreases on one trajectory overfit.
Train on 50 trajectories, eval on valid.