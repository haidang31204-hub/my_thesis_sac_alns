# End-to-end training of DSAC and the GAT encoder on a GPU

This is an additional experiment (`../docs/gat.md` section 8). Unlike `frozen_gat`, the encoder keeps training on the
critic loss, which makes each update much more expensive; it was run on Google Colab GPUs. The training code is in
this folder and reuses `GAT/` and `sacd/` without changes.

## What the training machine needs

Only what training uses: the customer library (coordinates, distance and time matrices, time windows), the pretrained
encoder checkpoint used for initialisation, and a reduced copy of `pool.json` and `stage1_cache.pkl` that contains
only the training and validation instances. `python -m e2e.data --out_dir <folder>` writes that reduced copy; the
eight real test days, the daily transaction files, the GAT data and all logs and results stay on the local machine.
`e2e.data.load_trainval` loads the reduced pool without the transaction files and gives exactly the same 340
instances as the full loader.

The data are derived from company records. Upload them only with permission, keep the cloud folder private and delete
it when the experiment is finished.

## Preparing a bundle

Copy the code folder without logs, results, data, checkpoints and caches; add the initial encoder checkpoint and the
customer library; write the reduced pool into the bundle's `data/` folder with `e2e.data`; compress the bundle and
upload it to cloud storage. The bundle is about 35 MB.

## Running on Colab

1. Choose a GPU runtime, mount the cloud drive, unpack the bundle and install the few missing packages (PyYAML,
   pandas, TensorBoard); Colab already provides Python and PyTorch. Work from the `SAC-ALNS` folder of the bundle.
2. **Benchmark** with `e2e.train --bench`. It reports the time per update and an estimate of the hours needed for
   100k steps at several update intervals. The estimate is optimistic because the graph cache hit rate is higher with
   the small benchmark buffer. Use it to choose the batch size and update interval.
3. **Smoke test** with `e2e.train --smoke` after every change of the bundle. It goes through learning, both
   evaluation modes and checkpoint saving in a few minutes.
4. **Train** with `e2e.train --seed <k> --cuda`. Pointing `--log_root` at the mounted drive writes logs and
   checkpoints there directly; every 5,000 steps the run also saves the replay buffer and the solution store, so it
   can be resumed.
5. **Resume** after a disconnect with `--resume_run <run folder>`. At most the steps since the last save are lost.

Several seeds can run in parallel in separate notebooks, each unpacking the bundle into its own folder. Free and paid
Colab sessions are limited in time and compute units; keep that in mind when planning long runs.

## After training

Copy the run folder back to `logs/e2e_gat/`. `eval.csv` has the same columns as a DSAC run. The fine-tuned encoder is
exported inside each checkpoint folder (`encoder/`) in the GAT checkpoint format, so the policy is evaluated on the
real days with the standard `sacd.evaluate --mode frozen_gat`, giving the checkpoint folder as `--checkpoint` and its
`encoder/` subfolder as `--gat_checkpoint`.

`sacd.diag_input` does not support end-to-end runs, because their replay buffer stores a solution reference instead
of the embedding.
