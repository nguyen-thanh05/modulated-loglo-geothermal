# Modulated LOGLO-FNO geothermal surrogate

Standalone training and evaluation code for autoregressive geothermal reservoir surrogates on the heterogeneous dataset. The proposed model is **Modulated LOGLO-FNO**, trained with a rollout-aware composite objective (weighted MSE + H1 + mass-balance + radial spectral loss, with pushforward). Vanilla LOGLO-FNO, FNO, U-FNO, and U-Net are included as baselines.

This directory is self-contained. Move it anywhere and run `git init` when you want a repository.

## Install

Locally, use the existing Anaconda environment named `torch`:

```bash
conda activate torch
pip install -e .
```

On the cluster, use the existing `.torch` venv (already has CUDA PyTorch):

```bash
module load python/3.11
module load cuda
source /home/thanh2/projects/def-juliana2/thanh2/.torch/bin/activate
pip install -e .
```

## Data

Point `data.path` in each YAML config at the heterogeneous `.npy` stack. The default `../dataset_v3_hetero/` works while this folder sits next to that dataset. After you move the code, edit that one field.

Required files:

- `all_temp_formation.npy`, `all_temp_frac.npy`
- `all_pres_formation.npy`, `all_pres_frac.npy`
- `all_action.npy`
- `all_por_matrix.npy`, `all_por_frac.npy`
- `all_perm_matrix.npy`, `all_perm_frac.npy`
- `all_energyrate_bhp.npy` (9 BHPs + 7 producer energy rates; loaded for every config)

Train trajectories are indices `0–299`. Held-out test trajectories are `350–399`.

## Train

```bash
python training/train.py --config configs/modulated_loglo.yml --seed 42
```

Auxiliary-head variant (fields + well BHP/energy):

```bash
python training/train.py --config configs/modulated_loglo_aux.yml --seed 42
```

Configs under `configs/` are the full composite objective. `configs/mse_only/` disables H1, MBE, spectral loss, and pushforward. `configs/loss_ablation/` leaves one term out of Modulated LOGLO-FNO.

## HPC

From the repo root on the cluster:

```bash
python slurm/launch.py --models modulated_loglo --seeds '{"modulated_loglo":"42"}' --dry-run
python slurm/launch.py --models modulated_loglo_aux --seeds '{"modulated_loglo_aux":"42"}' --dry-run
python slurm/launch_mse_only.py --dry-run
python slurm/launch_loss_ablation.py --dry-run
```

`slurm/train.sh` cds to this repo, writes logs to `logs/`, and activates `.torch`. Edit account, GPU type, or the venv path only if those differ on your cluster.

## Evaluate

Autoregressive rollouts (relative L2, RMSE, absolute error):

```bash
python eval/rollout.py --checkpoint-root /path/to/checkpoints/new_lr
python eval/plot_rollouts.py
```

`--checkpoint-root` looks for `<root>/seed<seed>/<basename(final_path)>`, matching the existing `new_lr` layout. Weights default to the `ema_model` key.

Auxiliary-head rollouts (fields plus 9 BHP and 7 energy-rate timeseries):

```bash
python eval/rollout_aux.py --checkpoint-root /path/to/checkpoints --seed 42
```

## Five-year experiments

The five-year configs are in `configs/five_year/`. They use a separate packed dataset, checkpoint directory, W&B project, and evaluator. The three-year commands above continue to use the 156-step dataset and the BHP/energy head.

### Pack the data

Run the packer once per dataset build from the repository root. It needs `h5py`, the processed CMG directory, and the parent directory of the matching `training/` and `testing/` SR3 files.

```bash
python -m util.pack_five_year --source D:/dataset_v2.5_hetero_5years/processed_dataset --sr3-root D:/dataset_v2.5_hetero_5years --output ../dataset_v2.5_hetero_5years/processed_dataset_loglo_5yr
```

Add `--dry-run` to check source headers, sample IDs, completions, and SR3 paths. A full pack writes about 198 GB into a sibling staging directory and publishes it after verification. The result contains physical `float32` arrays in `(K, I, J)` order and dense signed well-rate grids for the completed cells. The packer requires a new output path. A failed run leaves its staging directory separate from the published path.

The auxiliary file contains nine BHPs (kPa), seven producer surface temperatures (°C), and seven producer surface enthalpies (J/kg) at each report. BHP uses all nine wells. Surface supervision and error scoring use producers flowing over the preceding interval. The evaluator reports zero surface temperature and enthalpy at shut-ins and includes the flow mask. Surface normalization is fitted on training rows only, with flowing observations for the surface quantities.

### Train and size Slurm jobs

Copy the packed `processed_dataset_loglo_5yr/` directory (about 198 GB) to storage accessible from the compute nodes, and set `data.path` in both five-year configs to that location. Both variants use the same 785 training trajectories and 86 validation trajectories, grouped by schedule. Training runs for 2,000 epochs at batch size four, for 394,000 optimizer updates. The official test split has 281 trajectories.

```bash
python training/train.py --config configs/five_year/modulated_loglo_5yr.yml --seed 42
python training/train.py --config configs/five_year/modulated_loglo_aux_5yr.yml --seed 42
```

Each training invocation runs one segment and saves a checkpoint for the next job. The configs start at 182 epochs per segment, which gives 11 jobs per model and seed at roughly the three-year optimizer-step count per job. Before submitting those chains, submit a benchmark for each model from the cluster login node.

```bash
python slurm/launch.py --models modulated_loglo_5yr,modulated_loglo_aux_5yr --seeds '{}' --benchmark
```

The benchmark uses the training GPU allocation and times an epoch at maximum pushforward depth and a validation pass. In `logs/*_benchmark_*.out`, find the suggested `training.epochs_per_run` for a 10-hour budget within the job's 11-hour-55-minute limit. Set that value separately in each config. The launcher rounds up `num_epochs / epochs_per_run` to determine how many jobs to chain.

```bash
python slurm/launch.py --models modulated_loglo_5yr,modulated_loglo_aux_5yr --seeds '{}' --dry-run
```

An empty seed map selects seed 42 for both models. Remove `--dry-run` to submit the chains.

### Evaluate

```bash
python eval/rollout_5yr.py --config configs/five_year/modulated_loglo_5yr.yml --seed 42
python eval/rollout_5yr.py --config configs/five_year/modulated_loglo_aux_5yr.yml --seed 42
```

Each command runs a 260-step autoregressive forecast for every official test row. Results go to `evaluation_results/five_year/<config>/seed<seed>/metrics.npz` with sample IDs and target report times. The auxiliary output includes predictions, simulator values, per-well errors and RMSE, and the producer flow mask. Use `--start-index`, `--end-index`, and a separate `--output-root` for a smaller check.
