import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from training.constants import TEST_INDEX, TRAIN_INDEX
from training.dataset import ARDataset
from training.five_year_dataset import ROLLOUT_STEPS, FiveYearDataset, FiveYearValidation
from training.utils import seed_worker
from util.five_year_schema import PACK_FORMAT, SURFACE_MODEL


@dataclass
class DataBundle:
    dataset: ARDataset
    train_loader: DataLoader
    test_loader: DataLoader
    loader_gen: torch.Generator
    validation_plot_loader: Optional[DataLoader] = None


def build_data_loaders(run_config):
    data_path = run_config.data.path
    k_max = run_config.training.pushforward_k_max

    if run_config.data.format == PACK_FORMAT:
        if run_config.model.type not in ('modulated_loglo', SURFACE_MODEL):
            raise ValueError(f'{PACK_FORMAT} does not support {run_config.model.type}')
        dataset = FiveYearDataset(data_path, 'training', k_max=k_max,
                                  surface_aux=run_config.model.type == SURFACE_MODEL)
        train_ds = torch.utils.data.Subset(dataset, dataset.train_indices)
        validation_ds = FiveYearValidation(dataset)
        print(f'Dataset: {len(train_ds)} training and {len(dataset.validation_indices)} validation '
              f'trajectories, {dataset.n_timesteps} weekly transitions')
        loaders = _make_loaders(run_config, dataset, train_ds, validation_ds, validation_fixed=True)
        if run_config.logging.writer and run_config.logging.log_validation_plots:
            loaders.validation_plot_loader = DataLoader(
                FiveYearValidation(dataset, steps=ROLLOUT_STEPS),
                batch_size=run_config.training.test_batch_size,
                generator=torch.Generator().manual_seed(42),
            )
        return loaders
    if run_config.data.format != 'legacy' or run_config.model.type == SURFACE_MODEL:
        raise ValueError(f'Unsupported data format {run_config.data.format!r} for {run_config.model.type}')

    dataset = ARDataset(
        np.load(os.path.join(data_path, 'all_temp_formation.npy')),
        np.load(os.path.join(data_path, 'all_temp_frac.npy')),
        np.load(os.path.join(data_path, 'all_pres_formation.npy')),
        np.load(os.path.join(data_path, 'all_pres_frac.npy')),
        np.load(os.path.join(data_path, 'all_action.npy')),
        np.load(os.path.join(data_path, 'all_por_matrix.npy')),
        np.load(os.path.join(data_path, 'all_por_frac.npy')),
        np.load(os.path.join(data_path, 'all_perm_matrix.npy')),
        np.load(os.path.join(data_path, 'all_perm_frac.npy')),
        np.load(os.path.join(data_path, 'all_energyrate_bhp.npy')),
        k_max=k_max,
    )

    print("Dataset:", dataset.n_trajectories, "trajectories, heterogeneous")

    train_ds = torch.utils.data.Subset(dataset, TRAIN_INDEX)
    test_ds = torch.utils.data.Subset(dataset, TEST_INDEX)
    return _make_loaders(run_config, dataset, train_ds, test_ds, validation_fixed=False)


def _make_loaders(run_config, dataset, train_ds, test_ds, *, validation_fixed):
    loader_gen = torch.Generator()
    loader_gen.manual_seed(run_config.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=run_config.training.batch_size,
        shuffle=True,
        generator=loader_gen,
        worker_init_fn=seed_worker,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=run_config.training.test_batch_size,
        shuffle=not validation_fixed,
        generator=torch.Generator().manual_seed(42) if validation_fixed else loader_gen,
        worker_init_fn=seed_worker,
    )

    return DataBundle(
        dataset=dataset,
        train_loader=train_loader,
        test_loader=test_loader,
        loader_gen=loader_gen,
    )
