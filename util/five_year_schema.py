"""Shared format definitions for the five-year dataset."""

import re

import numpy as np

from training.constants import N_PRODUCER_WELLS, WELL_COORDS


PACK_FORMAT = 'loglo_five_year_v1'
SURFACE_MODEL = 'modulated_loglo_aux_surface'
GRID = (16, 64, 32)
INTERVALS = 260
VALIDATION_WEEKS = (1, 78, 156, 157, 208, 260)
WELL_COUNT = len(WELL_COORDS)
CMG_WELLS = tuple(f'Prod-{i}' for i in range(1, N_PRODUCER_WELLS + 1)) + ('Inj-1', 'Inj-2')
SURFACE_GROUPS = ('bhp', 'surface_temperature', 'surface_enthalpy')
AUX_WIDTH = WELL_COUNT + 2 * N_PRODUCER_WELLS
AUX_FILE = 'all_bhp_surface.npy'
STATE_FILES = {
    'all_temp_formation.npy': 'temperature_matrix.npy',
    'all_temp_frac.npy': 'temperature_fracture.npy',
    'all_pres_formation.npy': 'pressure_matrix.npy',
    'all_pres_frac.npy': 'pressure_fracture.npy',
}
STATIC_FILES = ('all_por_matrix.npy', 'all_por_frac.npy', 'all_perm_matrix.npy', 'all_perm_frac.npy')
SAMPLE_ID = re.compile(r'sched_(\d{3})_frac_\d{3}_mat_\d{3}_p\d+')


def schedule_ids(sample_ids):
    schedules = []
    for sample_id in sample_ids:
        match = SAMPLE_ID.fullmatch(str(sample_id))
        if match is None:
            raise ValueError(f'Invalid five-year sample ID {sample_id!r}')
        schedules.append(int(match[1]))
    return np.asarray(schedules)


def validation_schedules(sample_ids):
    return np.sort(np.random.default_rng(42).choice(
        np.unique(schedule_ids(sample_ids)), size=30, replace=False,
    ))


def read_array(path, shape=None, dtype=None):
    array = np.load(path, mmap_mode='r', allow_pickle=False)
    if shape is not None and array.shape != shape:
        raise ValueError(f'{path} has shape {array.shape}, expected {shape}')
    if dtype is not None and array.dtype != np.dtype(dtype):
        raise ValueError(f'{path} has dtype {array.dtype}, expected {np.dtype(dtype)}')
    if not array.flags.c_contiguous:
        raise ValueError(f'{path} must use C-contiguous storage')
    return array
