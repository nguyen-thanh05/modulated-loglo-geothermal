"""Build the five-year LOGLO-FNO dataset from processed CMG arrays and SR3s."""

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np

from training.constants import N_PRODUCER_WELLS, RATE_SLICE_Z, WELL_COORDS
from util.five_year_normalization import STATE_NORMALIZATION_FILE, fit_state_normalization
from util.five_year_schema import (
    AUX_FILE, AUX_WIDTH, CMG_WELLS, GRID, INTERVALS, PACK_FORMAT, STATE_FILES,
    STATIC_FILES, SURFACE_GROUPS, WELL_COUNT, read_array, schedule_ids, validation_schedules,
)


SPLITS = ('training', 'testing')
SOURCE_GRID = GRID[::-1]
VERIFY_REPORTS = (0, 1, 156, 157, INTERVALS)
COMPACT_GEOLOGY = (0, 2, 1, 3)
DIRECTIONAL_GEOLOGY = (0, 4, 1, 5)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_source(source):
    days = read_array(source / 'elapsed_days.npy', (INTERVALS + 1,), np.int32)
    dates = read_array(source / 'date_yyyymmdd.npy', days.shape, np.int32)
    np.testing.assert_array_equal(days, 7 * np.arange(INTERVALS + 1))
    first = date.fromisoformat('2000-01-01')
    expected_dates = [int((first + timedelta(days=int(day))).strftime('%Y%m%d')) for day in days]
    np.testing.assert_array_equal(dates, expected_dates)

    meta = json.loads((source / 'statistics.json').read_text(encoding='utf-8'))
    action_meta = meta['actions']
    check(tuple(action_meta['well_order']) == CMG_WELLS, 'Unexpected CMG well order')
    completions = []
    for well, (i, j) in zip(CMG_WELLS, WELL_COORDS):
        cells = np.asarray(action_meta['well_completions_ijk_one_based'][well], dtype=np.int64) - 1
        expected = np.array([(i, j, depth) for depth in range(2, 12)])
        np.testing.assert_array_equal(cells, expected, err_msg=f'Unexpected completions for {well}')
        check(RATE_SLICE_Z in cells[:, 2], f'{well} does not cross the rate slice')
        completions.append(cells[:, (2, 0, 1)])

    ids = {}
    for split in SPLITS:
        root = source / split
        sample_ids = read_array(root / 'sample_ids.npy')
        check(sample_ids.ndim == 1 and sample_ids.dtype.kind == 'U' and sample_ids.size > 0,
              f'{split} requires nonempty Unicode sample IDs')
        check(np.array_equal(np.unique(sample_ids), sample_ids), f'{split} IDs must be sorted and unique')
        split_meta = meta['splits'][split]
        check(len(sample_ids) == split_meta['samples'], f'{split} sample count does not match statistics.json')
        np.testing.assert_array_equal(sample_ids, [Path(name).stem for name in split_meta['sources']])
        ids[split] = sample_ids
        n = len(sample_ids)
        for name in STATE_FILES.values():
            read_array(root / name, (n, INTERVALS + 1, *SOURCE_GRID), np.float32)
        read_array(root / 'actions.npy', (n, INTERVALS, WELL_COUNT), np.float32)
        read_array(root / 'sr3_report_step.npy', (n, INTERVALS + 1), np.int32)
        geology = read_array(root / 'geology.npy', dtype=np.float32)
        check(geology.shape in ((n, 4, *SOURCE_GRID), (n, 8, *SOURCE_GRID)),
              f'Unexpected {split} geology shape {geology.shape}')
    check(not np.intersect1d(schedule_ids(ids['training']), schedule_ids(ids['testing'])).size,
          'Training and testing schedules overlap')
    return ids, np.asarray(completions), days, dates


def output_shapes(n):
    return {
        **{name: (n, INTERVALS + 1, *GRID) for name in STATE_FILES},
        **{name: (n, *GRID) for name in STATIC_FILES},
        'all_action.npy': (n, INTERVALS, *GRID),
        AUX_FILE: (n, INTERVALS + 1, AUX_WIDTH),
    }


def pack_states(source, dest, shapes):
    for output, name in STATE_FILES.items():
        spatial = read_array(source / name)
        mapped = np.lib.format.open_memmap(dest / output, mode='w+', dtype=np.float32, shape=shapes[output])
        for row, frames in enumerate(spatial):
            check(np.isfinite(frames).all(), f'Nonfinite field in {source.name}/{name} row {row}')
            mapped[row] = frames.transpose(0, 3, 2, 1)
        mapped.flush()
        del mapped
        saved = read_array(dest / output, shapes[output], np.float32)
        for row, frames in enumerate(spatial):
            expected = frames[list(VERIFY_REPORTS)].transpose(0, 3, 2, 1)
            np.testing.assert_array_equal(saved[row, list(VERIFY_REPORTS)], expected)
        print(f'  {dest.name}/{output}', flush=True)


def pack_geology(source, dest, shapes):
    geology = read_array(source / 'geology.npy')
    indices = COMPACT_GEOLOGY if geology.shape[1] == 4 else DIRECTIONAL_GEOLOGY
    for output, index in zip(STATIC_FILES, indices):
        values = geology[:, index].transpose(0, 3, 2, 1)
        check(np.isfinite(values).all(), f'Nonfinite geology in {source.name}/{output}')
        np.save(dest / output, values, allow_pickle=False)
        np.testing.assert_array_equal(read_array(dest / output, shapes[output], np.float32), values)


def pack_rates(source, dest, shapes, completions):
    rates = read_array(source / 'actions.npy')
    check(np.isfinite(rates).all() and (rates >= 0).all(), f'Invalid rates in {source.name}')
    name = 'all_action.npy'
    mapped = np.lib.format.open_memmap(dest / name, mode='w+', dtype=np.float32, shape=shapes[name])
    sign = np.array([-1] * N_PRODUCER_WELLS + [1] * (WELL_COUNT - N_PRODUCER_WELLS), dtype=np.float32)
    z, i, j = completions.reshape(-1, 3).T
    frame = np.zeros(shapes[name][1:], dtype=np.float32)
    for row, controls in enumerate(rates):
        frame[:, z, i, j] = np.repeat(controls * sign, completions.shape[1], axis=1)
        mapped[row] = frame
    mapped.flush()
    del mapped
    saved = read_array(dest / name, shapes[name], np.float32)
    for row, controls in enumerate(rates):
        steps = [0, 155, 156, INTERVALS - 1]
        expected = np.zeros((len(steps), *GRID), dtype=np.float32)
        for well, cells in enumerate(completions):
            for depth, height, width in cells:
                expected[:, depth, height, width] = controls[steps, well] * sign[well]
        np.testing.assert_array_equal(saved[row, steps], expected)
    print(f'  {dest.name}/{name}', flush=True)


def names(values):
    return [value.decode().strip() for value in values]


def report_rows(source_steps, report_steps, context):
    check(np.all(np.diff(source_steps.astype(np.int64)) > 0), f'Unordered SR3 steps in {context}')
    positions = np.searchsorted(source_steps, report_steps)
    check((positions < len(source_steps)).all() and np.array_equal(source_steps[positions], report_steps),
          f'Missing weekly reports in {context}')
    return positions


def read_well_targets(handle, reports, days, context):
    table = handle['General/MasterTimeTable'][:]
    report_idx = report_rows(table['Index'], reports, context)
    np.testing.assert_allclose(table['Offset in days'][report_idx], days, rtol=0, atol=1e-6, err_msg=context)

    wells = handle['TimeSeries/WELLS']
    special = handle['TimeSeries/SPECIAL HISTORY']
    well_order = names(wells['Origins'][:])
    bhp_var = names(wells['Variables'][:]).index('BHP')
    rows = report_rows(wells['Timesteps'][:], reports, context)
    bhp = wells['Data'][:][rows, bhp_var][:, [well_order.index(well) for well in CMG_WELLS]]

    variables = names(special['Variables'][:])
    rows = report_rows(special['Timesteps'][:], reports, context)
    values = special['Data'][:][rows, :, names(special['Origins'][:]).index('SPVALS')]
    producers = CMG_WELLS[:N_PRODUCER_WELLS]
    temperature = values[:, [variables.index(f'TEMP Surface {well}') for well in producers]] - 273.15
    enthalpy = values[:, [variables.index(f'ENTHALPY Surface {well}') for well in producers]]
    return np.concatenate((bhp, temperature, enthalpy), axis=1).astype(np.float32)


def pack_wells(h5py, source, raw, dest, ids, days, fit_rows):
    reports = read_array(source / 'sr3_report_step.npy')
    rates = read_array(source / 'actions.npy')
    values = np.empty((len(ids), INTERVALS + 1, AUX_WIDTH), dtype=np.float32)
    flowing = rates[..., :N_PRODUCER_WELLS] > 0
    for row, sample_id in enumerate(ids):
        path = raw / f'{sample_id}.sr3'
        try:
            with h5py.File(path, 'r') as handle:
                values[row] = read_well_targets(handle, reports[row], days, str(path))
        except (KeyError, ValueError) as exc:
            raise ValueError(f'Could not align auxiliary columns in {path}: {exc}') from exc
        check(np.isfinite(values[row]).all(), f'Nonfinite well targets in {path}')
        shut_temp = values[row, 1:, WELL_COUNT:WELL_COUNT + N_PRODUCER_WELLS][~flowing[row]]
        shut_enthalpy = values[row, 1:, WELL_COUNT + N_PRODUCER_WELLS:][~flowing[row]]
        check((shut_temp == 0).all() and (shut_enthalpy == 0).all(),
              f'Unexpected surface report for a shut-in producer in {path}')
    np.save(dest / AUX_FILE, values, allow_pickle=False)
    np.testing.assert_array_equal(read_array(dest / AUX_FILE, values.shape, np.float32), values)
    for name in ('sample_ids.npy', 'sr3_report_step.npy'):
        shutil.copyfile(source / name, dest / name)
    if fit_rows is None:
        return None
    rows = values[fit_rows, 1:]
    open_wells = flowing[fit_rows]
    quantities = (rows[..., :WELL_COUNT],
                  rows[..., WELL_COUNT:WELL_COUNT + N_PRODUCER_WELLS][open_wells],
                  rows[..., WELL_COUNT + N_PRODUCER_WELLS:][open_wells])
    stats = {}
    for name, data in zip(SURFACE_GROUPS, quantities):
        mean = float(data.mean(dtype=np.float64))
        std = float(data.std(dtype=np.float64))
        check(np.isfinite(mean) and np.isfinite(std) and std > 0, f'Invalid training scale for {name}')
        stats[name] = {'mean': mean, 'std': std}
    return stats


def pack(source, raw, output, dry_run):
    ids, completions, days, _ = read_source(source)
    validation = validation_schedules(ids['training'])
    fit_rows = ~np.isin(schedule_ids(ids['training']), validation)
    shapes = {split: output_shapes(len(ids[split])) for split in SPLITS}
    size = sum(np.prod(shape, dtype=np.int64) * 4 for files in shapes.values() for shape in files.values())
    print(f'{fit_rows.sum()} training, {(~fit_rows).sum()} validation, {len(ids["testing"])} testing; '
          f'{size / 1e9:.2f} GB of arrays at {output}', flush=True)
    for split in SPLITS:
        for sample_id in ids[split]:
            path = raw / split / f'{sample_id}.sr3'
            if not path.is_file():
                raise FileNotFoundError(path)
    if dry_run:
        return

    import h5py

    check(source != output and source not in output.parents, 'Use a separate sibling output directory')
    if output.exists():
        raise FileExistsError(f'Packed dataset already exists: {output}')
    check(shutil.disk_usage(output.parent).free > size + 100 * 1024**2, 'Insufficient space for packed dataset')
    staging = output.with_name(f'.{output.name}.packing-{uuid4().hex}')
    staging.mkdir()
    print(f'Staging in {staging}', flush=True)
    for split in SPLITS:
        dest = staging / split
        dest.mkdir()
        stats = pack_wells(h5py, source / split, raw / split, dest, ids[split], days,
                           fit_rows if split == 'training' else None)
        if split == 'training':
            normalization = stats
        print(f'  {split}/{AUX_FILE}', flush=True)
        pack_geology(source / split, dest, shapes[split])
        pack_states(source / split, dest, shapes[split])
        pack_rates(source / split, dest, shapes[split], completions)
    for name in ('elapsed_days.npy', 'date_yyyymmdd.npy'):
        shutil.copyfile(source / name, staging / name)
    state_normalization = fit_state_normalization(staging / 'training', fit_rows, validation.tolist())
    (staging / STATE_NORMALIZATION_FILE).write_text(
        json.dumps(state_normalization, indent=2) + '\n', encoding='utf-8',
    )
    manifest = {
        'format': PACK_FORMAT,
        'grid_order': ['K', 'I', 'J'],
        'grid_shape': GRID,
        'intervals': INTERVALS,
        'validation_schedules': validation.tolist(),
        'surface_aux_normalization': normalization,
        'auxiliary_columns': {
            'bhp': {'wells': CMG_WELLS, 'units': 'kPa'},
            'surface_temperature': {'wells': CMG_WELLS[:N_PRODUCER_WELLS], 'units': 'degC'},
            'surface_enthalpy': {'wells': CMG_WELLS[:N_PRODUCER_WELLS], 'units': 'J/kg'},
        },
        'well_completions_kij_zero_based': dict(zip(CMG_WELLS, completions.tolist())),
        'source': str(source),
        'sr3_source': str(raw),
        'splits': {split: {'samples': ids[split].tolist(), 'arrays': shapes[split]} for split in SPLITS},
    }
    (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    staging.rename(output)
    print(f'Published {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Processed CMG directory')
    parser.add_argument('--sr3-root', type=Path, required=True, help='Root containing raw training/testing SR3s')
    parser.add_argument('--output', type=Path, required=True, help='New output directory with an existing parent')
    parser.add_argument('--dry-run', action='store_true', help='Validate inputs and print required disk space')
    args = parser.parse_args()
    pack(args.source.resolve(), args.sr3_root.resolve(), args.output.resolve(), args.dry_run)


if __name__ == '__main__':
    main()
