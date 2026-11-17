import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import kiauhoku as kh
import numpy as np
import pandas as pd

from .constants import INDEX_NAMES

RAW_COLS = ['star_age', 'star_mass', 'log_L', 'log_Teff', 'log_R', 'log_g',
            'surface_h1', 'surface_fe56', 'phase']
MODEL_COLS = ['Teff', 'logg', 'feh', 'afe', 'mass', 'radius', 'logL', 'age', 'dt_deep']

_SET_RE = re.compile(r'feh_([mp])(\d{3})_afe_([mp])(\d)_vvcrit')


def parse_set_name(name):
    m = _SET_RE.search(str(name))
    if m is None:
        raise ValueError('Not a MIST EEP set name: {}'.format(name))
    fsign, feh, asign, afe = m.groups()
    feh = (-1 if fsign == 'm' else 1) * int(feh) / 100.
    afe = (-1 if asign == 'm' else 1) * int(afe) / 10.
    return feh, afe


def read_eep_track(path):
    with open(path) as f:
        lines = [next(f) for _ in range(12)]
    initial_mass = float(lines[7].split()[1])
    names = lines[11].split()[1:]
    df = pd.read_csv(path, sep=r'\s+', comment='#', header=None, names=names, usecols=RAW_COLS)
    df.index = pd.Index(np.arange(1, len(df) + 1), name='eep')
    return initial_mass, df


def derive_columns(track, initial_feh, initial_afe):
    out = pd.DataFrame(index=track.index)
    out['Teff'] = 10**track['log_Teff']
    out['logg'] = track['log_g']
    log_fe_h = np.log10(track['surface_fe56'] / track['surface_h1'])
    out['feh'] = initial_feh + log_fe_h - log_fe_h.iloc[0]   # row 0 is the fully mixed PMS
    out['afe'] = initial_afe
    out['mass'] = track['star_mass']
    out['radius'] = 10**track['log_R']
    out['logL'] = track['log_L']
    out['age'] = np.log10(track['star_age'])
    out['dt_deep'] = np.gradient(track['star_age'].to_numpy())   # yr per EEP; EEP spacing is 1
    return out[MODEL_COLS]


def load_eep_set(set_dir, mass_max=3.0, eep_range=(202, 707)):
    set_dir = Path(set_dir)
    feh, afe = parse_set_name(set_dir.name)
    frames = []
    for path in sorted((set_dir / 'eeps').glob('*.track.eep')):
        mass, track = read_eep_track(path)
        if mass > mass_max:
            continue
        df = derive_columns(track, feh, afe).loc[eep_range[0]:eep_range[1]]
        df.index = pd.MultiIndex.from_arrays(
            [np.full(len(df), mass), np.full(len(df), feh), np.full(len(df), afe), df.index.to_numpy()],
            names=INDEX_NAMES)
        frames.append(df)
    return pd.concat(frames)


def _load_set_star(args):
    return load_eep_set(*args)


def build_eep_grid(eep_root, feh_range=(-2.5, 0.5), mass_max=3.0, eep_range=(202, 707), n_procs=8):
    set_dirs = [d for d in sorted(Path(eep_root).glob('feh_*_afe_*_vvcrit0.4'))
                if feh_range[0] <= parse_set_name(d.name)[0] <= feh_range[1]]
    jobs = [(d, mass_max, eep_range) for d in set_dirs]
    if n_procs > 1:
        with ProcessPoolExecutor(n_procs) as pool:
            sets = list(pool.map(_load_set_star, jobs))
    else:
        sets = [_load_set_star(j) for j in jobs]

    common = set.intersection(*[set(s.index.get_level_values('initial_mass')) for s in sets])
    dropped = set.union(*[set(s.index.get_level_values('initial_mass')) for s in sets]) - common
    if dropped:
        print('Dropping masses missing from some sets: {}'.format(sorted(dropped)))

    grid = pd.concat(sets)
    grid = grid[grid.index.get_level_values('initial_mass').isin(common)]
    grid.index = grid.index.remove_unused_levels()    # else dropped masses stay as all-NaN slabs in the interpolator
    return grid.sort_index()


def make_interpolator(grid_df, name='mist_v2.5_apogee'):
    return kh.StarGrid(grid_df, name=name).to_interpolator()
