from pathlib import Path

import numpy as np
import pandas as pd
from kiauhoku.utils.interp import DFInterpolator

from .constants import BC_BANDS, MBOL_SUN

BC_INDEX = ['lgTef', 'logg', 'Fe_H', 'a_Fe']
EXT_INDEX = BC_INDEX + ['Av']
R_V = 3.1                      # the MIST BC tables are computed for a single R_V = 3.1 extinction law

# one MIST BC table per composition, e.g. feh+0.00_afe+0.0.UBVRIplus or feh-1.00_afe+0.4.Roman
BC_GLOB = 'feh[+-]*_afe[+-]*.*'


def read_bc_table(path, all_av=False):
    with open(path) as f:
        for line in f:
            if line.startswith('# lgTef'):
                names = line[1:].split()
                break
    df = pd.read_csv(path, sep=r'\s+', comment='#', header=None, names=names)
    if all_av:
        return df
    return df[df['Av'] == 0.0].reset_index(drop=True)


def bc_table_paths(bc_dir):
    paths = sorted(Path(bc_dir).glob(BC_GLOB))
    if not paths:
        raise FileNotFoundError('No MIST BC tables ({}) in {}'.format(BC_GLOB, bc_dir))
    return paths


def clip_inside(x, axis):
    ''' clip to an interpolation axis; kiauhoku returns NaN exactly on an upper edge, so stay just inside '''
    lo, hi = np.min(axis), np.max(axis)
    return np.clip(x, lo, hi - 1e-9 * (hi - lo))


def build_extinction_interpolator(bc_dir, bands=BC_BANDS):
    ''' 5D interpolator of the extinction A_band = BC(A_V = 0) - BC(A_V) in each band (BC table column names,
        the keys of `bands`), over (lgTef, logg, Fe_H, a_Fe, Av), from the MIST BC tables. This replaces fixed
        extinction coefficients, which are inaccurate for broad bands (Gaia, Roman F062) at A_V >~ 1. '''
    df = pd.concat([read_bc_table(p, all_av=True) for p in bc_table_paths(bc_dir)])
    bands = list(bands)
    base = df[df['Av'] == 0.0][BC_INDEX + bands]
    m = df.merge(base, on=BC_INDEX, suffixes=('', '_av0'))
    ext = pd.DataFrame({b: m[b + '_av0'] - m[b] for b in bands})
    ext.index = pd.MultiIndex.from_frame(m[EXT_INDEX])
    return DFInterpolator(ext.sort_index())


def build_bc_interpolator(bc_dir, bands=BC_BANDS):
    tables = [read_bc_table(p) for p in bc_table_paths(bc_dir)]
    df = pd.concat(tables).set_index(BC_INDEX)[list(bands)].sort_index()
    # The (lgTef, logg) plane is not rectangular; DFInterpolator pads missing nodes with NaN
    return DFInterpolator(df)


def add_absolute_mags(grid_df, bc_interp, bands=BC_BANDS):
    ''' bands: BC table column -> isofit magnitude key (constants.BC_BANDS or constants.ROMAN_BANDS) '''
    out = grid_df.copy()
    feh_ax, afe_ax = bc_interp.index_columns[2], bc_interp.index_columns[3]
    # Nearest-edge BC for [Fe/H]/[a/Fe] just outside the table (BCs vary weakly with them); Teff/logg stay NaN
    feh = clip_inside(out['feh'].to_numpy(), feh_ax)
    afe = clip_inside(out['afe'].to_numpy(), afe_ax)
    pts = [np.log10(out['Teff'].to_numpy()), out['logg'].to_numpy(), feh, afe]
    bc = np.atleast_2d(bc_interp(pts, list(bands)))
    mbol = MBOL_SUN - 2.5 * out['logL'].to_numpy()
    for j, magkey in enumerate(bands.values()):
        out[magkey] = mbol - bc[:, j]
    return out
