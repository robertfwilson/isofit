import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from isofit.apogee import load_apogee, mann_constraints, row_flags, COOL_TEFF
from isofit.isofit import minor_mode_fraction, MULTIMODAL_FRAC


def age_mode_fractions(run):
    ''' per star: fraction of posterior samples in the minor log-age mode (0 if unimodal) '''
    frac = {}
    for f in sorted(run.glob('posterior_0*.parquet')):
        post = pd.read_parquet(f, columns=['APOGEE_ID', 'age'])
        for sid, g in post.groupby('APOGEE_ID'):
            frac[sid] = minor_mode_fraction(g['age'].to_numpy())
    return pd.Series(frac, name='age_minor_mode_frac')


def main():
    p = argparse.ArgumentParser(description='Release catalog: fit summary + input flags + empirical cool-dwarf radii')
    p.add_argument('--run', default='results/run2', help='fit_apogee.py output directory')
    p.add_argument('--csv', default='k2_apogee_stellar.csv')
    p.add_argument('--gaia-aux', default='data/gaia_edr3_aux.parquet')
    p.add_argument('--out', default=None, help='default: <run>/catalog.csv')
    args = p.parse_args()

    run = Path(args.run)
    s = pd.read_csv(run / 'summary_all.csv', low_memory=False).set_index('APOGEE_ID')
    cat = load_apogee(args.csv, gaia_aux=args.gaia_aux)
    # input-level flags are recomputed so the catalog always carries the current definitions
    flags = pd.DataFrame([row_flags(r) for _, r in cat.iterrows()], index=cat.index)
    flags = flags.join(cat[['PLAX_ZP', 'PLAX_ZP_SRC', 'GDR3_ruwe', 'NVISITS', 'VSCATTER']])

    # All stars keep their main-sequence (ZAMS-RGB tip) fits. A pre-main-sequence refit was tested and
    # rejected: field stars become trapped in the PMS mode and cool dwarfs prefer it spuriously because of
    # the model radius deficit; young-field stars carry flag_young_field instead.
    out = s.join(flags, how='left')
    # bimodal ages (main-sequence/turnoff degeneracy): the summary median and percentiles fall between the
    # modes, so these stars should be used through their posterior samples
    out = out.join(age_mode_fractions(run), how='left')
    out['flag_multimodal'] = out['age_minor_mode_frac'] > MULTIMODAL_FRAC
    # empirical radius/mass (Mann et al. 2015, 2019) for cool dwarfs, recommended over model radii below COOL_TEFF
    cons = {i: mann_constraints(cat.loc[i]) for i in out.index if i in cat.index and cat.loc[i, 'TEFF'] < COOL_TEFF}
    for q in ('radius', 'mass'):
        out[q + '_mann'] = [cons.get(i, {}).get(q, (np.nan, np.nan))[0] for i in out.index]
        out[q + '_mann_err'] = [cons.get(i, {}).get(q, (np.nan, np.nan))[1] for i in out.index]
    out['teff_aspcap'] = cat['TEFF'].reindex(out.index)
    out['cool_dwarf'] = out['teff_aspcap'] < COOL_TEFF

    dest = Path(args.out) if args.out else run / 'catalog.csv'
    out.sort_index().to_csv(dest)
    print('wrote {} stars to {} ({} ok, {} flag_multimodal)'.format(len(out), dest, int((out['status'] == 'ok').sum()),
                                                                   int(out['flag_multimodal'].sum())))


if __name__ == '__main__':
    main()
