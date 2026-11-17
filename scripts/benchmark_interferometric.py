import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from isofit.apogee import FLOORS, COOL_TEFF, PLAX_ZP, MAX_MAG_ERR, lindegren_zero_point
from isofit.batch import run_catalog, combine

FEH_ERR = 0.10          # the Boyajian et al. tables give no [Fe/H] uncertainties
EBV_MAX = 0.02          # all benchmark stars are within 80 pc
TEFF_BINS = [3000, 4500, 5500, 7000]


def benchmark_obs(row):
    ''' Independent radius test: fit only [Fe/H], photometry and parallax (no Teff, no logg). Teff_interf is
        used only to choose the production cool-dwarf treatment (no BP/G below COOL_TEFF). '''
    obs = {'feh': (float(row['feh']), float(np.hypot(FEH_ERR, FLOORS['feh'])))}
    for key, col, qual_i in (('2MASS_J_mag', 'J', 0), ('2MASS_H_mag', 'H', 1), ('2MASS_Ks_mag', 'Ks', 2)):
        qual = str(row['tmass_qual'])
        if np.isfinite(row[col]) and np.isfinite(row[col + '_err']) and len(qual) == 3 and qual[qual_i] == 'A' \
                and row[col + '_err'] <= MAX_MAG_ERR:
            obs[key] = (float(row[col]), float(np.hypot(row[col + '_err'], FLOORS[key])))
    for key, col in (('G_mag', 'G'), ('BP_mag', 'BP'), ('RP_mag', 'RP')):
        if row['Teff_interf'] < COOL_TEFF and key in ('G_mag', 'BP_mag'):
            continue
        if np.isfinite(row[col]):
            err = 2.5 / np.log(10.) / row[col + '_foe'] if np.isfinite(row[col + '_foe']) else 0.
            obs[key] = (float(row[col]), float(np.hypot(err, FLOORS[key])))
    if np.isfinite(row['plx']) and row['plx'] > 0:
        obs['plax'] = (float(row['plx'] - row['PLAX_ZP']), float(row['plx_err']))
    return obs


def main():
    p = argparse.ArgumentParser(description='Fit interferometric benchmark dwarfs and compare radii')
    p.add_argument('--csv', default='data/benchmarks/interferometric_dwarfs.csv')
    p.add_argument('--grid', default='cache/v2/mist_apogee_interpolator.pkl')
    p.add_argument('--out', default='results/bench_interf')
    p.add_argument('--nprocs', type=int, default=2)
    args = p.parse_args()

    d = pd.read_csv(args.csv)
    d = d[d['source_id'].notna() & d['plx'].notna()].set_index('name')
    gaia = d.rename(columns={'G': 'GDR3_phot_g_mean_mag', 'nu_eff': 'GDR3_nu_eff_used_in_astrometry',
                             'pseudocolour': 'GDR3_pseudocolour', 'ecl_lat': 'GDR3_ecl_lat',
                             'astrometric_params_solved': 'GDR3_astrometric_params_solved'})
    d['PLAX_ZP'], d['PLAX_ZP_SRC'] = lindegren_zero_point(gaia)

    stars = pd.DataFrame({'obs': [benchmark_obs(r) for _, r in d.iterrows()],
                          'ebv_max': EBV_MAX}, index=d.index.astype(str))
    run_catalog(stars, args.grid, args.out, chunk_size=10, n_procs=args.nprocs,
                mcmc_kwargs=dict(nwalkers=32, nsteps=8000, ndiscard=2000, thin=50, moves='de'),
                obs_settings={'benchmark': 'photometry+parallax+feh', 'grid': args.grid})
    s = combine(args.out).set_index('APOGEE_ID')

    m = d.join(s, how='inner', rsuffix='_fit')       # posterior surface [Fe/H] becomes feh_fit
    m = m[m['status'] == 'ok']
    m['dR'] = (m['radius'] - m['R_interf']) / m['R_interf']
    m['zR'] = (m['radius'] - m['R_interf']) / np.hypot(0.5 * (m['radius_E'] - m['radius_e']), m['R_interf_err'])
    m['dTeff'] = (m['Teff'] - m['Teff_interf']) / m['Teff_interf']
    m['good_phot'] = (m['tmass_qual'] == 'AAA') | (m['G'] > 6.)     # unsaturated 2MASS or Gaia G > 6
    m['dwarf'] = m['R_interf'] < 1.7
    m['single'] = m['ruwe'] < 1.4
    m.to_csv(Path(args.out) / 'comparison.csv')

    def report(label, sel):
        x = m[sel]
        if len(x):
            print('{:<38s} n={:3d}  median dR/R {:+.3f}  median |dR/R| {:.3f}  median z {:+.2f}  '
                  'median dTeff/Teff {:+.3f}'.format(label, len(x), x['dR'].median(), x['dR'].abs().median(),
                                                     x['zR'].median(), x['dTeff'].median()))

    print('status:', s['status'].value_counts().to_dict())
    base = m['dwarf'] & m['single']
    report('all fitted', m['dwarf'] | ~m['dwarf'])
    report('dwarfs (R<1.7), RUWE<1.4', base)
    report('  ... and good photometry', base & m['good_phot'])
    for lo, hi in zip(TEFF_BINS[:-1], TEFF_BINS[1:]):
        report('  Teff {}-{} K'.format(lo, hi), base & (m['Teff_interf'] >= lo) & (m['Teff_interf'] < hi))


if __name__ == '__main__':
    main()
