import argparse

import numpy as np
import pandas as pd

from isofit.apogee import load_apogee

PARAMS = ['Teff', 'logg', 'feh', 'afe', 'mass', 'radius', 'age', 'distance', 'ebv', 'initial_afe']


def load(path):
    s = pd.read_csv(path, low_memory=False)
    return s[s['status'] == 'ok'].set_index('APOGEE_ID')


def shifts(a, b, sel=None):
    ''' per parameter: median and 95th percentile of |b - a| / sigma_a, and median signed shift '''
    j = a.join(b, how='inner', lsuffix='_1', rsuffix='_2')
    if sel is not None:
        j = j[j.index.isin(sel)]
    rows = {}
    for p in PARAMS:
        sig = 0.5 * (j[p + '_E_1'] - j[p + '_e_1'])
        d = j[p + '_2'] - j[p + '_1']
        z = (d / sig).replace([np.inf, -np.inf], np.nan)
        rows[p] = {'n': int(z.notna().sum()), 'median shift': d.median(), 'median |z|': z.abs().median(),
                   '95% |z|': z.abs().quantile(0.95)}
    return pd.DataFrame(rows).T


def main():
    p = argparse.ArgumentParser(description='Compare two fit runs star by star')
    p.add_argument('--a', default='results/run1/summary_all.csv')
    p.add_argument('--b', default='results/run2/summary_all.csv')
    p.add_argument('--csv', default='k2_apogee_stellar.csv')
    p.add_argument('--gaia-aux', default='data/gaia_edr3_aux.parquet')
    args = p.parse_args()

    a, b = load(args.a), load(args.b)
    cat = load_apogee(args.csv, gaia_aux=args.gaia_aux)
    pd.set_option('display.width', 160)
    print('ok in a: {}, ok in b: {}, both: {}'.format(len(a), len(b), len(a.index.intersection(b.index))))

    print('\nall stars'); print(shifts(a, b).round(3).to_string())
    big_alpha = cat.index[(cat['M_H'] - cat['FE_H']).abs() > 0.03]
    print('\n|[M/H]-[Fe/H]| > 0.03 dex ({} stars)'.format(len(big_alpha)))
    print(shifts(a, b, big_alpha).loc[['afe', 'initial_afe', 'feh', 'Teff', 'mass', 'age']].round(3).to_string())
    red = a.index[a['ebv'] > 0.3]
    print('\nrun-a E(B-V) > 0.3 ({} stars)'.format(len(red)))
    print(shifts(a, b, red).loc[['ebv', 'Teff', 'distance', 'radius', 'mass', 'age']].round(3).to_string())
    j = a[['radius']].join(b[['radius']], lsuffix='_1', rsuffix='_2').join(cat[['PLAX_ZP']])
    print('\nfractional radius change vs parallax zero-point change: median dR/R = {:+.4f}'.format(
        ((j['radius_2'] - j['radius_1']) / j['radius_1']).median()))


if __name__ == '__main__':
    main()
