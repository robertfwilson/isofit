import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

# gaiadr3.gaia_source columns needed for the Lindegren et al. (2021) parallax zero point,
# photometric errors, and astrometric/photometric quality. EDR3 and DR3 share source_id and astrometry.
COLUMNS = ['source_id', 'parallax', 'parallax_error', 'phot_g_mean_mag', 'nu_eff_used_in_astrometry',
           'pseudocolour', 'ecl_lat', 'astrometric_params_solved', 'ruwe', 'phot_bp_rp_excess_factor',
           'phot_g_mean_flux_over_error', 'phot_bp_mean_flux_over_error', 'phot_rp_mean_flux_over_error',
           'bp_rp']


def fetch(source_ids, chunk=5000):
    from astroquery.gaia import Gaia
    out = []
    for i in range(0, len(source_ids), chunk):
        ids = Table({'source_id': np.asarray(source_ids[i:i + chunk], dtype=np.int64)})
        query = ('SELECT {} FROM gaiadr3.gaia_source AS g JOIN tap_upload.ids AS u '
                 'ON g.source_id = u.source_id').format(', '.join('g.' + c for c in COLUMNS))
        job = Gaia.launch_job_async(query, upload_resource=ids, upload_table_name='ids', verbose=False)
        out.append(job.get_results().to_pandas())
        print('fetched {} / {}'.format(min(i + chunk, len(source_ids)), len(source_ids)), flush=True)
    return pd.concat(out, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description='Fetch Gaia DR3 astrometric/photometric auxiliary data by source_id')
    p.add_argument('--csv', default='k2_apogee_stellar.csv')
    p.add_argument('--out', default='data/gaia_edr3_aux.parquet')
    args = p.parse_args()

    ids = pd.read_csv(args.csv, usecols=['GAIAEDR3_SOURCE_ID'])['GAIAEDR3_SOURCE_ID']
    ids = ids[ids.notna() & (ids > 0)].astype(np.int64).unique()
    aux = fetch(ids)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    aux.to_parquet(args.out, index=False)
    print('wrote {} rows ({} requested) to {}'.format(len(aux), len(ids), args.out))


if __name__ == '__main__':
    main()
