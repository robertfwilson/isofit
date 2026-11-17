import hashlib
import inspect
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from .isofit import SingleStar, KiauhokuModels

_MODELS = None

# run_mcmc_fit settings recorded in the manifest (defaults filled in so omitted == explicit default)
_MCMC_KEYS = ('nwalkers', 'nsteps', 'ndiscard', 'thin', 'moves')


def star_seed(star_id, base_seed):
    ''' deterministic per-star MCMC seed: independent of chunking and worker scheduling '''
    return (base_seed + int(hashlib.sha1(str(star_id).encode()).hexdigest()[:8], 16)) % 2**32


def _init_worker(model_path):
    global _MODELS
    os.environ.setdefault('NUMBA_NUM_THREADS', '1')
    _MODELS = KiauhokuModels.from_file(model_path)


def fit_star(star_id, obs, ebv_max, models, mcmc_kwargs):
    t0 = time.time()
    summ = {'APOGEE_ID': star_id, 'n_obs': len(obs)}
    try:
        star = SingleStar(obs, models, ebv_max=ebv_max)
        star.run_mcmc_fit(**mcmc_kwargs)
        post = star.get_physical_posterior()
        summary = star.return_fit_errs()
        for k, v in star.diagnostics.items():
            summary[k] = v
        summary.insert(0, 'APOGEE_ID', star_id)
        summary['n_obs'] = len(obs)
        summary['status'] = 'ok'
        post.insert(0, 'APOGEE_ID', star_id)
    except Exception as e:
        summary = pd.DataFrame([dict(summ, status='error: {}'.format(repr(e)[:200]))])
        traceback.print_exc()
        post = None
    summary['runtime_s'] = time.time() - t0
    return summary, post


def _fit_chunk(args):
    ichunk, rows, out_dir, mcmc_kwargs, base_seed = args
    summaries, posts = [], []
    for star_id, obs, ebv_max in rows:
        s, p = fit_star(star_id, obs, ebv_max, _MODELS, dict(mcmc_kwargs, seed=star_seed(star_id, base_seed)))
        summaries.append(s)
        if p is not None:
            posts.append(p.astype({c: 'float32' for c in p.columns if c != 'APOGEE_ID'}))
    if posts:
        tmp = Path(out_dir) / 'posterior_{:05d}.parquet.tmp'.format(ichunk)
        pd.concat(posts).to_parquet(tmp)
        os.replace(tmp, Path(out_dir) / 'posterior_{:05d}.parquet'.format(ichunk))
    # summary written last, atomically: its existence marks the chunk complete
    tmp = Path(out_dir) / 'summary_{:05d}.csv.tmp'.format(ichunk)
    pd.concat(summaries).to_csv(tmp, index=False)
    os.replace(tmp, Path(out_dir) / 'summary_{:05d}.csv'.format(ichunk))
    return ichunk


def _check_manifest(out_dir, chunk_size, ids, mcmc_kwargs, base_seed, obs_settings):
    ''' record the star set, MCMC and observation settings on first run; refuse to resume against different ones '''
    ids = [str(i) for i in ids]
    defaults = {k: v.default for k, v in inspect.signature(SingleStar.run_mcmc_fit).parameters.items()}
    mcmc = {k: mcmc_kwargs.get(k, defaults[k]) for k in _MCMC_KEYS}
    manifest = {'chunk_size': int(chunk_size), 'n_stars': len(ids),
                'ids_sha1': hashlib.sha1('\n'.join(ids).encode()).hexdigest(),
                'mcmc': mcmc, 'base_seed': int(base_seed)}
    if obs_settings:
        manifest['obs'] = dict(obs_settings)
    path = out_dir / 'manifest.json'
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError('{} does not match this run (chunk size / star set / MCMC or observation settings / '
                             'seed changed); use a new --out directory'.format(path))
    else:
        path.write_text(json.dumps(manifest))


def run_catalog(stars, model_path, out_dir, chunk_size=200, n_procs=10, mcmc_kwargs=None, base_seed=0,
                obs_settings=None):
    ''' stars: DataFrame indexed by star id with columns `obs` (dict) and `ebv_max` (float).
        Each star is fitted with seed star_seed(star_id, base_seed). obs_settings (dict, e.g. the
        apogee cool_mode) is only recorded in the manifest, so a resume cannot mix settings. '''
    mcmc_kwargs = mcmc_kwargs or {}
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    rows = list(zip(stars.index, stars['obs'], stars['ebv_max']))
    _check_manifest(out_dir, chunk_size, stars.index, mcmc_kwargs, base_seed, obs_settings)
    jobs = [(i, rows[i * chunk_size:(i + 1) * chunk_size], str(out_dir), mcmc_kwargs, base_seed)
            for i in range(int(np.ceil(len(rows) / chunk_size)))]
    jobs = [j for j in jobs if not (out_dir / 'summary_{:05d}.csv'.format(j[0])).exists()]
    print('{} chunks to run'.format(len(jobs)))

    if n_procs == 1:
        _init_worker(model_path)
        for j in jobs:
            print('chunk {} done'.format(_fit_chunk(j)))
        return

    # spawned children inherit the parent env; cap threads before they import numba/numpy
    for var in ('NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(var, '1')
    with ProcessPoolExecutor(max_workers=n_procs, mp_context=get_context('spawn'),
                             initializer=_init_worker, initargs=(model_path,)) as pool:
        futures = [pool.submit(_fit_chunk, j) for j in jobs]
        try:
            for fut in as_completed(futures):
                print('chunk {} done'.format(fut.result()), flush=True)
        except BrokenProcessPool as e:
            raise BrokenProcessPool('a worker process died (out of memory or killed?); completed chunks are '
                                    'on disk in {} - rerun the same command to resume'.format(out_dir)) from e


def combine(out_dir):
    out_dir = Path(out_dir)
    summary = pd.concat([pd.read_csv(p) for p in sorted(out_dir.glob('summary_0*.csv'))], ignore_index=True)
    summary.to_csv(out_dir / 'summary_all.csv', index=False)
    return summary
