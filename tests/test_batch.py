import pytest
import numpy as np
import pandas as pd
from tests.test_singlestar import toy_obs, TRUE
from isofit.batch import fit_star, run_catalog, combine

FAST = dict(nwalkers=16, nsteps=200, ndiscard=50, thin=5)


def test_fit_star_success(toy_models):
    summ, post = fit_star('a', toy_obs(), 0.1, toy_models, FAST)
    assert summ.loc[0, 'status'] == 'ok' and summ.loc[0, 'APOGEE_ID'] == 'a'
    assert (post['APOGEE_ID'] == 'a').all() and 'Teff' in post.columns


def test_fit_star_failure_is_caught(toy_models):
    # an observable missing from the grid raises KeyError inside SingleStar; fit_star must not raise
    summ, post = fit_star('bad', {'Teff': (5800., 50.), 'not_a_column': (1., 1.)}, 0.1, toy_models, FAST)
    assert summ.loc[0, 'status'].startswith('error') and post is None


def test_run_catalog_resumes(toy_interp, tmp_path):
    model_path = tmp_path / 'toy.pkl'
    toy_interp.to_pickle(path=str(model_path))
    stars = pd.DataFrame({'obs': [toy_obs()] * 3, 'ebv_max': [0.1] * 3}, index=['a', 'b', 'c'])
    out = tmp_path / 'res'
    run_catalog(stars, str(model_path), str(out), chunk_size=2, n_procs=1, mcmc_kwargs=FAST)
    assert sorted(p.name for p in out.glob('summary_*.csv')) == ['summary_00000.csv', 'summary_00001.csv']
    mtime = (out / 'summary_00000.csv').stat().st_mtime
    run_catalog(stars, str(model_path), str(out), chunk_size=2, n_procs=1, mcmc_kwargs=FAST)
    assert (out / 'summary_00000.csv').stat().st_mtime == mtime          # skipped
    assert len(combine(str(out))) == 3


def _toy_stars():
    bad = {'Teff': (5800., 50.), 'not_a_column': (1., 1.)}
    return pd.DataFrame({'obs': [toy_obs(), bad, toy_obs()], 'ebv_max': [0.1] * 3}, index=['a', 'b', 'c'])


def test_run_catalog_multiproc_mixed_status(toy_interp, tmp_path):
    model_path = tmp_path / 'toy.pkl'
    toy_interp.to_pickle(path=str(model_path))
    out = tmp_path / 'res'
    run_catalog(_toy_stars(), str(model_path), str(out), chunk_size=2, n_procs=2, mcmc_kwargs=FAST)
    summ = combine(str(out))
    assert len(summ) == 3
    assert summ['status'].eq('ok').sum() == 2 and summ['status'].str.startswith('error').sum() == 1
    assert (out / 'posterior_00000.parquet').exists() and (out / 'posterior_00001.parquet').exists()
    assert not list(out.glob('*.tmp'))


def test_run_catalog_reruns_missing_summary(toy_interp, tmp_path):
    model_path = tmp_path / 'toy.pkl'
    toy_interp.to_pickle(path=str(model_path))
    out = tmp_path / 'res'
    stars = _toy_stars()
    run_catalog(stars, str(model_path), str(out), chunk_size=2, n_procs=1, mcmc_kwargs=FAST)
    (out / 'summary_00001.csv').unlink()
    run_catalog(stars, str(model_path), str(out), chunk_size=2, n_procs=1, mcmc_kwargs=FAST)
    assert len(combine(str(out))) == 3


def test_run_catalog_manifest_mismatch_raises(toy_interp, tmp_path):
    model_path = tmp_path / 'toy.pkl'
    toy_interp.to_pickle(path=str(model_path))
    out = tmp_path / 'res'
    stars = _toy_stars()
    run_catalog(stars, str(model_path), str(out), chunk_size=2, n_procs=1, mcmc_kwargs=FAST)
    with pytest.raises(ValueError, match='new --out'):
        run_catalog(stars, str(model_path), str(out), chunk_size=1, n_procs=1, mcmc_kwargs=FAST)
    with pytest.raises(ValueError, match='new --out'):
        run_catalog(stars.iloc[:2], str(model_path), str(out), chunk_size=2, n_procs=1, mcmc_kwargs=FAST)


def test_run_catalog_manifest_mcmc_mismatch_raises(toy_interp, tmp_path):
    model_path = tmp_path / 'toy.pkl'
    toy_interp.to_pickle(path=str(model_path))
    out = tmp_path / 'res'
    stars = _toy_stars()
    run_catalog(stars, str(model_path), str(out), chunk_size=2, n_procs=1, mcmc_kwargs=FAST)
    with pytest.raises(ValueError, match='new --out'):
        run_catalog(stars, str(model_path), str(out), chunk_size=2, n_procs=1, mcmc_kwargs=dict(FAST, nsteps=300))
    with pytest.raises(ValueError, match='new --out'):
        run_catalog(stars, str(model_path), str(out), chunk_size=2, n_procs=1, mcmc_kwargs=dict(FAST, moves='de'))
    with pytest.raises(ValueError, match='new --out'):
        run_catalog(stars, str(model_path), str(out), chunk_size=2, n_procs=1, mcmc_kwargs=FAST, base_seed=1)
    # identical settings (explicit default moves) still resume
    run_catalog(stars, str(model_path), str(out), chunk_size=2, n_procs=1, mcmc_kwargs=dict(FAST, moves='stretch'))


def test_run_catalog_manifest_obs_settings_mismatch_raises(toy_interp, tmp_path):
    model_path = tmp_path / 'toy.pkl'
    toy_interp.to_pickle(path=str(model_path))
    out = tmp_path / 'res'
    stars = _toy_stars()
    run_catalog(stars, str(model_path), str(out), chunk_size=2, n_procs=1, mcmc_kwargs=FAST,
                obs_settings={'cool_mode': 'inflate'})
    with pytest.raises(ValueError, match='new --out'):
        run_catalog(stars, str(model_path), str(out), chunk_size=2, n_procs=1, mcmc_kwargs=FAST,
                    obs_settings={'cool_mode': 'drop'})
    run_catalog(stars, str(model_path), str(out), chunk_size=2, n_procs=1, mcmc_kwargs=FAST,
                obs_settings={'cool_mode': 'inflate'})


def test_run_catalog_per_star_seed_reproducible(toy_interp, tmp_path):
    model_path = tmp_path / 'toy.pkl'
    toy_interp.to_pickle(path=str(model_path))
    stars = pd.DataFrame({'obs': [toy_obs()] * 2, 'ebv_max': [0.1] * 2}, index=['a', 'b'])
    posts = []
    for d in ('r1', 'r2'):
        run_catalog(stars, str(model_path), str(tmp_path / d), chunk_size=2, n_procs=1, mcmc_kwargs=FAST, base_seed=7)
        posts.append(pd.read_parquet(tmp_path / d / 'posterior_00000.parquet'))
    pd.testing.assert_frame_equal(posts[0], posts[1])
    a, b = (posts[0][posts[0]['APOGEE_ID'] == i]['initial_mass'].to_numpy() for i in ('a', 'b'))
    assert not np.array_equal(a, b)      # same obs, different id -> different seed


def test_star_seed():
    import hashlib
    from isofit.batch import star_seed
    assert star_seed('a', 0) == int(hashlib.sha1(b'a').hexdigest()[:8], 16)
    assert star_seed('a', 2**32 - 1) == (2**32 - 1 + int(hashlib.sha1(b'a').hexdigest()[:8], 16)) % 2**32
