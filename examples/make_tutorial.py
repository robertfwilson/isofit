''' Builds examples/isofit_tutorial.ipynb. Run: python examples/make_tutorial.py, then execute with
    jupyter nbconvert --to notebook --execute --inplace examples/isofit_tutorial.ipynb '''
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r'''
# isofit tutorial: fitting stellar models to APOGEE × K2 stars

`isofit` infers stellar parameters by fitting MIST v2.5 evolutionary tracks to spectroscopy, photometry
and parallaxes with MCMC. Each star is described by six parameters:

$\theta = (M_{\rm init},\ [{\rm Fe/H}]_{\rm init},\ [\alpha/{\rm Fe}]_{\rm init},\ {\rm EEP},\ \varpi,\ E(B-V))$

Everything physical (Teff, logg, radius, luminosity, age, ...) follows from $\theta$ through the model grid.

This notebook walks through the pieces in the order you would use them:

1. **The model grid**: load it and evaluate models at any $\theta$.
2. **Observations**: turn a catalog row into the observation dictionary a fit uses, plus quality flags.
3. **Fitting one star**: initialize, sample, check convergence, and summarize the posterior.
4. **Fitting many stars**: the resumable batch runner.
5. **Production results**: read the catalog-wide outputs.

**Prerequisites** (see `README.md` and `DATA.md`):
- `cache/v2/mist_apogee_interpolator.pkl` from `scripts/build_grid.py`;
- `k2_apogee_stellar.csv`;
- `data/gaia_edr3_aux.parquet` from `scripts/fetch_gaia.py`.

Section 5 also uses the production run in `results/run3`.

Run the notebook from the `examples/` directory or the repository root; the next cell finds the root either way.
''')

code(r'''
import os
from pathlib import Path

# work from the repository root so the relative data paths resolve
ROOT = Path.cwd() if (Path.cwd() / 'src' / 'isofit').exists() else Path.cwd().parent
os.chdir(ROOT)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from isofit.isofit import KiauhokuModels, SingleStar
from isofit.apogee import load_apogee, row_to_obs, row_flags, row_ebv_max, mann_constraints
from isofit.constants import THETA_NAMES, AGE_LIM

GRID = 'cache/v2/mist_apogee_interpolator.pkl'
CSV = 'k2_apogee_stellar.csv'
GAIA_AUX = 'data/gaia_edr3_aux.parquet'
print('repository root:', ROOT)
''')

code(r'''
# Plot styling: thin marks, recessive axes and grid, text in ink colors (not series colors).
# Categorical slots 1-3 of the reference palette, and a single-hue blue ramp for magnitudes.
from matplotlib.colors import LinearSegmentedColormap

SERIES = ['#2a78d6', '#eb6834', '#1baf7a']          # blue, orange, aqua (fixed order)
INK, INK2, MUTED, SURFACE = '#0b0b0b', '#52514e', '#898781', '#fcfcfb'
BLUES = LinearSegmentedColormap.from_list('blues', ['#b7d3f6', '#6da7ec', '#2a78d6', '#1c5cab', '#0d366b'])

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'text.color': INK, 'axes.titlecolor': INK, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.6, 'lines.linewidth': 2,
    'font.size': 10, 'axes.titlesize': 11, 'legend.frameon': False, 'figure.dpi': 110,
})
''')

md(r'''
## 1. The model grid

`KiauhokuModels` wraps a four-dimensional `kiauhoku` interpolator over
(initial mass, initial [Fe/H], initial [α/Fe], EEP), where EEP is the equivalent evolutionary phase:
202 is the zero-age main sequence (ZAMS) and 605 is the tip of the red giant branch (RGB).
The pickle also carries an extinction table built from the MIST bolometric corrections, so that
reddening depends on the star's atmosphere and on $A_V$.
''')

code(r'''
models = KiauhokuModels.from_file(GRID)
for name, (lo, hi) in models.axis_bounds.items():
    print(f'{name:>13s}: {lo:6.2f} .. {hi:6.2f}')
print('\nmodel columns:', models.keys)
print('A_V-dependent extinction table loaded:', models._ext is not None)
''')

md(r'''
`models.evaluate(theta, cols)` takes an `(N, 6)` array of parameter vectors and returns the requested
columns.
- **Magnitudes** come back *apparent*: the distance modulus from the parallax and the extinction from
  E(B−V) are applied.
- **Off-grid points** return NaN.
- **Age** is log10(yr).

Here we evaluate a 1 M☉ solar-composition track along its main sequence and find the Sun's age:
''')

code(r'''
eeps = np.arange(202., 454.)                                   # ZAMS to terminal-age main sequence
theta = np.column_stack([np.full_like(eeps, 1.0), np.zeros_like(eeps), np.zeros_like(eeps), eeps,
                         np.full_like(eeps, 100.), np.zeros_like(eeps)])  # 10 pc, no reddening
track = pd.DataFrame(models.evaluate(theta, ['age', 'Teff', 'logg', 'radius', '2MASS_Ks_mag']),
                     columns=['age', 'Teff', 'logg', 'radius', 'Ks (apparent at 10 pc)'], index=eeps)
sun = track.iloc[np.nanargmin(np.abs(track['age'] - np.log10(4.57e9)))]
print(f'EEP {sun.name:.0f} at 4.57 Gyr:'); print(sun.round(3).to_string())
''')

code(r'''
# Evolutionary tracks in the Kiel diagram for three masses at solar composition
fig, ax = plt.subplots(figsize=(6, 4.2))
eeps = np.arange(202., 606.)
for color, mass in zip(SERIES, [0.8, 1.0, 1.2]):
    th = np.column_stack([np.full_like(eeps, mass), np.zeros_like(eeps), np.zeros_like(eeps), eeps,
                          np.full_like(eeps, 100.), np.zeros_like(eeps)])
    out = models.evaluate(th, ['Teff', 'logg', 'age'])
    young = (out[:, 2] <= AGE_LIM) & (out[:, 1] >= 3.0)     # younger than 13.8 Gyr, dwarfs and subgiants
    ax.plot(out[young, 0], out[young, 1], color=color, label=f'{mass} M$_\\odot$')
    i = np.flatnonzero(young)[0]                              # label each track at its ZAMS end
    ax.annotate(f'{mass} M$_\\odot$', (out[i, 0], out[i, 1]), xytext=(0, 8), textcoords='offset points',
                color=INK2, fontsize=9, ha='center')
ax.invert_xaxis(); ax.invert_yaxis()
ax.set_xlabel('Teff (K)'); ax.set_ylabel('log g')
ax.set_title('MIST v2.5 tracks, [Fe/H] = 0, ZAMS to 13.8 Gyr or log g = 3', loc='left')
ax.legend(loc='upper left')
plt.show()
''')

md(r'''
## 2. Observations: from a catalog row to an observation dictionary

`load_apogee` reads the APOGEE × K2 catalog, keeps one row per star (highest SNR) and drops `STAR_BAD`
spectra. If you pass `gaia_aux`, it also attaches the Gaia DR3 columns needed for:
- per-source parallax zero points (Lindegren et al. 2021);
- Gaia photometric errors;
- quality indicators (RUWE, BP/RP excess).
''')

code(r'''
cat = load_apogee(CSV, gaia_aux=GAIA_AUX)
print(len(cat), 'stars')
print('parallax zero point source:', cat['PLAX_ZP_SRC'].value_counts().to_dict())

# a Sun-like dwarf with a precise parallax and clean astrometry, for the worked example
sunlike = cat[(cat.TEFF.between(5650, 5850)) & (cat.LOGG.between(4.35, 4.5)) & (cat.FE_H.abs() < 0.1)
              & (cat.GAIAEDR3_PARALLAX / cat.GAIAEDR3_PARALLAX_ERROR > 20) & (cat.GDR3_ruwe < 1.2)]
star_id = sunlike.index[0]
row = cat.loc[star_id]
print('example star:', star_id)
''')

md(r'''
`row_to_obs` returns `{key: (value, error)}`. Errors include systematic floors. Notes on the entries:
- **[α/Fe]:** converted from APOGEE's [α/M].
- **Parallax:** zero-point corrected.
- **Magnitudes:** apparent.

`row_flags` gives input-level caution flags, and `row_ebv_max` gives the upper bound of the uniform
E(B−V) prior (1.2 × the SFD line-of-sight value).
''')

code(r'''
obs = row_to_obs(row, cool_mode='drop')
pd.DataFrame(obs, index=['value', 'error']).T.round(4)
''')

code(r'''
print('flags:', row_flags(row))
print('E(B-V) prior upper bound:', round(row_ebv_max(row), 3))
''')

md(r'''
### Cool dwarfs

Below 4500 K the MIST Gaia BP and G magnitudes do not reproduce late-K/M-dwarf photometry, and model
radii are too small by a few percent (a known model deficiency). `cool_mode` controls the treatment:
- `'drop'` is the production setting: BP and G are not used.
- `'inflate'` is the default: BP and G errors are at least 0.1 mag.
- `'mann'` is experimental.

For cool dwarfs we recommend the empirical Mann et al. (2015) radius, available from `mann_constraints`.
''')

code(r'''
cool_row = cat[(cat.TEFF < 3900) & (cat.GAIAEDR3_PARALLAX > 5)].iloc[0]
for mode in ('inflate', 'drop'):
    o = row_to_obs(cool_row, cool_mode=mode)
    print(f'{mode:>8s}: Gaia bands used = {[k for k in o if k in ("G_mag", "BP_mag", "RP_mag")]}, '
          f'G error = {o["G_mag"][1] if "G_mag" in o else None}')
print('Mann et al. empirical constraints:', {k: tuple(round(x, 3) for x in v)
                                             for k, v in mann_constraints(cool_row).items()})
''')

md(r'''
## 3. Fitting one star

`SingleStar(obs, models, ebv_max=...)` sets up the posterior.

**Likelihood:** a Gaussian on every observable.

**Priors:**
- Kroupa IMF on initial mass;
- uniform in age (EEP weighted by dτ/dEEP), capped at 13.8 Gyr;
- exponentially decreasing space density on distance;
- uniform E(B−V) up to `ebv_max`.

`run_mcmc_fit` does three things:
1. initializes from the best grid nodes, polished with Nelder–Mead;
2. runs `emcee`;
3. records convergence diagnostics.

Production uses `moves='de'`, `nsteps=8000`, `ndiscard=2000`. We use a shorter chain here so the cell
runs in a few seconds.
''')

code(r'''
star = SingleStar(obs, models, ebv_max=row_ebv_max(row))
post = star.run_mcmc_fit(nwalkers=32, nsteps=3000, ndiscard=1000, thin=10, moves='de', seed=1)
print('samples:', post.shape)
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in star.diagnostics.items()})
''')

md(r'''
How to read the diagnostics:
- **`ess`** is the effective number of independent samples. Above ~1000 is plenty for medians and
  16/84 percentiles.
- **`converged`** applies the strict rule that the post-burn-in chain is longer than 50 autocorrelation
  times.
- **`tau_<parameter>`** shows which direction mixes slowest. That is usually the EEP, i.e. age, for
  unevolved dwarfs.

`return_fit_errs` gives a one-row summary: for each quantity `q`, the median `q` and offsets `q_e` and
`q_E` to the 16th and 84th percentiles. It also includes flags for posteriors piled against the age
limit, the E(B−V) bounds, or the edges and holes of the grid.
''')

code(r'''
summary = star.return_fit_errs()
cols = ['Teff', 'logg', 'feh', 'afe', 'mass', 'radius', 'age', 'distance', 'ebv']
table = pd.DataFrame({'median': [summary[c][0] for c in cols],
                      '-1σ': [summary[c + '_e'][0] for c in cols],
                      '+1σ': [summary[c + '_E'][0] for c in cols]}, index=cols)
table.loc['age (Gyr)'] = 10**(table.loc['age', 'median'] - 9), np.nan, np.nan
print(table.round(3).to_string())
print('\nedge flags:', {c: bool(summary[c][0]) for c in summary.columns if c.startswith('flag_')})
''')

code(r'''
# posterior vs the spectroscopic input
compare = pd.DataFrame({'ASPCAP input': [row.TEFF, row.LOGG, row.FE_H],
                        'posterior median': [summary['Teff'][0], summary['logg'][0], summary['feh'][0]]},
                       index=['Teff', 'logg', '[Fe/H]'])
compare['difference'] = compare['posterior median'] - compare['ASPCAP input']
compare.round(3)
''')

code(r'''
import corner
phys = star.get_physical_posterior()
labels = ['M$_{\\rm init}$', '[Fe/H]$_{\\rm init}$', 'age (log yr)', 'R (R$_\\odot$)']
fig = corner.corner(phys[['initial_mass', 'initial_feh', 'age', 'radius']].to_numpy(), labels=labels,
                    color=SERIES[0], quantiles=[0.16, 0.5, 0.84], show_titles=True, title_fmt='.3f',
                    title_kwargs={'fontsize': 9}, label_kwargs={'color': INK2}, hist_kwargs={'linewidth': 1.5})
fig.suptitle(f'{star_id}: posterior', x=0.02, y=1.03, ha='left', color=INK)
plt.show()
''')

md(r'''
The mass–age anticorrelation is the main-sequence degeneracy: a slightly more massive star that is
younger looks the same. That is why ages of unevolved dwarfs are broad.

## 4. Fitting many stars: the batch runner

`isofit.batch.run_catalog` fits a DataFrame of stars in parallel chunks. Its guarantees:
- **Atomic writes:** each chunk is written atomically as `summary_NNNNN.csv` and `posterior_NNNNN.parquet`.
- **Resumable:** re-running skips finished chunks.
- **Manifest:** `manifest.json` records the star set and all settings; resuming with different
  settings raises an error rather than mixing results.
- **Reproducible seeds:** each star's random seed derives from its ID.

The command-line wrapper `scripts/fit_apogee.py` does all of this for the catalog. Here we fit five
stars with short chains into a temporary directory.
''')

code(r'''
import tempfile
from isofit.batch import run_catalog, combine

few = cat.sample(5, random_state=3)
stars = pd.DataFrame({'obs': [row_to_obs(r, cool_mode='drop') for _, r in few.iterrows()],
                      'ebv_max': [row_ebv_max(r) for _, r in few.iterrows()]}, index=few.index)
out_dir = Path(tempfile.mkdtemp(prefix='isofit_demo_'))
mcmc = dict(nwalkers=32, nsteps=1500, ndiscard=500, thin=10, moves='de')

run_catalog(stars, GRID, out_dir, chunk_size=5, n_procs=1, mcmc_kwargs=mcmc, obs_settings={'cool_mode': 'drop'})
batch = combine(out_dir)
batch[['APOGEE_ID', 'status', 'Teff', 'logg', 'mass', 'radius', 'age', 'ess', 'runtime_s']].round(3)
''')

code(r'''
# re-running the same call resumes: finished chunks are skipped
run_catalog(stars, GRID, out_dir, chunk_size=5, n_procs=1, mcmc_kwargs=mcmc, obs_settings={'cool_mode': 'drop'})
print(sorted(p.name for p in out_dir.iterdir()))
''')

md(r'''
For the full catalog, use the command line (see `README.md`). For example:

```bash
python scripts/fit_apogee.py --grid cache/v2/mist_apogee_interpolator.pkl --out results/run3 \
    --moves de --nsteps 20000 --ndiscard 4000 --thin 50 --cool-mode drop --nprocs 10
python scripts/analyze_benchmark.py --summary results/run3/summary_all.csv
python scripts/make_catalog.py --run results/run3
```

## 5. Production results

`results/run3/summary_all.csv` has one row per star. Failed stars have an `error: ...` status, and the
per-star posterior samples are in `posterior_*.parquet`.
''')

code(r'''
run = Path('results/run3')
res = pd.read_csv(run / 'summary_all.csv', low_memory=False)
ok = res[res['status'] == 'ok'].copy()
ok['converged'] = ok['converged'].astype(str) == 'True'
print(f'{len(ok)} of {len(res)} stars fitted; median ESS {ok.ess.median():.0f}; '
      f'{(ok.ess >= 1000).mean():.1%} with ESS >= 1000')
flags = [c for c in ok.columns if c.startswith('flag_')]
ok[flags].astype(str).eq('True').mean().round(3).rename('fraction flagged').to_frame()
''')

code(r'''
# Kiel diagram of the catalog, colored by posterior age (stars with an informative age only)
good = ok[(ok.ess >= 1000) & (0.5 * (ok.age_E - ok.age_e) < 0.15)
          & ~ok[flags].astype(str).eq('True').any(axis=1)]
fig, ax = plt.subplots(figsize=(6.4, 4.6))
sc = ax.scatter(good.Teff, good.logg, c=10**(good.age - 9), s=4, cmap=BLUES, vmin=0, vmax=13.8,
                linewidths=0, rasterized=True)
ax.invert_xaxis(); ax.invert_yaxis()
ax.set_xlabel('Teff (K)'); ax.set_ylabel('log g')
ax.set_title(f'{len(good)} stars with age uncertainty < 0.15 dex, no flags', loc='left')
cb = fig.colorbar(sc, ax=ax, pad=0.02); cb.set_label('age (Gyr)', color=INK2); cb.outline.set_visible(False)
plt.show()
''')

code(r'''
# How well the fits reproduce the spectroscopic surface gravity, as a function of temperature
cat_cols = cat[['TEFF', 'LOGG', 'LOGG_ERR']]
m = ok.set_index('APOGEE_ID').join(cat_cols, how='inner')
m['r_logg'] = (m['logg'] - m['LOGG']) / np.hypot(m['LOGG_ERR'], 0.05)
bins = np.arange(3500, 6601, 250)
mid = 0.5 * (bins[1:] + bins[:-1])
med = m.groupby(pd.cut(m.TEFF, bins), observed=False)['r_logg'].median().to_numpy()

fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.axhline(0, color=MUTED, linewidth=1)
ax.axvline(4500, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
ax.plot(mid, med, color=SERIES[0], marker='o', markersize=5)
ax.annotate('cool dwarfs', (4480, ax.get_ylim()[1]), xytext=(0, -4), textcoords='offset points',
            ha='right', va='top', color=INK2, fontsize=9)
ax.set_xlabel('ASPCAP Teff (K)'); ax.set_ylabel('median (fit − ASPCAP) log g / σ')
ax.set_title('Model surface gravities are high for cool dwarfs (radii too small)', loc='left')
plt.show()
''')

md(r'''
**Caution when reading this plot:** below about 5000 K the lower main sequence looks uniformly old with
small age errors. That is not a real age signal. It comes from the cool-dwarf model systematics shown
in the next plot: model radii are too small, and the fit compensates with older ages. Treat
model ages of K and M dwarfs as unreliable, and use the age flags and uncertainties for hotter stars.
''')

md(r'''
### Reading one star's posterior samples

Posterior samples are stored per chunk, with an `APOGEE_ID` column. For cool dwarfs, compare the model
radius with the empirical Mann et al. (2015) value. The release catalog (`scripts/make_catalog.py`)
carries both as `radius` and `radius_mann`.
''')

code(r'''
import glob
sid = ok.APOGEE_ID.iloc[0]
for f in sorted(glob.glob(str(run / 'posterior_*.parquet'))):
    p = pd.read_parquet(f, filters=[('APOGEE_ID', '==', sid)])
    if len(p):
        break
print(sid, '-', len(p), 'posterior samples; columns:', list(p.columns))
p[['Teff', 'logg', 'mass', 'radius', 'age']].describe(percentiles=[0.16, 0.5, 0.84]).round(3)
''')

md(r'''
## Flag reference

| flag | meaning |
|---|---|
| `flag_age_lim` | posterior piled at the 13.8 Gyr age limit |
| `flag_ebv_edge` | E(B−V) at 0 or at its upper bound |
| `flag_eep_edge`, `flag_feh_edge`, `flag_mass_edge` | posterior at an outer edge of the grid |
| `flag_local_edge` | posterior pressed against a hole in the grid (e.g. missing low-mass tracks at high [Fe/H]/[α/Fe]) |
| `flag_multimodal` | bimodal age posterior (turnoff degeneracy); the median falls between the modes, so use the samples |
| `flag_ruwe` | Gaia RUWE > 1.4: likely unresolved binary (makes the star look over-luminous) |
| `flag_rv_variable` | APOGEE RV scatter > 1 km/s with ≥ 2 visits: likely spectroscopic binary |
| `flag_bp_rp_excess` | Gaia BP/RP flux excess inconsistent with G (blending/contamination) |
| `flag_young_field` | star toward Taurus or Upper Sco–ρ Oph; may be pre-main-sequence (see the PMS refit) |

`converged` (N > 50 τ) and `ess` describe the MCMC itself.

The input-level flags (`flag_ruwe`, `flag_rv_variable`, `flag_bp_rp_excess`, `flag_young_field`) come
from `row_flags` and appear in the release catalog. `flag_multimodal` (with `age_minor_mode_frac`) is
computed from the posterior samples by `scripts/make_catalog.py` and appears only in the release catalog.
The others are set per fit.
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
    'language_info': {'name': 'python'}})
out = Path(__file__).resolve().parent / 'isofit_tutorial.ipynb'
nbf.write(nb, out)
print('wrote', out)
