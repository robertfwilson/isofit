import numpy as np
import pandas as pd

import sys
import warnings
from os import path
from itertools import product


from scipy.optimize import minimize 

import kiauhoku as kh
from .constants import THETA_NAMES, INDEX_NAMES, AGE_LIM, BC_BANDS, ROMAN_BANDS
from .bolometric import clip_inside, R_V
import emcee


N_INIT_CANDIDATES = 200    # lowest-chi2 grid nodes tried as the starting point
LOCAL_EDGE_FRAC = 0.5      # flag_local_edge: more than this fraction of samples border a grid hole
MULTIMODAL_FRAC = 0.1      # flag_multimodal: the second age mode holds more than this fraction of samples
MODE_DIP = 0.5             # two modes are distinct if the density between them drops below this x the smaller peak

# model columns at which the extinction table is evaluated, and isofit magnitude key -> MIST BC band
EXT_ATMOS = ['Teff', 'logg', 'feh', 'afe']
MAG_TO_BC = {v: k for bands in (BC_BANDS, ROMAN_BANDS) for k, v in bands.items()}


class SingleStar(object):

    def __init__(self, obs, ModelObject, ebv_max=None, age_lim=AGE_LIM, mass_prior='kroupa'):

        self.obs = obs # A Dictionary of Value, Err to fit to the models.
        self.obs_keys = list(self.obs.keys())
        self.mag_keys = [k for k in self.obs_keys if k[-3:] == 'mag']
        self.StarModels = ModelObject
        self.ebv_max = ebv_max
        self.age_lim = age_lim
        self.mass_prior = mass_prior

        # Model columns compared directly to observations (everything except plax/ebv)
        self._like_keys = [k for k in self.obs_keys if k not in ('plax', 'ebv')]
        missing = [k for k in self._like_keys if k not in ModelObject.keys]
        if missing:
            raise KeyError('Observables not in model grid: {}'.format(missing))
        self._eval_cols = self._like_keys + ['age', 'dt_deep']
        self._obs_val = np.array([self.obs[k][0] for k in self._like_keys], dtype=float)
        self._obs_err = np.array([max(self.obs[k][1], 1e-6) for k in self._like_keys], dtype=float)

        self.mcmc_posterior = None
        self.physical_posterior = None
        self.posterior_models = None
        self.diagnostics = None

    def _in_obs(self, k):
        return k in self.obs

    def mcmc_prior_vec(self, thetas):
        mass, feh, afe, eep, plax, ebv = np.atleast_2d(thetas).T
        bad = ~(mass > 0) | ~(plax > 0) | ~(ebv >= 0)
        if self.ebv_max is not None:
            bad |= ebv > self.ebv_max

        with np.errstate(divide='ignore', invalid='ignore'):
            # distance prior expressed in parallax: p(plax) = p(d) |dd/dplax|, d = 1000/plax
            lp = ln_distance_prior(1000. / plax) - 2. * np.log(plax)
            if self.mass_prior == 'kroupa':
                lp = lp + ln_kroupa_prior(mass)

        if self._in_obs('ebv'):
            x, xerr = self.obs['ebv']
            lp = lp + ln_gauss_prior(ebv, x, max(xerr, 5e-3))

        return np.where(bad, -np.inf, lp)

    def mcmc_lnpost_vec(self, thetas):
        thetas = np.atleast_2d(np.asarray(thetas, dtype=float))
        out = np.full(len(thetas), -np.inf)

        lp = self.mcmc_prior_vec(thetas)
        ok = np.isfinite(lp)
        if not ok.any():
            return out

        model = self.StarModels.evaluate(thetas[ok], self._eval_cols)
        age, dt_deep = model[:, -2], model[:, -1]

        with np.errstate(divide='ignore', invalid='ignore'):
            # uniform-in-age prior on EEP; NaN (off grid) comparisons are False -> -inf
            lp_age = np.where((age <= self.age_lim) & (dt_deep > 0), np.log(dt_deep), -np.inf)

        lnl = -0.5 * np.sum(((model[:, :-2] - self._obs_val) / self._obs_err)**2, axis=1)
        if self._in_obs('plax'):
            x, xerr = self.obs['plax']
            lnl = lnl + ln_gauss_prior(thetas[ok, 4], x, max(xerr, 1e-6))

        res = lp[ok] + lp_age + lnl
        out[ok] = np.where(np.isfinite(res), res, -np.inf)
        return out

    def mcmc_lnpost(self, model_param):
        return float(self.mcmc_lnpost_vec(np.atleast_2d(model_param))[0])


    def initial_guess(self, n_candidates=N_INIT_CANDIDATES):
        ''' Best grid node by chi^2 (extinction ignored), then polished with Nelder-Mead.
            Without a usable parallax, a distance modulus is fitted per node from the observed magnitudes. '''
        nodes = self.StarModels.nodes
        chi2 = np.zeros(len(nodes))

        plax = self.obs['plax'][0] if self._in_obs('plax') else None
        has_plax = plax is not None and plax > 0
        mag_keys = [k for k in self._like_keys if self._in_mags(k)]
        mu = None
        if not has_plax and mag_keys:
            w = np.array([1. / max(self.obs[k][1], 1e-6)**2 for k in mag_keys])
            resid = np.array([self.obs[k][0] - nodes[k].to_numpy() for k in mag_keys])    # (nmag, nnodes)
            mu = (w[:, None] * resid).sum(0) / w.sum()

        for k in self._like_keys:
            x, xerr = self.obs[k]
            model = nodes[k].to_numpy()
            if self._in_mags(k):
                if has_plax:
                    x = x - (5. * np.log10(1000. / plax) - 5.)    # apparent -> absolute
                elif mu is not None:
                    x = x - mu                                    # per-node array
                else:
                    continue
            chi2 += ((model - x) / max(xerr, 1e-6))**2
        chi2[nodes['age'].to_numpy() > self.age_lim] = np.inf
        chi2[~np.isfinite(nodes['age'].to_numpy()) | ~(nodes['dt_deep'].to_numpy() > 0)] = np.inf
        chi2[~np.isfinite(chi2)] = np.inf    # nodes with NaN photometry (BC grid edge) must not win argmin
        if not np.isfinite(chi2.min()):
            raise ValueError('No grid node has finite chi^2 for observables {} (age_lim={})'.format(
                self._like_keys, self.age_lim))

        # kiauhoku returns NaN at nodes next to NaN-padded holes, and the posterior (extinction, priors) differs
        # from chi^2, so walk down the chi^2 ranking in chunks until a node with a finite posterior is found
        ebv = self.obs['ebv'][0] if self._in_obs('ebv') else 0.
        if self.ebv_max is not None:
            ebv = min(max(ebv, 0.), self.ebv_max)
        order = np.argsort(chi2)
        order = order[np.isfinite(chi2[order])]
        for start in range(0, len(order), n_candidates):
            cand = order[start:start + n_candidates]
            if has_plax:
                cand_plax = np.full(len(cand), plax)
            elif mu is not None:
                cand_plax = 1000. / 10**((mu[cand] + 5.) / 5.)
            else:
                cand_plax = np.ones(len(cand))
            bn = nodes.iloc[cand]
            thetas = np.column_stack([bn['initial_mass'], bn['initial_feh'], bn['initial_afe'], bn['eep'],
                                      cand_plax, np.full(len(cand), ebv)])
            good = np.isfinite(self.mcmc_lnpost_vec(thetas))
            if good.any():
                x0 = thetas[np.argmax(good)]
                break
        else:
            raise ValueError('No grid node has a finite posterior for observables {} (age_lim={})'.format(
                self._like_keys, self.age_lim))

        def neg_lnpost(t):
            v = self.mcmc_lnpost(t)
            return 1e30 if not np.isfinite(v) else -v

        res = minimize(neg_lnpost, x0, method='Nelder-Mead',
                       options={'maxiter': 2000, 'xatol': 1e-4, 'fatol': 1e-3})
        if np.isfinite(self.mcmc_lnpost(res.x)):
            return res.x
        if np.isfinite(self.mcmc_lnpost(x0)):
            return x0
        raise ValueError('Initial guess has non-finite posterior for observables {}'.format(self._like_keys))

    def _in_mags(self, k):
        return k in self.mag_keys

    def _init_walkers(self, x0, nwalkers, rng):
        scale = np.array([5e-3, 1e-2, 1e-2, 0.5, 0.0, 2e-3])
        scale[4] = 0.1 * self.obs['plax'][1] if self._in_obs('plax') else 1e-2 * x0[4]
        p0 = np.empty((nwalkers, len(x0)))
        nfail = 0
        for i in range(nwalkers):
            for _ in range(100):
                trial = x0 + scale * rng.standard_normal(len(x0))
                trial[5] = abs(trial[5])
                if np.isfinite(self.mcmc_lnpost(trial)):
                    break
            else:
                trial = x0
                nfail += 1
            p0[i] = trial
        if nfail > nwalkers // 2:
            raise ValueError('Could not draw finite-posterior starting points for {} of {} walkers'.format(nfail, nwalkers))
        return p0

    def run_mcmc_fit(self, nwalkers=32, nsteps=3000, ndiscard=1000, thin=10, progress=False, seed=None,
                     moves='stretch'):

        if not ndiscard < nsteps:
            raise ValueError('ndiscard ({}) must be smaller than nsteps ({})'.format(ndiscard, nsteps))
        if moves == 'stretch':
            emcee_moves = None    # emcee default StretchMove
        elif moves == 'de':
            emcee_moves = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
        else:
            raise ValueError("moves must be 'stretch' or 'de', got {!r}".format(moves))

        rng = np.random.default_rng(seed)
        x0 = self.initial_guess()
        p0 = self._init_walkers(x0, nwalkers, rng)

        sampler = emcee.EnsembleSampler(nwalkers, len(THETA_NAMES), self.mcmc_lnpost_vec, vectorize=True,
                                        moves=emcee_moves)
        if seed is not None:
            sampler.random_state = np.random.RandomState(seed).get_state()
        sampler.run_mcmc(p0, nsteps, progress=progress)

        # autocorrelation of the post-burn-in chain; convergence judged on that chain's length
        tau = sampler.get_autocorr_time(discard=ndiscard, tol=0)
        tau_max = np.nan if np.isnan(tau).all() else float(np.nanmax(tau))
        nkept = nsteps - ndiscard
        self.diagnostics = {'acceptance': float(np.mean(sampler.acceptance_fraction)),
                            'tau_max': tau_max, 'ess': nwalkers * nkept / tau_max, 'nsteps': nsteps,
                            'converged': bool(nkept > 50 * tau_max)}
        for k, t in zip(THETA_NAMES, tau):
            self.diagnostics['tau_' + k] = float(t)

        posterior = sampler.get_chain(discard=ndiscard, thin=thin, flat=True)
        self.mcmc_posterior = pd.DataFrame(posterior, columns=THETA_NAMES)
        self.posterior_models = self.StarModels.interpolate(posterior)
        self.physical_posterior = None

        return self.mcmc_posterior.copy()

    def get_physical_posterior(self, props=('Teff', 'logg', 'feh', 'afe', 'mass', 'radius', 'logL', 'age')):

        post = self.posterior_models[list(props)].copy()
        for k in THETA_NAMES:
            post[k] = self.mcmc_posterior[k].to_numpy()
        post['distance'] = 1000. / self.mcmc_posterior['plax'].to_numpy()

        self.physical_posterior = post
        return post.copy()

    def return_fit_errs(self):

        if self.physical_posterior is None:
            self.get_physical_posterior()
        post = self.physical_posterior

        params = dict()
        for k in post.columns:
            med, lo, hi = np.nanpercentile(post[k], [50, 16, 84])
            params[k] = [med]
            params[k + '_e'] = [lo - med]
            params[k + '_E'] = [hi - med]
        params.update(self._edge_flags(post))

        return pd.DataFrame(params)

    def _edge_flags(self, post):
        ''' posterior piled against the age limit, the E(B-V) bounds, the global model-grid edges, or a
            local hole in the grid (a missing neighbouring cell, e.g. absent low-mass tracks) '''
        med = {k: np.nanmedian(post[k]) for k in ('age', 'ebv', 'eep', 'initial_feh', 'initial_mass')}
        age84 = np.nanpercentile(post['age'], 84)
        b = self.StarModels.axis_bounds
        mlo, mhi = b['initial_mass']
        elo, ehi = b['eep']
        flo, fhi = b['initial_feh']
        frac_local = self.StarModels.local_hole_fraction(self.mcmc_posterior[THETA_NAMES].to_numpy())
        frac_minor_age = minor_mode_fraction(post['age'].to_numpy())
        flags = {'flag_age_lim': self.age_lim - med['age'] < 0.01 or self.age_lim - age84 < 0.002,
                 'flag_ebv_edge': med['ebv'] < 0.002 or (self.ebv_max is not None and med['ebv'] > 0.95 * self.ebv_max),
                 'flag_eep_edge': med['eep'] < elo + 3. or med['eep'] > ehi - 5.,
                 'flag_feh_edge': med['initial_feh'] < flo + 0.05 or med['initial_feh'] > fhi - 0.05,
                 'flag_mass_edge': abs(med['initial_mass'] - mlo) <= 0.01 * mlo or abs(med['initial_mass'] - mhi) <= 0.01 * mhi,
                 'flag_local_edge': frac_local > LOCAL_EDGE_FRAC,
                 'flag_multimodal': frac_minor_age > MULTIMODAL_FRAC}
        out = {k: [bool(v)] for k, v in flags.items()}
        out['frac_local_edge'] = [float(frac_local)]
        out['frac_minor_age'] = [float(frac_minor_age)]
        return out


def minor_mode_fraction(x, nbins=40, min_peak=0.02):
    ''' Fraction of samples in the smaller of the two largest modes of a 1D posterior; 0 if unimodal.
        Modes are interior maxima of the 3-bin smoothed histogram holding more than min_peak of the
        samples per bin; two modes count only if the density between them dips below MODE_DIP times
        the smaller peak. Used on log age to find main-sequence/turnoff degeneracies, where the
        posterior median falls between the modes. '''
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 10 or np.ptp(x) == 0:
        return 0.
    h = np.histogram(x, bins=nbins)[0] / len(x)
    s = np.convolve(h, np.ones(3) / 3., mode='same')
    peaks = [k for k in range(1, nbins - 1) if s[k] >= s[k - 1] and s[k] > s[k + 1] and s[k] > min_peak]
    if len(peaks) < 2:
        return 0.
    p0, p1 = sorted(sorted(peaks, key=lambda k: -s[k])[:2])
    split = p0 + np.argmin(s[p0:p1 + 1])
    if s[split] >= MODE_DIP * min(s[p0], s[p1]):
        return 0.
    return float(min(h[:split].sum(), h[split:].sum()))


class DoubleStar(object):


    def __init__(self, obs, ModelObject):

        self.obs = obs
        self.StarModels = ModelObject


    
class KiauhokuModels(object):
    ''' Wraps a 4D kiauhoku StarGridInterpolator indexed by (initial_mass, initial_feh, initial_afe, eep).
        Magnitude columns in the grid are absolute; evaluate/interpolate return apparent magnitudes. '''

    def __init__(self, interpolator, extinction_interp=None):
        ''' extinction_interp: 5D (lgTef, logg, Fe_H, a_Fe, Av) interpolator of A_band from
            bolometric.build_extinction_interpolator. Defaults to the one stored on the grid pickle
            (scripts/build_grid.py); without one, fixed Wang & Chen (2019) coefficients are used. '''
        self._interp = interpolator
        self._ext = extinction_interp if extinction_interp is not None else getattr(interpolator, 'extinction', None)
        self.keys = list(interpolator.columns)
        self.magkeys = [k for k in self.keys if k[-4:] == '_mag']
        self.valuekeys = [k for k in self.keys if k not in self.magkeys]
        self._nodes = None
        self._axis_min = np.array([np.min(l) for l in interpolator.index_columns], dtype=float)
        self._axis_max = np.array([np.max(l) for l in interpolator.index_columns], dtype=float)
        self._axis_edge = self._axis_max - 1e-9 * (self._axis_max - self._axis_min)
        # INDEX_NAMES entry -> (min, max) of the grid axis
        self.axis_bounds = {k: (lo, hi) for k, lo, hi in zip(INDEX_NAMES, self._axis_min, self._axis_max)}

    @classmethod
    def from_file(cls, path):
        return cls(kh.load_interpolator(path=str(path)))

    def evaluate(self, theta, cols):
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        mass, feh, afe, eep, plax, ebv = theta.T
        # kiauhoku reads the node past the axis end (zero weight) and returns NaN exactly on the upper edge: nudge inward
        q = [np.where(x == hi, edge, x) for x, hi, edge in zip((mass, feh, afe, eep), self._axis_max, self._axis_edge)]
        cols = list(cols)
        is_mag = np.array([c[-4:] == '_mag' for c in cols])
        use_table = self._ext is not None and is_mag.any()
        # the extinction table needs the model atmosphere parameters at theta
        query = cols + [c for c in EXT_ATMOS if c not in cols] if use_table else cols
        res = np.atleast_2d(self._interp(q, query)).astype(float)
        out = res[:, :len(cols)]

        if is_mag.any():
            with np.errstate(divide='ignore', invalid='ignore'):
                d_mod = 5. * np.log10(1000. / plax) - 5.
            magcols = np.asarray(cols)[is_mag]
            if use_table:
                atm = {c: res[:, query.index(c)] for c in EXT_ATMOS}
                ax = self._ext.index_columns
                with np.errstate(divide='ignore', invalid='ignore'):
                    pts = [np.log10(atm['Teff']), atm['logg'], clip_inside(atm['feh'], ax[2]),
                           clip_inside(atm['afe'], ax[3]), R_V * ebv]
                A = np.atleast_2d(self._ext(pts, [MAG_TO_BC[c] for c in magcols])).astype(float)
            else:
                A = ebv[:, None] * np.array([extinction(c, 1.) for c in magcols])[None, :]
            out[:, is_mag] += d_mod[:, None] + A
        return out

    def interpolate(self, theta):
        return pd.DataFrame(self.evaluate(theta, self.keys), columns=self.keys)

    def local_hole_fraction(self, theta, n_max=200):
        ''' Fraction of samples (up to n_max, evenly spaced) whose neighbouring grid cell, one step up or
            down in any index dimension, is undefined although it lies inside the global grid: the sample
            sits against a local hole in the grid rather than its outer boundary. '''
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        if len(theta) > n_max:
            theta = theta[np.linspace(0, len(theta) - 1, n_max).astype(int)]
        hole = np.zeros(len(theta), dtype=bool)
        for d, ax in enumerate(self._interp.index_columns):
            ax = np.asarray(ax, dtype=float)
            i = np.clip(np.searchsorted(ax, theta[:, d], side='right') - 1, 0, len(ax) - 2)
            for centre, inside in (((ax[np.minimum(i + 1, len(ax) - 1)] + ax[np.minimum(i + 2, len(ax) - 1)]) / 2.,
                                    i + 2 < len(ax)),
                                   ((ax[np.maximum(i - 1, 0)] + ax[i]) / 2., i - 1 >= 0)):
                probe = theta.copy()
                probe[:, d] = centre
                nan = np.isnan(self.evaluate(probe, ['Teff'])[:, 0])
                hole |= nan & inside
        return float(hole.mean()) if len(hole) else 0.

    @property
    def nodes(self):
        if self._nodes is None:
            levels = [np.asarray(l, dtype=float) for l in self._interp.index_columns]
            idx = np.array(np.meshgrid(*levels, indexing='ij')).reshape(len(levels), -1).T
            vals = self._interp.grid.reshape(-1, self._interp.grid.shape[-1])
            df = pd.DataFrame(np.hstack([idx, vals]), columns=INDEX_NAMES + list(self._interp.columns))
            self._nodes = df.dropna(subset=['Teff']).reset_index(drop=True)
        return self._nodes


def gauss_prior(a, mu, sig):
    return np.exp(-0.5*(a-mu)**2/sig**2)


def distance_prior(d, lscale=1350.):
    ''' Exponentially decreasing space density prior (Bailer-Jones 2015) '''
    return (d**2/(2.0*lscale**3.))*np.exp(-d/lscale)


def ln_gauss_prior(x, mu, sig):
    return -0.5 * (x-mu)**2. / sig**2.

def ln_distance_prior(d, lscale=1350.):
    return 2.*np.log(d) - np.log(2.0*lscale**3.) - d/lscale


def ln_kroupa_prior(m):
    ''' Kroupa (2001) IMF, unnormalised; continuous at 0.5 Msun '''
    m = np.asarray(m, dtype=float)
    return np.where(m < 0.5, -1.3*np.log(m), np.log(0.5) - 2.3*np.log(m))


def extinction( mag_key, ebv ):

    ''' EXTINCTION LAW TAKEN FROM WANG & CHEN 2019, Table 3'''

    e_gprp = 1.303 * ebv

    if mag_key=='2MASS_Ks_mag':
        A = e_gprp * 0.186

    elif mag_key =='2MASS_H_mag':
        A = e_gprp * 0.313

    elif mag_key =='2MASS_J_mag':
        A = e_gprp * 0.582

    #elif mag_key=='K_mag': # NOTE: Johnson K
    #    A = e_gprp * 0.186

    elif mag_key =='J_mag':
        A = e_gprp * 0.582

    elif mag_key =='H_mag':
        A = e_gprp * 0.313

    elif mag_key == 'RP_mag':
        A = e_gprp * 1.429

    elif mag_key == 'BP_mag':
        A = e_gprp * 2.429

    elif mag_key == 'G_mag':
        A = e_gprp * 1.890

    elif mag_key == 'W1_mag':
        A = e_gprp * 0.094

    elif mag_key == 'W2_mag':
        A = e_gprp * 0.063

    elif mag_key == 'W3_mag':
        A = e_gprp * 0.095

    elif mag_key == 'U_mag':
        A = e_gprp * 3.7665

    elif mag_key == 'B_mag':
        A = e_gprp * 3.151
        
    elif mag_key == 'V_mag':
        A = e_gprp * 2.394
        
            
    else:
        warnings.warn('NO EXTINCTION COEFFICIENT FOR '+mag_key+'. ASSUMING NO EXTINCTION.')
        return 0.

    return A

    
