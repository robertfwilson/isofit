"""Build interferometric_dwarfs.csv. Run from data/benchmarks: python -I build_interferometric_dwarfs.py
Inputs: raw/B12_table6_parsed.csv, raw/B13_table3_parsed.csv (from parse_boyajian_tables.py)."""
import re, warnings, numpy as np, pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.simbad import Simbad
from astroquery.vizier import Vizier
from astroquery.gaia import Gaia
warnings.filterwarnings('ignore')
Simbad.TIMEOUT = 120
Simbad.add_votable_fields('pmra','pmdec','plx_value')

b12 = pd.read_csv('raw/B12_table6_parsed.csv'); b12['sample'] = 'B12'
b13 = pd.read_csv('raw/B13_table3_parsed.csv')
b13['sample'] = 'B13'
spt = b13.spt.astype(str)
keep = (spt.str.contains('V') & ~spt.str.contains('IV') & spt.str[0].isin(list('FGK'))
        & (b13.Teff < 7000))
print('B13 kept', keep.sum(), 'of', len(b13)); b13 = b13[keep].copy()
b13['name'] = 'HD ' + b13.hd.astype(str)
b13['feh_ref'] = 'Anderson&Francis2011'
rows = pd.concat([b12.drop(columns=['spt','n_meas']), b13[['name','feh','feh_ref','R','R_err','Teff','Teff_err','sample']]], ignore_index=True)

def simbad_name(n):
    m = re.fullmatch(r'GJ (\d+)([AB])?', n)
    cands = [n] + ([f'GJ {m[1]} {m[2]}'] if m and m[2] else [f'GJ {m[1]} A']) if m else [n]
    for c in cands:
        t = Simbad.query_object(c)
        if t is not None and len(t): return c
    raise ValueError(n)

GAIA_COLS = ('source_id,ra,dec,pmra,pmdec,parallax,parallax_error,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,'
             'phot_g_mean_flux_over_error,phot_bp_mean_flux_over_error,phot_rp_mean_flux_over_error,'
             'nu_eff_used_in_astrometry,pseudocolour,ecl_lat,astrometric_params_solved,ruwe')
out = []; notes = []
for _, r in rows.iterrows():
    rec = dict(name=r['name'], R_interf=r.R, R_interf_err=r.R_err, Teff_interf=r.Teff, Teff_interf_err=r.Teff_err,
               feh=r.feh, feh_err=np.nan, feh_ref=r.feh_ref, sample=r['sample'])
    sn = simbad_name(r['name'])
    ids = Simbad.query_objectids(sn)
    idl = [str(x) for x in ids['id']] if ids is not None else []
    gid = [x.split()[-1] for x in idl if x.startswith('Gaia DR3')]
    hip = [x.split()[-1] for x in idl if x.startswith('HIP')]
    tm = [x.split()[-1] for x in idl if x.startswith('2MASS J')]
    sb = Simbad.query_object(sn)
    sc = SkyCoord(sb['ra'][0] * u.deg, sb['dec'][0] * u.deg)
    rec['_hip'] = hip[0] if hip else ''
    # Gaia
    g = None
    if gid:
        g = Gaia.launch_job(f'SELECT {GAIA_COLS} FROM gaiadr3.gaia_source WHERE source_id={gid[0]}').get_results()
        g = g[0] if len(g) else None
    if g is None:
        # propagate J2000 -> 2016 using SIMBAD PM
        pmra, pmdec = sb['pmra'][0], sb['pmdec'][0]
        dt = 16.0
        ra = sb['ra'][0] + pmra * dt / 3.6e6 / np.cos(np.radians(sb['dec'][0])); dec = sb['dec'][0] + pmdec * dt / 3.6e6
        t = Gaia.launch_job(f'SELECT {GAIA_COLS} FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE({ra},{dec},{10/3600}))').get_results()
        notes.append(f'{r["name"]}: no Gaia DR3 id in SIMBAD; cone gave {len(t)} candidates')
        if len(t):
            t = t[np.argsort(t['phot_g_mean_mag'])]; g = t[0]
    rec['_sra'], rec['_sdec'] = sb['ra'][0], sb['dec'][0]
    if g is not None:
        for k, c in [('source_id','source_id'),('plx','parallax'),('plx_err','parallax_error'),('G','phot_g_mean_mag'),
                     ('BP','phot_bp_mean_mag'),('RP','phot_rp_mean_mag'),('G_foe','phot_g_mean_flux_over_error'),
                     ('BP_foe','phot_bp_mean_flux_over_error'),('RP_foe','phot_rp_mean_flux_over_error'),
                     ('nu_eff','nu_eff_used_in_astrometry'),('pseudocolour','pseudocolour'),('ecl_lat','ecl_lat'),
                     ('astrometric_params_solved','astrometric_params_solved'),('ruwe','ruwe')]:
            v = g[c]; rec[k] = (np.nan if np.ma.is_masked(v) else (str(int(v)) if k == 'source_id' else v))
        rec['ra'], rec['dec'] = g['ra'], g['dec']
        rec['_gpmra'], rec['_gpmdec'] = g['pmra'], g['pmdec']
    # 2MASS
    V2 = Vizier(columns=['2MASS','RAJ2000','DEJ2000','Jmag','e_Jmag','Hmag','e_Hmag','Kmag','e_Kmag','Qflg'], row_limit=5)
    t2 = None
    if tm:
        res = V2.query_constraints(catalog='II/246/out', **{'2MASS': tm[0]})
        if len(res) and len(res[0]): t2 = res[0][0]
    if t2 is None:
        res = V2.query_region(sc, radius=5 * u.arcsec, catalog='II/246/out')
        if len(res) and len(res[0]): t2 = res[0][0]; notes.append(f'{r["name"]}: 2MASS by position')
    if t2 is not None:
        for k, c in [('J','Jmag'),('J_err','e_Jmag'),('H','Hmag'),('H_err','e_Hmag'),('Ks','Kmag'),('Ks_err','e_Kmag'),('tmass_qual','Qflg')]:
            v = t2[c]; rec[k] = '' if np.ma.is_masked(v) else v
        rec['_sep2m'] = sc.separation(SkyCoord(t2['RAJ2000'] * u.deg, t2['DEJ2000'] * u.deg)).arcsec
    else:
        notes.append(f'{r["name"]}: no 2MASS')
    out.append(rec); print(r['name'], rec.get('source_id'), rec.get('G'), rec.get('plx'), flush=True)
df = pd.DataFrame(out)
df.to_pickle('raw/stage1.pkl')
print('\n'.join(notes))
