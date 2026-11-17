"""Stage 2: retry 2MASS for high-PM stars missed by 5" cone, write final CSV. Run after build script."""
import warnings, numpy as np, pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.simbad import Simbad
from astroquery.vizier import Vizier
warnings.filterwarnings('ignore')
Simbad.add_votable_fields('pmra', 'pmdec')
d = pd.read_pickle('raw/stage1.pkl')
V2 = Vizier(columns=['2MASS','RAJ2000','DEJ2000','Jmag','e_Jmag','Hmag','e_Hmag','Kmag','e_Kmag','Qflg'], row_limit=20)
for i in d.index[d.tmass_qual.isna()]:
    sn = d.at[i, 'name']
    if sn == 'HD 128620': continue  # alpha Cen A: only blended AB 2MASS entry, left empty
    sb = Simbad.query_object(sn)
    if sb is None or len(sb) == 0: sb = Simbad.query_object(sn + ' A')
    pmra, pmdec = float(sb['pmra'][0]), float(sb['pmdec'][0])
    ra = sb['ra'][0] - pmra / 3.6e6 / np.cos(np.radians(sb['dec'][0])); dec = sb['dec'][0] - pmdec / 3.6e6  # 1 yr back
    c = SkyCoord(ra * u.deg, dec * u.deg)
    t = V2.query_region(c, radius=15 * u.arcsec, catalog='II/246/out')[0]
    t = t[np.argsort(c.separation(SkyCoord(t['RAJ2000'], t['DEJ2000'])).arcsec)][0]
    for k, cc in [('J','Jmag'),('J_err','e_Jmag'),('H','Hmag'),('H_err','e_Hmag'),('Ks','Kmag'),('Ks_err','e_Kmag'),('tmass_qual','Qflg')]:
        d.at[i, k] = t[cc]
# HD 128620 coords from SIMBAD
j = d.index[d.name == 'HD 128620'][0]; d.at[j, 'ra'] = d.at[j, '_sra']; d.at[j, 'dec'] = d.at[j, '_sdec']
cols = ['name','source_id','ra','dec','R_interf','R_interf_err','Teff_interf','Teff_interf_err','feh','feh_err','feh_ref','plx','plx_err',
        'G','BP','RP','G_foe','BP_foe','RP_foe','nu_eff','pseudocolour','ecl_lat','astrometric_params_solved','ruwe',
        'J','J_err','H','H_err','Ks','Ks_err','tmass_qual','sample']
d['astrometric_params_solved'] = d['astrometric_params_solved'].astype('Int64')
d[cols].to_csv('interferometric_dwarfs.csv', index=False)
print(len(d))
