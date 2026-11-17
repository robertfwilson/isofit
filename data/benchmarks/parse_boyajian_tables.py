"""Extract Boyajian+2012 Table 6 and Boyajian+2013 Table 3 from PDF text (pymupdf).
Usage: python -I parse_boyajian_tables.py B12.pdf B13.pdf outdir
(Machine-readable versions of these tables are not in VizieR J/ApJ/757/112 or J/ApJ/771/40.)"""
import sys, re, csv, fitz
b12, b13, out = sys.argv[1:4]
def text(p):
    return '\n'.join(pg.get_text() for pg in fitz.open(p))
PM = r'([\d.]+) ± ([\d.]+)'
# ---- B12 table 6
t = text(b12)
i = t.index('Fundamental Parameters'); j = t.index('Note. — The top portion', i)
s = t[i:j].replace('\n', '|')
rows = {}
# main rows: Name|Type|FeH|ref|R ± e|rref|Fbol ± e|L ± e|Teff ± e|Mass|LxLbol
pat = re.compile(r'\|(GJ \d+[AB]?)(†{0,2})\|([^|]+)\|([−\-\d.]+)\|(\d)\|' + PM + r'\|([^|]+)\|[^|]*\|[^|]*\|[^|]*\|' + PM + r'\|')
# simpler: tokenise by '|' and walk
tok = s.split('|')
k = 0; recs = []
while k < len(tok):
    if re.fullmatch(r'GJ \d+[AB]?(†{0,2})', tok[k]) and k + 10 < len(tok) and re.fullmatch(r'[−\-]?\d*\.?\d+', tok[k+2].replace('−','-')):
        r = tok[k:k+12]
        mR = re.match(PM, r[4])
        mT = next(m for m in (re.fullmatch(r'(\d{4}) ± (\d+)', x) for x in r[6:]) if m)
        recs.append(dict(name=re.sub('[†]', '', r[0]), spt=r[1], feh=float(r[2].replace('−','-')), feh_ref=r[3],
                         R=float(mR[1]), R_err=float(mR[2]), rref=r[5], Teff=float(mT[1]), Teff_err=float(mT[2])))
        k += 11
    else:
        k += 1
# averaged block
avg = {}
for m in re.finditer(r'\|(GJ \d+[AB]?)\|([\d.]+)±([\d.]+)\|(\d+)±(\d+)\|', s):
    avg[m[1]] = (float(m[2]), float(m[3]), float(m[4]), float(m[5]))
fehref = {'1':'Neves+2011','2':'Anderson&Francis2011','3':'Rojas-Ayala+2012','4':'Boyajian+2008','5':'Edvardsson+1993','6':'Bonfils+2005'}
final = {}
for r in recs:
    final.setdefault(r['name'], []).append(r)
with open(f'{out}/B12_table6_parsed.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['name','spt','feh','feh_ref','R','R_err','Teff','Teff_err','n_meas'])
    for n, lst in final.items():
        r = lst[0]
        if n in avg: R, Re, T, Te = avg[n]
        else: R, Re, T, Te = r['R'], r['R_err'], r['Teff'], r['Teff_err']
        w.writerow([n, r['spt'], r['feh'], fehref[r['feh_ref']], R, Re, T, Te, len(lst)])
print('B12 stars', len(final), 'avg', len(avg))
# ---- B13 table 3
t = text(b13)
i = t.index('Angular Diameter Anthology'); j = t.index('Note. — All measurements of stellar radii', i)
s = t[i:j].replace('\n', '|')
tok = s.split('|')
recs = []; k = 0; first = {}
while k < len(tok):
    if re.fullmatch(r'\d{2,6}(†(,d)?)?', tok[k]) and k + 9 < len(tok) and re.match(PM, tok[k+3] or ''):
        r = tok[k:k+10]
        mR = re.match(PM, r[3]); mT = re.match(PM, r[7])
        fe = r[2].replace('−','-')
        recs.append(dict(hd=re.sub(r'†.*', '', r[0]), spt=r[1], feh=(float(fe) if re.fullmatch(r'-?[\d.]+', fe) else None),
                         R=float(mR[1]), R_err=float(mR[2]), rref=r[4], Teff=float(mT[1]), Teff_err=float(mT[2])))
        k += 10
    else: k += 1
avg = {}
for m in re.finditer(r'\|(\d{2,6})\|([\d.]+) ± ([\d.]+)\|(\d+) ± (\d+)\|[\d.]+\|[\d.]+', s):
    avg[m[1]] = (float(m[2]), float(m[3]), float(m[4]), float(m[5]))
by = {}
for r in recs: by.setdefault(r['hd'], []).append(r)
with open(f'{out}/B13_table3_parsed.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['hd','spt','feh','R','R_err','Teff','Teff_err','n_meas','rref'])
    for hd, lst in by.items():
        r = lst[0]
        if hd in avg: R, Re, T, Te = avg[hd]
        else: R, Re, T, Te = r['R'], r['R_err'], r['Teff'], r['Teff_err']
        w.writerow([hd, r['spt'], '' if r['feh'] is None else r['feh'], R, Re, T, Te, len(lst), r['rref']])
print('B13 stars', len(by), 'avg', len(avg), 'rows', len(recs))
