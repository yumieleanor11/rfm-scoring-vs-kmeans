"""
Replikasi analisis paper (v4): RFM Scoring vs RFM K-Means (validitas per periode + stabilitas temporal).
RFM Scoring utama = "value-based": pelanggan bernilai sama selalu mendapat skor/segmen sama (ukuran segmen TIDAK dipaksa sama).
Varian equal-frequency (dipaksa sama besar) hanya dipakai sebagai analisis sensitivitas.
Cara pakai:
    pip install pandas numpy scikit-learn scipy openpyxl matplotlib
    python run_analysis.py --data folder_berisi_xlsx
Folder data harus berisi:
    online_retail_2009-2010.xlsx
    online_retail_2010-2011.xlsx
Hasil dicetak di layar dan disimpan ke folder 'hasil/'.
"""
import argparse, os, json, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score as CK
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             adjusted_rand_score as ARI, normalized_mutual_info_score as NMI)
warnings.filterwarnings('ignore')

ap = argparse.ArgumentParser(); ap.add_argument('--data', default='.'); ap.add_argument('--out', default='hasil')
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
T1, T2, T3 = pd.Timestamp('2009-12-01'), pd.Timestamp('2010-12-01'), pd.Timestamp('2011-12-01')
K = 4
RES = {}

# ------------------------------------------------------------------ data
def load(i, name):
    cache = os.path.join(args.out, f'p{i}.pkl')
    if os.path.exists(cache): return pd.read_pickle(cache)
    df = pd.read_excel(os.path.join(args.data, name)); df.to_pickle(cache); return df

def clean(raw):
    d = raw.dropna(subset=['Customer ID'])
    d = d[~d['Invoice'].astype(str).str.startswith('C')]
    d = d[(d['Quantity'] > 0) & (d['Price'] > 0)].copy()
    d['TotalPrice'] = d['Quantity'] * d['Price']; d['Customer ID'] = d['Customer ID'].astype(int)
    return d

def rfm_table(d, ref):
    g = d.groupby('Customer ID')
    return pd.DataFrame({'Recency': g['InvoiceDate'].apply(lambda x: (ref - x.max()).days),
                         'Frequency': g['Invoice'].nunique(), 'Monetary': g['TotalPrice'].sum()}).reset_index()

raw1, raw2 = load(1, 'online_retail_2009-2010.xlsx'), load(2, 'online_retail_2010-2011.xlsx')
ov1 = raw1[raw1.InvoiceDate >= T2]; ov2 = raw2[raw2.InvoiceDate < pd.Timestamp('2010-12-10')]
print(f'Baris sheet: {len(raw1):,} dan {len(raw2):,}; baris tumpang tindih 1-9 Des 2010: {len(ov1):,} / {len(ov2):,}')
w1 = raw1[(raw1.InvoiceDate >= T1) & (raw1.InvoiceDate < T2)]; w2 = raw2[(raw2.InvoiceDate >= T2) & (raw2.InvoiceDate < T3)]
d1, d2 = clean(w1), clean(w2)
for nm, w, d in [('P1', w1, d1), ('P2', w2, d2)]:
    print(f'{nm}: baris periode {len(w):,}, ID kosong {w["Customer ID"].isna().mean()*100:.1f}%, setelah bersih {len(d):,} '
          f'(buang {(1-len(d)/len(w))*100:.1f}%), pelanggan {d["Customer ID"].nunique():,}')
r1, r2 = rfm_table(d1, T2), rfm_table(d2, T3)
common = np.intersect1d(r1['Customer ID'], r2['Customer ID'])
i1 = r1['Customer ID'].isin(common).values; i2 = r2['Customer ID'].isin(common).values
print(f'Pelanggan di kedua periode: {len(common):,} ({len(common)/len(r1)*100:.1f}% dari P1)')

# ------------------------------------------------------------------ segmentasi
def tf(r):
    X = r[['Recency', 'Frequency', 'Monetary']].astype(float).copy()
    X['Frequency'] = np.log1p(X['Frequency']); X['Monetary'] = np.log1p(X['Monetary']); return X

def scoring(rfm, seed=None, k=K):
    d = rfm if seed is None else rfm.iloc[np.random.default_rng(seed).permutation(len(rfm))]
    r = pd.qcut(d['Recency'], 4, labels=[4, 3, 2, 1]).astype(int)
    f = pd.qcut(d['Frequency'].rank(method='first'), 4, labels=[1, 2, 3, 4]).astype(int)
    m = pd.qcut(d['Monetary'].rank(method='first'), 4, labels=[1, 2, 3, 4]).astype(int)
    s = r + f + m
    seg = pd.qcut(s.rank(method='first'), k, labels=list(range(1, k + 1))).astype(int)
    seg = seg.reindex(rfm.index).values
    return seg, np.c_[r.reindex(rfm.index), f.reindex(rfm.index), m.reindex(rfm.index)]

def fixed_scores(p1, p):
    q = {c: np.quantile(p1[c], [.25, .5, .75]) for c in ['Recency', 'Frequency', 'Monetary']}
    R = 4 - sum((p['Recency'] > x).astype(int) for x in q['Recency'])
    F = 1 + sum((p['Frequency'] > x).astype(int) for x in q['Frequency'])
    M = 1 + sum((p['Monetary'] > x).astype(int) for x in q['Monetary'])
    return R.values, F.values, M.values

def scoring_fixed(p1, p, k=K):
    s1 = pd.Series(sum(fixed_scores(p1, p1)))
    cum = s1.value_counts().sort_index().cumsum() / len(s1)
    cuts = [cum.index[np.argmax(cum.values >= j / k)] for j in range(1, k)]
    s = sum(fixed_scores(p1, p))
    return 1 + sum((s > c).astype(int) for c in cuts)

def order_map(score): return {old: new + 1 for new, old in enumerate(np.argsort(score))}

def km_refit(rfm, seed=42, k=K):
    X = StandardScaler().fit_transform(tf(rfm)); km = KMeans(k, random_state=seed, n_init=10).fit(X)
    lab = km.labels_; raw = tf(rfm).values
    cent = np.array([raw[lab == c].mean(0) for c in range(k)])
    comp = km.cluster_centers_[:, 1] + km.cluster_centers_[:, 2] - km.cluster_centers_[:, 0]
    mon = np.array([rfm['Monetary'].values[lab == c].mean() for c in range(k)])
    return lab, cent, comp, mon, X

def km_pair(a, b, seed=42, k=K, mode='hungarian'):
    l1, c1, comp1, mon1, X1 = km_refit(a, seed, k); l2, c2, comp2, mon2, X2 = km_refit(b, seed, k)
    if mode == 'monetary':
        m1, m2 = order_map(mon1), order_map(mon2)
        return np.vectorize(m1.get)(l1), np.vectorize(m2.get)(l2), X1, X2
    pooled = np.vstack([tf(a).values, tf(b).values]).std(0)
    cost = (((c1[:, None, :] - c2[None, :, :]) / pooled) ** 2).sum(2)
    ri, ci = linear_sum_assignment(cost); match = {int(c): int(r) for r, c in zip(ri, ci)}
    o1 = order_map(comp1)
    return np.vectorize(o1.get)(l1), np.vectorize(lambda x: o1[match[x]])(l2), X1, X2

def km_fixed(a, b, seed=42, k=K):
    sc = StandardScaler().fit(tf(a)); X1, X2 = sc.transform(tf(a)), sc.transform(tf(b))
    km = KMeans(k, random_state=seed, n_init=10).fit(X1)
    o = order_map(km.cluster_centers_[:, 1] + km.cluster_centers_[:, 2] - km.cluster_centers_[:, 0])
    return np.vectorize(o.get)(km.predict(X1)), np.vectorize(o.get)(km.predict(X2))

# ------------------------------------------------------------------ metrik
def stab(a, b, k=K):
    jac = [((a == s) & (b == s)).sum() / ((a == s) | (b == s)).sum() for s in range(1, k + 1) if ((a == s) | (b == s)).sum()]
    return dict(same=(a == b).mean() * 100, shift=np.abs(a - b).mean(), rho=spearmanr(a, b)[0],
                ari=ARI(a, b), nmi=NMI(a, b), jac=float(np.mean(jac)))
def chance(a, b, k=K): return sum((a == s).mean() * (b == s).mean() for s in range(1, k + 1)) * 100
def eta2(v, lab):
    v = np.asarray(v, float); g = v.mean()
    return sum((lab == s).sum() * (v[lab == s].mean() - g) ** 2 for s in np.unique(lab)) / ((v - g) ** 2).sum()
def show(nm, d): print(f'  {nm:42s}' + ' '.join(f'{k}={d[k]:.3f}' for k in ['same', 'shift', 'rho', 'ari', 'nmi', 'jac']))
keys = ['same', 'shift', 'rho', 'ari', 'nmi', 'jac']
mean_of = lambda L: {k: float(np.mean([x[k] for x in L])) for k in keys}

# ================================================================== RFM Scoring value-based (utama)
def vb_scores(r, cuts=None):
    c = cuts or {d: np.quantile(r[d], [.25, .5, .75]) for d in ['Recency', 'Frequency', 'Monetary']}
    R = 4 - sum((r['Recency'].values > x).astype(int) for x in c['Recency'])
    F = 1 + sum((r['Frequency'].values > x).astype(int) for x in c['Frequency'])
    M = 1 + sum((r['Monetary'].values > x).astype(int) for x in c['Monetary'])
    return np.c_[R, F, M], c
def comp_cuts(S, k=4):
    s = pd.Series(S.sum(1)); cum = s.value_counts().sort_index().cumsum() / len(s)
    return [cum.index[np.argmax(cum.values >= j / k)] for j in range(1, k)]
def sc_vb(r, k=4, rules=None):
    if rules is None:
        S, c = vb_scores(r); rules = (c, comp_cuts(S, k))
    else: S, _ = vb_scores(r, rules[0])
    seg = 1 + sum((S.sum(1) > x).astype(int) for x in rules[1]); return seg, S, rules
def st2(a, b, k=K):
    d = stab(a, b, k); d['kappa'] = CK(a, b); d['wkappa'] = CK(a, b, weights='quadratic'); d['p0'] = chance(a, b, k); return d
K9 = ['same', 'shift', 'rho', 'ari', 'nmi', 'jac', 'kappa', 'wkappa', 'p0']
fx = lambda L: {k: float(np.mean([x[k] for x in L])) for k in K9}
def pr(nm, d): print(f'  {nm:38s}' + ' '.join(f'{q}={d[q]:.3f}' for q in K9))

v1, S1, rule1 = sc_vb(r1); v2, S2, rule2 = sc_vb(r2); z2, _, _ = sc_vb(r2, rules=rule1)
ka, kb, _, _ = km_pair(r1, r2, 42)
print('\nAturan Scoring P1: potongan kuartil', {k: np.round(v, 1).tolist() for k, v in rule1[0].items()}, '| potongan skor gabungan', [int(x) for x in rule1[1]])
print('Ukuran segmen Scoring P1', np.bincount(v1)[1:], 'P2', np.bincount(v2)[1:], '| K-Means P1', np.bincount(ka)[1:], 'P2', np.bincount(kb)[1:])

# ================================================================== 1. profil segmen
print('\n=== 1. Profil segmen ===')
for pn, r, vs, ks_ in [('P1', r1, v1, ka), ('P2', r2, v2, kb)]:
    for nm, lab in [('RFM Scoring (value-based)', vs), ('K-Means', ks_)]:
        g = r.assign(seg=lab).groupby('seg').agg(n=('Recency', 'size'), R=('Recency', 'mean'), F=('Frequency', 'mean'), M=('Monetary', 'mean'), tot=('Monetary', 'sum'))
        g['rev%'] = g.tot / g.tot.sum() * 100; print(pn, nm); print(g.drop(columns='tot').round(1))
        g.drop(columns='tot').round(2).to_csv(os.path.join(args.out, f'profil_{nm.split()[0]}_{pn}.csv'))
# ================================================================== 2. stabilitas
print('\n=== 2. Stabilitas temporal (n = %d) ===' % len(common))
R = {}
R['RFM Scoring value-based (UTAMA)'] = st2(v1[i1], v2[i2]); R['K-Means refit+Hungarian (UTAMA, 20 seed)'] = fx([st2(*(lambda a, b: (a[i1], b[i2]))(*km_pair(r1, r2, s)[:2])) for s in range(20)])
R['Scoring equal-size, tie acak (100)'] = fx([st2(scoring(r1, s)[0][i1], scoring(r2, s + 1000)[0][i2]) for s in range(100)])
R['Scoring equal-size, tie ID'] = st2(scoring(r1)[0][i1], scoring(r2)[0][i2]); R['Scoring aturan beku dari P1'] = st2(v1[i1], z2[i2])
R['K-Means model dilatih pada P1'] = fx([st2(*(lambda a, b: (a[i1], b[i2]))(*km_fixed(r1, r2, s))) for s in range(20)])
o1, o2, _, _ = km_pair(r1, r2, 42, mode='monetary'); R['K-Means label urut Monetary'] = st2(o1[i1], o2[i2])
p1c, p2c = r1[i1].reset_index(drop=True), r2[i2].reset_index(drop=True)
zz = lambda p: -p['Recency'].rank() + p['Frequency'].rank() + p['Monetary'].rank()
q4 = lambda u: pd.qcut(u.rank(method='first'), 4, labels=[1, 2, 3, 4]).astype(int).values
R['Batas atas: kuartil komposit mentah'] = st2(q4(zz(p1c)), q4(zz(p2c))); R['Batas atas: kuartil Monetary'] = st2(q4(p1c['Monetary']), q4(p2c['Monetary']))
for k_, v_ in R.items(): pr(k_, v_)
print('  Spearman variabel mentah antartahun:', {c: round(spearmanr(p1c[c], p2c[c])[0], 3) for c in ['Recency', 'Frequency', 'Monetary']})
print('  Ukuran segmen dalam 2,713 pelanggan: Scoring P1', np.bincount(v1[i1], minlength=5)[1:], '| K-Means P1', np.bincount(ka[i1])[1:])
rr = np.random.default_rng(0)
for nm, a, b in [('Scoring', v1[i1], v2[i2]), ('K-Means', ka[i1], kb[i2])]:
    nul = [(rr.permutation(b) == a).mean() * 100 for _ in range(1000)]; print(f'  Null permutasi {nm}: rata-rata {np.mean(nul):.1f}%, persentil 95 = {np.percentile(nul, 95):.1f}%')
# ================================================================== 3. bootstrap
print('\n=== 3. Bootstrap 2000x: selisih K-Means - Scoring (rata-rata, 95%% CI) ===')
rng = np.random.default_rng(11); n = i1.sum(); B = 2000
for nm, (x, y) in [('vs Scoring value-based (utama)', (v1[i1], v2[i2])), ('vs Scoring aturan beku P1', (v1[i1], z2[i2]))]:
    out = {q: [] for q in ['same', 'kappa', 'wkappa', 'rho', 'ari', 'nmi', 'shift']}
    for _ in range(B):
        ix = rng.integers(0, n, n); s_ = st2(x[ix], y[ix]); k_ = st2(ka[i1][ix], kb[i2][ix])
        for q in out: out[q].append(k_[q] - s_[q])
    print(' ', nm, {q: (round(float(np.mean(v)), 3), [round(float(t), 3) for t in np.percentile(v, [2.5, 97.5])]) for q, v in out.items()})
# ================================================================== 4. validitas per periode
print('\n=== 4. Validitas per periode (siapa unggul) ===')
def val(r, S, sc, km):
    Xs = StandardScaler().fit_transform(tf(r)); t = tf(r); Sz = S.astype(float); o = {}
    for nm, lab in [('Scoring', sc), ('K-Means', km)]:
        o[nm] = dict(sil_log=silhouette_score(Xs, lab), dbi_log=davies_bouldin_score(Xs, lab), sil_score=silhouette_score(Sz, lab), dbi_score=davies_bouldin_score(Sz, lab),
                     eta=np.mean([eta2(t[c].values, lab) for c in ['Recency', 'Frequency', 'Monetary']]))
    return o
higher = {'sil_log': True, 'dbi_log': False, 'sil_score': True, 'dbi_score': False, 'eta': True}
for pn, r, S, sc, km in [('P1', r1, S1, v1, ka), ('P2', r2, S2, v2, kb)]:
    V = val(r, S, sc, km); w = {'Scoring': 0, 'K-Means': 0}; print(f' {pn}:')
    for c, hi in higher.items():
        a, b = V['Scoring'][c], V['K-Means'][c]; win = 'Scoring' if (a > b) == hi else 'K-Means'; w[win] += 1
        print(f'    {c:10s} Scoring={a:.3f} K-Means={b:.3f}  -> {win}')
    print('    jumlah kriteria internal dimenangkan:', w)
m2 = r2.set_index('Customer ID')['Monetary']; sp = r1['Customer ID'].map(m2).fillna(0).values; ret = (sp > 0).astype(float); ls = np.log1p(sp)
print(' Validitas prediktif (hanya P1 -> P2; data berakhir setelah P2):')
print('    eta2 belanja  Scoring=%.3f K-Means=%.3f | eta2 kembali Scoring=%.3f K-Means=%.3f | referensi r2 log Monetary=%.3f' % (eta2(ls, v1), eta2(ls, ka), eta2(ret, v1), eta2(ret, ka), np.corrcoef(np.log1p(r1['Monetary']), ls)[0, 1] ** 2))
print('    (Scoring equal-size tie acak: eta2 belanja = %.3f)' % eta2(ls, scoring(r1, 0)[0]))
rg = np.random.default_rng(5); n1 = len(r1); ds, dr = [], []
for _ in range(2000):
    ix = rg.integers(0, n1, n1); ds.append(eta2(ls[ix], v1[ix]) - eta2(ls[ix], ka[ix])); dr.append(eta2(ret[ix], v1[ix]) - eta2(ret[ix], ka[ix]))
print('    Bootstrap Scoring - K-Means: belanja %.4f %s | kembali %.4f %s' % (np.mean(ds), np.round(np.percentile(ds, [2.5, 97.5]), 4), np.mean(dr), np.round(np.percentile(dr, [2.5, 97.5]), 4)))
# ================================================================== 4b. ketidakpastian validitas (bootstrap, berpasangan per pelanggan)
VAL_B = 500  # silhouette adalah O(n^2); subsample 1500 dari ~4300 agar 500x bootstrap tetap cepat tanpa mengubah intinya
print(f'\n=== 4b. Bootstrap {VAL_B}x selisih validitas (K-Means - Scoring), per periode (silhouette disubsample 1500 pelanggan/resample) ===')
VAL_CRIT = ['sil_log', 'dbi_log', 'sil_score', 'dbi_score', 'eta']
val_ci = {}
rngv = np.random.default_rng(23)
for pn, r, S, sc, km in [('P1', r1, S1, v1, ka), ('P2', r2, S2, v2, kb)]:
    Xs = StandardScaler().fit_transform(tf(r)); t = tf(r); Sz = S.astype(float); n = len(r)
    out = {c: [] for c in VAL_CRIT}
    for _ in range(VAL_B):
        ix = rngv.integers(0, n, n)
        sc_b, km_b = sc[ix], km[ix]
        if len(np.unique(sc_b)) < 2 or len(np.unique(km_b)) < 2:
            continue
        Xs_b, Sz_b = Xs[ix], Sz[ix]
        tb = {c: t[c].values[ix] for c in ['Recency', 'Frequency', 'Monetary']}
        ss = dict(sample_size=1500, random_state=0)
        out['sil_log'].append(silhouette_score(Xs_b, km_b, **ss) - silhouette_score(Xs_b, sc_b, **ss))
        out['dbi_log'].append(davies_bouldin_score(Xs_b, km_b) - davies_bouldin_score(Xs_b, sc_b))
        out['sil_score'].append(silhouette_score(Sz_b, km_b, **ss) - silhouette_score(Sz_b, sc_b, **ss))
        out['dbi_score'].append(davies_bouldin_score(Sz_b, km_b) - davies_bouldin_score(Sz_b, sc_b))
        eta_s = np.mean([eta2(tb[c], sc_b) for c in ['Recency', 'Frequency', 'Monetary']])
        eta_k = np.mean([eta2(tb[c], km_b) for c in ['Recency', 'Frequency', 'Monetary']])
        out['eta'].append(eta_k - eta_s)
    val_ci[pn] = {c: (float(np.mean(v)), [float(x) for x in np.percentile(v, [2.5, 97.5])]) for c, v in out.items()}
    print(f'  {pn} (K-Means - Scoring):', {c: (round(m, 4), [round(x, 4) for x in ci]) for c, (m, ci) in val_ci[pn].items()})
# ================================================================== 4c. sensitivitas validitas K-Means terhadap seed
print('\n=== 4c. Sensitivitas validitas K-Means terhadap seed acak (20 seed, k=4) ===')
seed_ci = {}
for pn, r, S in [('P1', r1, S1), ('P2', r2, S2)]:
    Xs = StandardScaler().fit_transform(tf(r)); Sz = S.astype(float)
    vals = {c: [] for c in ['sil_log', 'dbi_log', 'sil_score', 'dbi_score']}
    for s in range(20):
        km_s = KMeans(K, random_state=s, n_init=10).fit_predict(Xs)
        vals['sil_log'].append(silhouette_score(Xs, km_s)); vals['dbi_log'].append(davies_bouldin_score(Xs, km_s))
        vals['sil_score'].append(silhouette_score(Sz, km_s)); vals['dbi_score'].append(davies_bouldin_score(Sz, km_s))
    seed_ci[pn] = {c: (float(np.mean(v)), float(np.std(v))) for c, v in vals.items()}
    print(f'  {pn} (rata-rata ± SD atas 20 seed):', {c: (round(m, 4), round(s, 4)) for c, (m, s) in seed_ci[pn].items()})
print('  (Dibandingkan dengan seed=42 tunggal di Tabel III/IV, untuk mengecek apakah angka itu representatif atau kebetulan.)')
# ================================================================== 5. sensitivitas k
print('\n=== 5. Sensitivitas k (seed 42) ===')
F = {}
for k in [3, 4, 5, 6]:
    a1, _, _ = sc_vb(r1, k); a2, _, _ = sc_vb(r2, k); kk1, kk2, Xa, Xb = km_pair(r1, r2, 42, k); sa = st2(a1[i1], a2[i2], k); sk = st2(kk1[i1], kk2[i2], k)
    F[k] = dict(sil_km=np.mean([silhouette_score(Xa, kk1), silhouette_score(Xb, kk2)]), sil_sc=np.mean([silhouette_score(Xa, a1), silhouette_score(Xb, a2)]), kappa_km=sk['kappa'], kappa_sc=sa['kappa'])
    print(f"  k={k}: Silhouette KM={F[k]['sil_km']:.3f} SC={F[k]['sil_sc']:.3f} | %same KM={sk['same']:.1f} SC={sa['same']:.1f} | kappa KM={sk['kappa']:.3f} SC={sa['kappa']:.3f} | wkappa KM={sk['wkappa']:.3f} SC={sa['wkappa']:.3f} | NMI KM={sk['nmi']:.3f} SC={sa['nmi']:.3f}")
print('  Silhouette dan inersia K-Means menurut k (P1):'); prev = None
for k in range(2, 9):
    l, _, _, _, Xs = km_refit(r1, 42, k); inr = KMeans(k, random_state=42, n_init=10).fit(Xs).inertia_
    print(f'    k={k} silhouette={silhouette_score(Xs, l):.3f} inersia={inr:.0f}' + (f' (turun {100*(1-inr/prev):.0f}%)' if prev else '')); prev = inr
# ================================================================== 6. sensitivitas kode non-produk
print('\n=== 6. Sensitivitas: kode non-produk dibuang ===')
def clean_np(raw):
    d = clean(raw); sc = d['StockCode'].astype(str).str.upper()
    bad = sc.isin(['POST', 'DOT', 'M', 'BANK CHARGES', 'AMAZONFEE', 'ADJUST', 'ADJUST2', 'TEST001', 'TEST002', 'D', 'S', 'B', 'CRUK', 'PADS']) | sc.str.startswith('GIFT'); return d[~bad].copy(), int(bad.sum())
(c1, b1), (c2, b2) = clean_np(w1), clean_np(w2); q1, q2 = rfm_table(c1, T2), rfm_table(c2, T3)
cm = np.intersect1d(q1['Customer ID'], q2['Customer ID']); j1 = q1['Customer ID'].isin(cm).values; j2 = q2['Customer ID'].isin(cm).values
x1, _, _ = sc_vb(q1); x2, _, _ = sc_vb(q2)
print(f'  baris dibuang {b1:,} / {b2:,}; pelanggan di kedua periode {len(cm):,}; Scoring %same={st2(x1[j1], x2[j2])["same"]:.1f}; K-Means %same={np.mean([st2(*(lambda a, b: (a[j1], b[j2]))(*km_pair(q1, q2, s)[:2]))["same"] for s in range(20)]):.1f}')
# ================================================================== grafik
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ks_ = [3, 4, 5, 6]; fig, ax = plt.subplots(1, 2, figsize=(7, 3))
    ax[0].plot(ks_, [F[k]['sil_km'] for k in ks_], 'o-', label='K-Means'); ax[0].plot(ks_, [F[k]['sil_sc'] for k in ks_], 's--', label='RFM Scoring')
    ax[0].set_xlabel('k'); ax[0].set_ylabel('Silhouette'); ax[0].legend()
    ax[1].plot(ks_, [F[k]['kappa_km'] for k in ks_], 'o-'); ax[1].plot(ks_, [F[k]['kappa_sc'] for k in ks_], 's--'); ax[1].set_xlabel('k'); ax[1].set_ylabel("Cohen's kappa P1 vs P2")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, 'sensitivitas_k.png'), dpi=200)
except Exception as e: print('Grafik dilewati:', e)
json.dump({'stabilitas': R, 'k': F, 'validitas_ci': val_ci, 'validitas_seed': seed_ci}, open(os.path.join(args.out, 'hasil.json'), 'w'), indent=1, default=float)
print('\nSelesai. File hasil ada di folder:', args.out)
