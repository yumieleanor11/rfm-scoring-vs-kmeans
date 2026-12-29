"""
Analisis tambahan (3.7 / 4.6 paper): K-Means di skor kuantil, pelanggan non-return sebagai status
kelima, stabilitas resampling (Hennig), jendela 6-bulanan, dan benchmark BG/NBD.

PENTING: jalankan run_analysis.py LEBIH DULU (dengan --out hasil yang sama), supaya cache
p1.pkl/p2.pkl sudah ada dan skrip ini tidak perlu baca ulang file Excel dari nol.

Cara pakai:
    pip install pandas numpy scikit-learn scipy openpyxl lifetimes
    python additional_analysis.py --data data --out hasil
"""
import argparse, os, json, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score as CK
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
warnings.filterwarnings('ignore')

ap = argparse.ArgumentParser(); ap.add_argument('--data', default='.'); ap.add_argument('--out', default='hasil')
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
T1, T2, T3 = pd.Timestamp('2009-12-01'), pd.Timestamp('2010-12-01'), pd.Timestamp('2011-12-01')
K = 4
rng_global = np.random.default_rng(7)

# ------------------------------------------------------------------ data (pakai cache dari run_analysis.py)
def load(i, name):
    cache = os.path.join(args.out, f'p{i}.pkl')
    if os.path.exists(cache):
        print(f'  (memakai cache {cache})')
        return pd.read_pickle(cache)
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

print('Memuat data...')
raw1, raw2 = load(1, 'online_retail_2009-2010.xlsx'), load(2, 'online_retail_2010-2011.xlsx')
w1 = raw1[(raw1.InvoiceDate >= T1) & (raw1.InvoiceDate < T2)]; w2 = raw2[(raw2.InvoiceDate >= T2) & (raw2.InvoiceDate < T3)]
d1, d2 = clean(w1), clean(w2)
r1, r2 = rfm_table(d1, T2), rfm_table(d2, T3)
common = np.intersect1d(r1['Customer ID'], r2['Customer ID'])
i1 = r1['Customer ID'].isin(common).values; i2 = r2['Customer ID'].isin(common).values
n1 = len(r1)
print(f'P1: {len(r1):,} pelanggan | P2: {len(r2):,} pelanggan | sama-sama ada: {len(common):,}')

# ------------------------------------------------------------------ fungsi inti (sama seperti run_analysis.py)
def tf(r):
    X = r[['Recency', 'Frequency', 'Monetary']].astype(float).copy()
    X['Frequency'] = np.log1p(X['Frequency']); X['Monetary'] = np.log1p(X['Monetary']); return X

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
    else:
        S, _ = vb_scores(r, rules[0])
    seg = 1 + sum((S.sum(1) > x).astype(int) for x in rules[1])
    return seg, S, rules

def order_map(score): return {old: new + 1 for new, old in enumerate(np.argsort(score))}

def km_refit_generic(r, feat_fn, seed=42, k=K, n_init=10):
    X = StandardScaler().fit_transform(feat_fn(r))
    km = KMeans(k, random_state=seed, n_init=n_init).fit(X)
    lab = km.labels_
    comp = km.cluster_centers_[:, 1] + km.cluster_centers_[:, 2] - km.cluster_centers_[:, 0]
    return lab, km.cluster_centers_, comp, X

def km_pair_generic(a, b, feat_fn, seed=42, k=K, n_init=10, order_feat=None):
    l1, c1, comp1, X1 = km_refit_generic(a, feat_fn, seed, k, n_init)
    l2, c2, comp2, X2 = km_refit_generic(b, feat_fn, seed, k, n_init)
    pooled = np.vstack([feat_fn(a).values, feat_fn(b).values]).std(0)
    cost = (((c1[:, None, :] - c2[None, :, :]) / pooled) ** 2).sum(2)
    ri, ci = linear_sum_assignment(cost); match = {int(c): int(rr) for rr, c in zip(ri, ci)}
    if order_feat is not None:
        # urutkan label 1..k berdasarkan rata-rata komposit MENTAH (bukan pusat cluster terstandarisasi) -
        # ini supaya konsisten dengan konvensi komposit R+F+M mentah yang dipakai di seluruh paper, dan
        # menghindari salah urut ketika dua cluster punya pusat terstandarisasi yang berdekatan/ambigu.
        ov = order_feat(a)
        comp1 = np.array([ov[l1 == c].mean() for c in range(k)])
    o1 = order_map(comp1)
    return np.vectorize(o1.get)(l1), np.vectorize(lambda x: o1[match[x]])(l2), X1, X2

def stab(a, b, k=K):
    jac = [((a == s) & (b == s)).sum() / ((a == s) | (b == s)).sum() for s in range(1, k + 1) if ((a == s) | (b == s)).sum()]
    return dict(same=(a == b).mean() * 100, shift=np.abs(a - b).mean(), rho=spearmanr(a, b)[0], jac=float(np.mean(jac)))

def chance(a, b, cats): return sum((a == s).mean() * (b == s).mean() for s in cats) * 100

def eta2(v, lab):
    v = np.asarray(v, float); g = v.mean()
    return sum((lab == s).sum() * (v[lab == s].mean() - g) ** 2 for s in np.unique(lab)) / ((v - g) ** 2).sum()

def st2(a, b, k=K):
    d = stab(a, b, k); d['kappa'] = CK(a, b); d['wkappa'] = CK(a, b, weights='quadratic'); d['p0'] = chance(a, b, range(1, k + 1)); return d

# model utama (dipakai ulang di beberapa analisis tambahan)
v1, S1, rule1 = sc_vb(r1); v2, S2, rule2 = sc_vb(r2)
ka, kb, Xa_log, Xb_log = km_pair_generic(r1, r2, tf, 42)
m2 = r2.set_index('Customer ID')['Monetary']; sp = r1['Customer ID'].map(m2).fillna(0).values; ls = np.log1p(sp)

OUT = {}

# ================================================================== (a) K-Means pada skor kuantil (Tabel VII)
print('\n=== (a) K-Means pada skor kuantil RFM Scoring ===')
def score_feat(r):
    S, _ = vb_scores(r); return pd.DataFrame(S.astype(float), columns=['R', 'F', 'M'], index=r.index)

qa, qb, Xqa, Xqb = km_pair_generic(r1, r2, score_feat, 42, order_feat=lambda r: vb_scores(r)[0].sum(1))
sil_log_q = silhouette_score(Xa_log, qa)           # label dari skor-kuantil, dievaluasi di ruang log
sil_score_q = silhouette_score(score_feat(r1).values, qa)  # dan di ruang skor sendiri
dbi_log_q = davies_bouldin_score(Xa_log, qa)
dbi_score_q = davies_bouldin_score(score_feat(r1).values, qa)
eta_q = eta2(ls, qa)
st_q = st2(qa[i1], qb[i2])
OUT['kmeans_quantile_scores'] = dict(sil_log=sil_log_q, sil_score=sil_score_q, dbi_log=dbi_log_q,
                                      dbi_score=dbi_score_q, pred_eta2=eta_q,
                                      kappa=st_q['kappa'], wkappa=st_q['wkappa'])
print(f"  Silhouette(log)={sil_log_q:.3f}  Silhouette(skor)={sil_score_q:.3f}  "
      f"DBI(log)={dbi_log_q:.3f}  DBI(skor)={dbi_score_q:.3f}  "
      f"pred eta2={eta_q:.3f}  kappa={st_q['kappa']:.3f}  weighted kappa={st_q['wkappa']:.3f}")

# ================================================================== (b) pelanggan non-return sebagai status ke-5
print('\n=== (b) Pelanggan non-return sebagai status kelima (0 = pergi) ===')
def five_state(seg1_all, seg2_common_vals, in_common_mask):
    n = len(seg1_all)
    state2 = np.zeros(n, dtype=int)
    state2[in_common_mask] = seg2_common_vals
    return seg1_all, state2  # state1 = segmen asli (1..4), state2 = segmen baru atau 0 jika pergi

for nm, seg1, seg2_full in [('Scoring', v1, v2), ('K-Means', ka, kb)]:
    # petakan segmen P2 dari pelanggan yang balik lagi, ke urutan pelanggan P1
    idx_in_r2 = pd.Series(np.arange(len(r2)), index=r2['Customer ID']).reindex(r1['Customer ID'][i1]).values
    seg2_for_common = seg2_full[idx_in_r2]
    st1, st2_arr = five_state(seg1, seg2_for_common, i1)
    cats = range(0, 5)
    kappa5 = CK(st1, st2_arr); ch5 = chance(st1, st2_arr, cats)
    same5 = (st1 == st2_arr).mean() * 100
    return_rate = [ (st2_arr[(st1 == s)] != 0).mean() * 100 for s in range(1, 5) ]
    OUT[f'five_state_{nm}'] = dict(same=same5, chance=ch5, kappa=kappa5, return_rate_by_segment=return_rate)
    print(f"  {nm}: %sama={same5:.1f} (kebetulan={ch5:.1f}) kappa={kappa5:.3f} | tingkat kembali per segmen 1-4: "
          + ', '.join(f'{x:.1f}%' for x in return_rate))

# ================================================================== (c) stabilitas resampling (Hennig, 200x)
print('\n=== (c) Stabilitas resampling ala Hennig (200 resample per periode) ===')
def hennig_scoring(r, orig_seg, B=200, seed=1):
    rng = np.random.default_rng(seed); n = len(r); vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        rb = r.iloc[idx]
        _, c = vb_scores(rb); cuts = comp_cuts(vb_scores(rb)[0], 4)
        new_seg, _, _ = sc_vb(r, rules=(c, cuts))  # terapkan aturan baru ke SEMUA pelanggan asli (distinct)
        for s in range(1, 5):
            set_o = (orig_seg == s)
            if set_o.sum() == 0: continue
            best = max(((new_seg == s2) & set_o).sum() / ((new_seg == s2) | set_o).sum() for s2 in range(1, 5))
            vals.append(best)
    return np.array(vals)

def hennig_kmeans(r, orig_seg, feat_fn, B=200, seed=1, n_init=3):
    rng = np.random.default_rng(seed); n = len(r); vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        rb = r.iloc[idx]
        sc = StandardScaler().fit(feat_fn(rb))
        km = KMeans(4, random_state=int(rng.integers(0, 1e6)), n_init=n_init).fit(sc.transform(feat_fn(rb)))
        new_lab = km.predict(sc.transform(feat_fn(r)))  # terapkan model baru ke semua pelanggan asli
        for s in range(1, 5):
            set_o = (orig_seg == s)
            if set_o.sum() == 0: continue
            best = max(((new_lab == c) & set_o).sum() / ((new_lab == c) | set_o).sum() for c in range(4))
            vals.append(best)
    return np.array(vals)

for pn, r, vseg, kseg in [('P1', r1, v1, ka), ('P2', r2, v2, kb)]:
    jv = hennig_scoring(r, vseg, B=200, seed=1)
    jk = hennig_kmeans(r, kseg, tf, B=200, seed=2)
    OUT[f'hennig_{pn}'] = dict(scoring_mean=float(jv.mean()), scoring_share75=float((jv >= 0.75).mean()),
                                kmeans_mean=float(jk.mean()), kmeans_share75=float((jk >= 0.75).mean()))
    print(f"  {pn}: Scoring Jaccard rata-rata={jv.mean():.3f} (>=0.75: {(jv>=0.75).mean()*100:.0f}%) | "
          f"K-Means Jaccard rata-rata={jk.mean():.3f} (>=0.75: {(jk>=0.75).mean()*100:.0f}%)")

# ================================================================== (d) jendela 6-bulanan (13 pasang)
print('\n=== (d) 13 pasang jendela 6-bulanan (mulai bergeser 1 bulan dari Des 2009) ===')
dall = pd.concat([d1, d2]).sort_values('InvoiceDate')
window_results = []
for i in range(13):
    startA = T1 + pd.DateOffset(months=i)
    endA = startA + pd.DateOffset(months=6)
    endB = endA + pd.DateOffset(months=6)
    wa = dall[(dall.InvoiceDate >= startA) & (dall.InvoiceDate < endA)]
    wb = dall[(dall.InvoiceDate >= endA) & (dall.InvoiceDate < endB)]
    if wa['Customer ID'].nunique() < 50 or wb['Customer ID'].nunique() < 50:
        continue
    ra, rb = rfm_table(wa, endA), rfm_table(wb, endB)
    cc = np.intersect1d(ra['Customer ID'], rb['Customer ID'])
    ia = ra['Customer ID'].isin(cc).values; ib = rb['Customer ID'].isin(cc).values
    if ia.sum() < 30:
        continue
    va, _, _ = sc_vb(ra); vb_, _, _ = sc_vb(rb)
    kma, kmb, Xal, _ = km_pair_generic(ra, rb, tf, 42)
    sta = st2(va[ia], vb_[ib]); stk = st2(kma[ia], kmb[ib])
    mb = rb.set_index('Customer ID')['Monetary']; spw = ra['Customer ID'].map(mb).fillna(0).values; lsw = np.log1p(spw)
    pred_sc = eta2(lsw, va); pred_km = eta2(lsw, kma)
    sil_log = silhouette_score(Xal, kma)
    window_results.append(dict(start=str(startA.date()), n_common=int(ia.sum()),
                                kappa_sc=sta['kappa'], kappa_km=stk['kappa'],
                                wkappa_sc=sta['wkappa'], wkappa_km=stk['wkappa'],
                                pred_sc=pred_sc, pred_km=pred_km, sil_log_km=sil_log))
    print(f"  mulai {startA.date()}: n={ia.sum():4d}  kappa Scoring={sta['kappa']:.3f} K-Means={stk['kappa']:.3f}  "
          f"pred eta2 Scoring={pred_sc:.3f} K-Means={pred_km:.3f}")

wdf = pd.DataFrame(window_results)
wdf.to_csv(os.path.join(args.out, 'jendela_6bulan.csv'), index=False)
if len(wdf):
    diff = wdf['kappa_km'] - wdf['kappa_sc']
    print(f"\n  Ringkasan {len(wdf)} jendela: kappa rata-rata Scoring={wdf['kappa_sc'].mean():.3f} "
          f"K-Means={wdf['kappa_km'].mean():.3f} | selisih (K-Means - Scoring) min={diff.min():.3f} max={diff.max():.3f} "
          f"| K-Means menang di {(diff>0).sum()} dari {len(wdf)} | weighted kappa rata-rata Scoring={wdf['wkappa_sc'].mean():.3f} "
          f"K-Means={wdf['wkappa_km'].mean():.3f} | pred eta2 rata-rata Scoring={wdf['pred_sc'].mean():.3f} "
          f"K-Means={wdf['pred_km'].mean():.3f} | Silhouette(log) K-Means rata-rata={wdf['sil_log_km'].mean():.3f}")
OUT['shorter_windows_summary'] = wdf.describe().to_dict() if len(wdf) else {}

# ================================================================== (e) benchmark BG/NBD
print('\n=== (e) Benchmark BG/NBD ===')
try:
    from lifetimes.utils import summary_data_from_transaction_data
    from lifetimes import BetaGeoFitter
    tx = d1[['Customer ID', 'InvoiceDate']].drop_duplicates()
    summ = summary_data_from_transaction_data(tx, 'Customer ID', 'InvoiceDate',
                                                observation_period_end=T2, freq='W')
    bgf = None; last_err = None
    for attempt in range(4):              # fit BG/NBD ini kadang gagal konvergen secara acak (numerik) -> coba ulang
        for pen in (0.1, 0.3, 0.05, 0.5):
            cand = BetaGeoFitter(penalizer_coef=pen)
            try:
                cand.fit(summ['frequency'], summ['recency'], summ['T'])
                if all(np.isfinite(list(dict(cand.params_).values()))):
                    bgf = cand; break
            except Exception as e:
                last_err = e; continue
        if bgf is not None:
            break
    if bgf is None:
        raise RuntimeError(f'BG/NBD tidak konvergen setelah beberapa percobaan ({last_err}). '
                            f'Jalankan ulang bagian ini (bagian lain tidak terpengaruh) - ini murni isu numerik, '
                            f'bukan masalah pada data.')
    if bgf.params_['a'] < 1e-6 or bgf.params_['b'] < 1e-6:
        print(f"  Peringatan: fit konvergen secara numerik tapi parameter a/b mendekati nol (model Beta-geometric "
              f"'churn' jadi tidak informatif). Ini konsisten dengan catatan di paper bahwa benchmark ini bersifat "
              f"'indikatif saja' - nilai r/alpha/a/b persis bisa berbeda dari Tabel di paper tergantung pilihan penalizer.")
    exp_purchases_52w = bgf.conditional_expected_number_of_purchases_up_to_time(52, summ['frequency'], summ['recency'], summ['T'])
    mean_value_per_day = (r1.set_index('Customer ID')['Monetary'] / r1.set_index('Customer ID')['Frequency']).reindex(summ.index)
    bgnbd_pred = (exp_purchases_52w * mean_value_per_day).reindex(r1['Customer ID']).fillna(0).values
    eta_bgnbd = eta2(ls, pd.qcut(pd.Series(bgnbd_pred).rank(method='first'), 4, labels=[1, 2, 3, 4]).astype(int).values)
    print(f"  Parameter BG/NBD: r={bgf.params_['r']:.2f}, alpha={bgf.params_['alpha']:.1f}, "
          f"a={bgf.params_['a']:.2f}, b={bgf.params_['b']:.1f}")
    print(f"  eta2 (4 kelompok sama besar berdasar prediksi BG/NBD) = {eta_bgnbd:.3f}  "
          f"(pembanding: Scoring={eta2(ls, v1):.3f}, K-Means={eta2(ls, ka):.3f}, log Monetary kontinu lihat run_analysis.py)")
    OUT['bgnbd'] = dict(r=float(bgf.params_['r']), alpha=float(bgf.params_['alpha']), a=float(bgf.params_['a']),
                         b=float(bgf.params_['b']), eta2=float(eta_bgnbd))
except ImportError:
    print("  Package 'lifetimes' belum terpasang. Jalankan: pip install lifetimes   lalu ulangi bagian ini.")
except Exception as e:
    print(f"  Benchmark BG/NBD gagal dijalankan: {e}")

with open(os.path.join(args.out, 'hasil_tambahan.json'), 'w') as f:
    json.dump(OUT, f, indent=1, default=float)
print('\nSelesai. Hasil tambahan tersimpan di:', os.path.join(args.out, 'hasil_tambahan.json'),
      'dan', os.path.join(args.out, 'jendela_6bulan.csv'))
