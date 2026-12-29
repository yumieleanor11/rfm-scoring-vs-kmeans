# RFM Scoring vs RFM K-Means

Kode pendukung untuk paper "Beyond Cluster Quality: Validity, Predictive Value, 
and Temporal Stability of RFM Scoring and RFM K-Means on Two Consecutive Years 
of Online Retail Data" (Yumi Indarti, Bina Nusantara University).

## Dataset
UCI Machine Learning Repository, "Online Retail II":
https://archive.ics.uci.edu/dataset/502/online+retail+ii

## Cara menjalankan
Membutuhkan Python 3.13, pandas, numpy, scikit-learn, scipy, openpyxl.

```bash
pip install pandas numpy scikit-learn scipy openpyxl
python run_analysis.py --data data --out hasil          # Tabel I-VI
python additional_analysis.py --data data --out hasil   # Tabel VII / analisis tambahan
```

## File
- `run_analysis.py` — segmentasi RFM Scoring vs K-Means, validitas, validitas 
  prediktif, stabilitas temporal (Tabel I-VI).
- `additional_analysis.py` — lima analisis tambahan: K-Means pada skor kuantil, 
  pelanggan non-return sebagai status kelima, stabilitas resampling, jendela 
  6-bulanan, benchmark BG/NBD (Tabel VII, Bagian 3.7/4.6).
