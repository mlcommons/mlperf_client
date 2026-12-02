06_anomalies.py result 

```
=== Schema summary ===
input: Warehouse_and_Retail_Sales_Extended.csv
warehouse_spike_min: 50.0
low_other_max: 5.0
output: stdout only
rows_in_scope: 1088057
duplicate_keys: 307645
anomaly_rows: 739085

=== Reason counts (row may have multiple) ===
duplicate_key: 615290
warehouse_spike: 129794
retail_only: 110770
inactive: 4455
negative_qty: 3769

=== Per-SKU time-series outliers (rolling median/MAD, window=6, |z|>3.5) ===
skus_with_history: 27290  points_evaluated: 503670  flat_windows_skipped: 17055
outlier_points: 52465 (10.42%)  up=37643 down=14822  skus_flagged: 15300

=== warehouse_spike sensitivity (% rows changing flag vs current thresholds) ===
spike_min \ low_other_max      0.0     2.5     5.0    10.0    20.0
25.0                         7.08%   7.08%   7.08%   7.37%   7.85%
37.5                         2.85%   2.78%   2.72%   2.91%   3.21%
50.0                         0.19%   0.09%   0.00%   0.14%   0.36%
75.0                         3.25%   3.17%   3.11%   3.21%   3.35%
100.0                        5.04%   4.98%   4.93%   5.00%   5.10%

=== Benford first-digit test (non-zero values, MAD vs expected) ===
WAREHOUSE SALES: n=884524  mad=0.0211 (nonconformity)  most_over-represented_digit=1 (38.4% vs 30.1%)
RETAIL SALES: n=389561  mad=0.0128 (marginal)  most_over-represented_digit=8 (10.4% vs 5.1%)
```

07_trend_by_month.py result

```
=== Schema summary ===
input: Warehouse_and_Retail_Sales_Extended.csv
year_filter: 2026
product-only: False
output: stdout only

periods: 8 (from (2026, 1) to (2026, 8))

=== total_units by period and ITEM TYPE ===
YEAR   MONTH  BEER       DUNNAGE    KEGS       LIQUOR     NON-ALCOHOL REF        STR_SUPPLIES WINE       TOTAL
2026   1      0.00       0.00       0.00       196305.20  0.00        0.00       0.00         0.00       196305.20
2026   2      0.00       0.00       0.00       202156.46  0.00        0.00       0.00         0.00       202156.46
2026   3      0.00       0.00       0.00       222768.75  0.00        0.00       0.00         0.00       222768.75
2026   4      0.00       0.00       0.00       227268.52  0.00        0.00       0.00         0.00       227268.52
2026   5      0.00       0.00       0.00       243485.34  0.00        0.00       0.00         0.00       243485.34
2026   6      312908.22  -4103.00   4168.00    330650.80  10062.32    -36.00     638.60       78290.98   732579.92
2026   7      288244.70  -3804.00   3882.00    329252.74  9715.14     -11.00     556.19       74424.07   702259.84
2026   8      247142.68  -3478.00   3289.00    308791.37  8648.52     -1.00      603.60       67896.89   632893.06
```
