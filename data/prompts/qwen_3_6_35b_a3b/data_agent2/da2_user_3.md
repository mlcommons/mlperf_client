04_channel_mix.py output:

```
=== Schema summary ===
input: Warehouse_and_Retail_Sales_Extended.csv
period: ALL
thresholds: persona_dominance=0.6, transfer_heavy=0.5
output: stdout only

rows_scanned: 1088057

=== Channel totals by ITEM TYPE ===
ITEM TYPE                  retail    transfers    warehouse        total      %R      %T      %W
(blank)                      0.00         0.00         2.00         2.00   0.00%   0.00% 100.00%
BEER                   1194501.92   1185964.41  13804171.35  16184637.68   7.38%   7.33%  85.29%
DUNNAGE                      0.00         0.00   -254293.00   -254293.00   0.00%   0.00%   0.00%
KEGS                         0.00        -2.00    248201.00    248199.00   0.00%  -0.00% 100.00%
LIQUOR                 1707617.81   1697042.10  36489944.77  39894604.68   4.28%   4.25%  91.47%
NON-ALCOHOL              81794.24     59594.08     60838.22    202226.54  40.45%  29.47%  30.08%
REF                       1327.26       777.84    -41046.00    -38940.90   0.00%   0.00%   0.00%
STR_SUPPLIES              5815.15     23158.16         0.00     28973.31  20.07%  79.93%   0.00%
WINE                   1540866.97   1523085.65   2432862.40   5496815.02  28.03%  27.71%  44.26%

=== Persona counts by ITEM TYPE ===
  (blank): warehouse_led=2
  BEER: balanced=8718, inactive=475, retail_led=4804, transfer_heavy=1186, warehouse_led=74681
  DUNNAGE: inactive=202
  KEGS: inactive=502, warehouse_led=20695
  LIQUOR: balanced=32672, inactive=563, retail_led=61148, transfer_heavy=40414, warehouse_led=443839
  NON-ALCOHOL: balanced=1603, inactive=35, retail_led=875, transfer_heavy=890, warehouse_led=1113
  REF: balanced=10, inactive=103, retail_led=126, transfer_heavy=18, warehouse_led=2
  STR_SUPPLIES: balanced=72, inactive=1, retail_led=334, transfer_heavy=469
  WINE: balanced=81884, inactive=2574, retail_led=62508, transfer_heavy=25468, warehouse_led=220071

=== Persona threshold sensitivity (% rows relabeled vs current thresholds) ===
dominance \ transfer_heavy     0.40    0.45    0.50    0.55    0.60
0.50                          7.10%   5.78%   4.65%   6.56%   7.66%
0.55                          5.79%   4.26%   1.77%   3.76%   4.86%
0.60                          4.74%   2.49%   0.00%   1.98%   3.09%
0.65                          6.17%   3.92%   1.43%   3.41%   4.52%
0.70                          7.37%   5.12%   2.63%   4.61%   5.72%

=== Persona transitions between observed months (per SUPPLIER + ITEM CODE) ===
skus_tracked (>=2 months): 51982  month_steps: 713668
persona_changes: 81740 (11.45% of steps)  skus_with_change: 14920
top_transitions: transfer_heavy->retail_led=12289, retail_led->transfer_heavy=11029, transfer_heavy->balanced=10590
```

05_supplier_concentration.py output:

```
=== Schema summary ===
input: Warehouse_and_Retail_Sales_Extended.csv
product-only: False
top_n: 10
output: stdout only
rows_scanned: 1088057
total_units: 61762224.33

concentration:
  share_top1: 8.52%
  share_top5: 33.91%

=== Top 10 suppliers by total_units ===
SUPPLIER                                                    units   share%
DIAGEO AMERICAS                                        5261501.38    8.52%
SAZERAC COMPANY  INC                                   5145639.22    8.33%
CROWN IMPORTS                                          3925944.24    6.36%
MILLER BREWING COMPANY                                 3343921.31    5.41%
ANHEUSER BUSCH INC                                     3263779.17    5.28%
JIM BEAM BRANDS                                        2466161.62    3.99%
HEAVEN HILL BRANDS                                     2140141.03    3.47%
HEINEKEN USA                                           1964561.01    3.18%
LUXCO INC                                              1947873.67    3.15%
E & J GALLO WINERY                                     1750147.41    2.83%

=== ITEM TYPE mix for top 5 suppliers ===

--- DIAGEO AMERICAS (total 5261501.38) ---
  LIQUOR                 5261501.38  (100.0%)

--- SAZERAC COMPANY  INC (total 5145639.22) ---
  LIQUOR                 5145639.22  (100.0%)

--- CROWN IMPORTS (total 3925944.24) ---
  BEER                   3915795.87  (99.7%)
  KEGS                      9123.00  (0.2%)
  NON-ALCOHOL               1025.37  (0.0%)

--- MILLER BREWING COMPANY (total 3343921.31) ---
  BEER                   3295096.24  (98.5%)
  KEGS                     45608.00  (1.4%)
  NON-ALCOHOL               3217.07  (0.1%)

--- ANHEUSER BUSCH INC (total 3263779.17) ---
  BEER                   3260692.75  (99.9%)
  KEGS                     68736.00  (2.1%)
  NON-ALCOHOL              53310.03  (1.6%)
  LIQUOR                   17542.83  (0.5%)
  WINE                      1850.56  (0.1%)
  DUNNAGE                -138353.00  (-4.2%)

=== Supplier name consolidation (weighted token >= 0.65, trigram >= 0.6) ===
suppliers_raw: 1180  suppliers_consolidated: 1049  merged_groups: 119
consolidated share_top1: 10.09% (DIAGEO AMERICAS, 2 name variants)  share_top5: 36.95%

=== Concentration by YEAR (consolidated suppliers) ===
  top5_share: min 35.17% (2018)  max 60.31% (2025)  first 51.51% (2012) -> last 46.18% (2026)
  hhi: min 414 (2020)  max 1171 (2025)  first 756 (2012) -> last 649 (2026)

=== Supplier rank stability (consecutive years) ===
  year_pairs: 14  mean_spearman: 0.917  mean_kendall_tau_b: 0.790  min_spearman: 0.844 (2016->2017)
```
