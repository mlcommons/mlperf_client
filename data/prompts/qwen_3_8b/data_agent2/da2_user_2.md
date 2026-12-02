```
=== Schema summary ===
input:     Warehouse_and_Retail_Sales_Extended.csv
delimiter: ','
encoding:  utf-8-sig
period:    ALL
product-only: False
top_n_skus: 10
output:    stdout only
columns:   YEAR, MONTH, SUPPLIER, ITEM CODE, ITEM DESCRIPTION, ITEM TYPE, RETAIL SALES, RETAIL TRANSFERS, WAREHOUSE SALES

=== Row counts ===
rows_scanned (after filters): 1088057
distinct_suppliers: 1180
distinct_item_codes: 57716
distinct_item_types: 9
year_range: 2012 .. 2026
month_range: 1 .. 12
zero_activity_rows: 4455
single_channel_rows: 804047
parse_or_negative_flags: 3769

=== Total units by ITEM TYPE ===
  LIQUOR                   39894604.68
  BEER                     16184637.68
  WINE                      5496815.02
  KEGS                       248199.00
  NON-ALCOHOL                202226.54
  STR_SUPPLIES                28973.31
  (blank)                         2.00
  REF                        -38940.90
  DUNNAGE                   -254293.00

=== Top 10 SKUs by total_units ===
  IA-11788      1298947.27  BLACK VELVET
  23445          743541.34  CORONA EXTRA LOOSE NR - 12OZ
  IA-36308       668083.70  HAWKEYE VODKA
  IA-64858       570732.00  FIREBALL CINNAMON WHISKEY MINI DISPENSER
  96750          557303.33  CORONA EXTRA 2/12 NR - 12OZ
  IA-38178       544024.44  TITOS HANDMADE VODKA
  23886          429918.88  HEINEKEN LOOSE NR - 12OZ
  96970          351949.05  HEINEKEN 2/12 NR - 12OZ
  IA-38177       347312.73  TITOS HANDMADE VODKA
  90590          340531.67  MILLER LITE 30PK CAN - 12OZ

=== Measure distribution (exact) ===
  measure             min         p25      median         p75         p95         max        mean         std
  retail            -6.49        0.00        0.00        0.66       19.04     2923.00        4.17       24.37
  transfers        -38.49        0.00        0.00        0.00       20.00     1990.83        4.13       23.52
  warehouse      -7800.00        1.00        4.00       21.00      183.22    21228.17       48.47      275.12
  total_units    -7800.00        1.58        7.00       30.63      216.70    21228.17       56.76      294.00

=== IQR outliers on total_units by ITEM TYPE (k=1.5) ===
outlier_rows: 142579
  LIQUOR=70609, WINE=55902, BEER=12731, KEGS=2738, NON-ALCOHOL=453, STR_SUPPLIES=64, REF=44, DUNNAGE=38

=== Description consistency (per ITEM CODE) ===
codes_with_multiple_descriptions: raw=4261 normalized=4080
max_variants: 7 (ITEM CODE IA-22219)
```
