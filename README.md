# Deployment-matched validation for GeoAI: code, data and outputs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24722295.svg)](https://doi.org/10.5281/zenodo.24722295)

This folder reproduces the figures and tables of the main text, section by section.

| Section | Output | Script |
|---|---|---|
| 3.2 Limits of label-free diagnostics and three failure mechanisms | Figure 1 | `code/fig1.py` |
| 3.4 Deployment-matched validation and the two-phase gate | Figure 2, Figure 3 (a, b) | `code/fig2.py`, `code/fig3.py` |
| 4.1 Validation design determined the performance estimate | Table 1 | `code/table1.py` (Taiwan) + `code/california.py` |
| 4.2 Failure came mainly from the price level | Table 2 | `code/table2.py` |
| 4.2 Spatial information and deflation (Supplementary S17) | Table 1 rows 'coordinates and neighbour prices' and 'deflated target'; Table S17; values in `output/intermediate/s17_values.json` | `code/table_s17.py` |
| 4.4 Calibration with few local labels | Table 3, Figure 4 | `code/table3_fig4.py`, `code/fig4.py` |
| 4.5 Simulation study | Table 4 (and all 25 cells, Table S5) | `code/table4.py` |
| 4.6 Spatial distribution of transfer error | Figure 5 (+ Moran's I, LISA) | `code/fig5.py` |

## Folders

```
data/                         input data (*.csv) and boundaries (data/geo/*.geojson)
code/                         scripts; config.py holds all paths
output/figures/               Figure1.png ... Figure5.png (600 dpi, drawn at print width, fonts >= 9 pt)
output/tables/                Table1.csv ... Table4.csv, supporting tables, check_vs_manuscript.csv
output/intermediate/          out-of-sample predictions, calibration results, simulation groups, logs
```

## Data

| File | Content | Source |
|---|---|---|
| `houseing_price_cleaned_eng_1120_1.csv` | Cleaned residential transactions, 22 station areas (the scripts keep 17) | Department of Land Administration (2026), actual-price registration open data |
| `TR_shops_density_1030.csv` | Establishments per km² within 500, 1,000 and 1,500 m of each hub | Google Places API (Google, n.d.) |
| `California_Housing_Dataset.csv` | 1990 census block groups | Pace & Barry (1997), public version of Géron (2019) |
| `THSR_eng_1107.csv`, `TR_eng_1028.csv`, `MRT_eng_1029.csv` | Monthly passengers by station (THSR, TRA, metro) | THSR: Ministry of Transportation and Communications (2026); TRA and metro: source to be added by the authors |
| `geo/taiwan_outline.geojson` | Taiwan outline | Natural Earth (n.d.) |
| `geo/california_counties.geojson` | California county boundaries | U.S. Census Bureau (2011) |

The ridership files are not used by the figures and tables listed above; they document Supplementary S2. Known problems in them: Changhua THSR 2018-02 (341,159) repeats Tainan 2018-03; TRA 2019-04 values are about a quarter of a normal month; Kaohsiung and Gangshan metro rows for 2018-04 to 2018-06 contain text values with commas or tab characters, and 2019-04 to 2019-11 are missing.

## Running

Python 3.10+ with numpy, pandas, scipy, scikit-learn, lightgbm 4, gpboost, geopandas, libpysal, esda and matplotlib (`pip install -r requirements.txt` installs the versions used for the delivered outputs). Figures use Liberation Sans, with Arial, Helvetica or DejaVu Sans as fallbacks; with a fallback font the figures look the same but are not byte-identical.

```
python run_all.py              # all steps
python run_all.py table2 fig5  # selected steps only
```

`run_all.py` (in the top folder) runs the scripts in `code/` in dependency order with the same Python interpreter, on Windows, macOS or Linux: Table 1 writes the out-of-sample predictions, Table 3 the calibration results, and Table 2 and Figures 4–5 read them. Set `OMP_NUM_THREADS=1` when running scripts in parallel, because thread oversubscription slows LightGBM and GPBoost severalfold. Random seeds are fixed (0 and 1 for LightGBM; one seed per simulation replication).

## Agreement with the manuscript

`compare.py` writes `output/tables/check_vs_manuscript.csv`, which lists every value of Tables 1–4 next to the value printed in the manuscript (V1.8). Result of the run delivered with this folder:

| Output | Agreement |
|---|---|
| Figures 1–3 | Byte-identical to the manuscript figures. |
| Table 1, Taiwan column | Identical (all 16 values). |
| Table 1, California column | Rewritten implementation (`california.py`, described in Supplementary S10): R² 0.76 / 0.73 / −0.28 and MAPE 18.2 / 19.9 / 37.5% for random, spatial-block and leave-one-county-out, against 0.78 / 0.75 / −0.38 and 18.2 / 19.7 / 39.3% in the manuscript (original implementation). The rewrite gives 16 failing counties instead of 17. |
| Table 2 | Identical (rounding differences ≤ 0.05). 9 of 17 station areas fail. |
A clean run of `python run_all.py` (all steps, empty `output/` folder) took 37 min on a two-core machine: Table 1 about 5 min, Table 3 about 13 min, Table 2 about 4 min, Table S17 about 9 min, Table 4 about 15 min, figures under 1 min.
| Table 1 spatial / deflated rows, Table S17 | Computed for V1.9: LOGO + coordinates and neighbour prices R² 0.33, MAPE 25.9%, 7 of 17 fail; LOGO + future deflated R² −0.81, MAPE 41.0%, mean drift −8.4 pp, 14 of 17 fail (12 without deflation). |
| Table 3 | Identical except GPBoost (untuned) at *k* = 30 (32.7 vs 32.6). GPBoost results depend on the number of threads: with the default `OMP_NUM_THREADS=2` of `run_all.py` they match the manuscript within 0.1; with 1 thread they differ by up to 0.6 percentage points. |
| Figure 4 | Byte-identical to the manuscript figure. |
| Table 4 | Rewritten simulation (`table4.py`, design of Supplementary S5). Qualitative results agree (random five-fold R² 0.80–0.95; LOGO R² falls with σα; probe AUROC 0.93–1.00; AOA and adversarial AUROC near 0.5 for most cells), but cell values differ from the manuscript by up to 7 percentage points in the failure share and 0.6 in LOGO R² at δx = 2. All 25 cells are in `TableS5_all_cells.csv`. |
| Figure 5 | Taiwan panel and statistics identical (Moran’s I 0.43 for k = 4; permutation p-values use a fixed seed, so they are reproducible but may differ slightly from the manuscript’s). The California panel uses the rewritten LOCO biases: Moran’s I 0.32 (manuscript 0.33); coastal and Bay Area mean bias −36.1% against −2.6% inland (manuscript −40.1% and −8.3%). |

A clean run of `python run_all.py` (all steps, empty `output/` folder) took 37 min on a two-core machine: Table 1 about 5 min, Table 3 about 13 min, Table 2 about 4 min, Table S17 about 9 min, Table 4 about 15 min, figures under 1 min.

## How to cite

Peng, S.-C. (2026). *Deployment-matched validation for GeoAI: Code and data* (Version 1.0.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24722295
