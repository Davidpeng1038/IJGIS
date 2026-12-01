"""Paths shared by all scripts (relative to the project folder)."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
GEO = DATA / "geo"
FIG = ROOT / "output" / "figures"
TAB = ROOT / "output" / "tables"
INT = ROOT / "output" / "intermediate"
for p in (FIG, TAB, INT):
    p.mkdir(parents=True, exist_ok=True)
HOUSE = DATA / "houseing_price_cleaned_eng_1120_1.csv"
SHOPS = DATA / "TR_shops_density_1030.csv"
CALIF = DATA / "California_Housing_Dataset.csv"
