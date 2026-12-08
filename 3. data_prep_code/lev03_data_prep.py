"""Build a river topology table for each basin from river and level 12 catchment shapefiles."""

import geopandas as gpd
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Paths
# Input directory with a major_rivers.shp file in each basin subdirectory.
RIVER_BASE_DIR = Path(r"G:\eu_monthly\eu_monthly_lev03_basin")
# Input 2: Level 12 basins
BASIN_LV12_PATH = Path(r"E:\dr\riverNet\basin\basin\hybas_eu_lev12_v1c.shp")
# Output directory with one subdirectory per basin ID.
OUTPUT_BASE_DIR = Path(r"G:\eu_monthly\eu_monthly_lev03_prep")

RIVER_SHP_NAME = "major_rivers.shp"
OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)

# Step 1: load Level 12 basins, map HYBAS_ID -> NEXT_DOWN / SUB_AREA
print("Loading HydroBASINS Level 12...")
basins_lv12 = gpd.read_file(str(BASIN_LV12_PATH))

basin_next_down = dict(zip(basins_lv12['HYBAS_ID'], basins_lv12['NEXT_DOWN']))
basin_area      = dict(zip(basins_lv12['HYBAS_ID'], basins_lv12['SUB_AREA']))
print(f"  Loaded {len(basin_next_down)} Level 12 basins")

# Process the river shapefile in each basin directory.
watershed_dirs = [
    d for d in RIVER_BASE_DIR.iterdir()
    if d.is_dir() and (d / RIVER_SHP_NAME).exists()
]

print(f"Found {len(watershed_dirs)} basin folders\n")

success_count = 0
skip_count = 0

for ws_dir in sorted(watershed_dirs):
    watershed_id = ws_dir.name          # folder name is the basin id
    river_path = ws_dir / RIVER_SHP_NAME

    # Read the river segment shapefile
    rivers = gpd.read_file(str(river_path))

    # Check required fields
    required_cols = ['HYRIV_ID', 'NEXT_DOWN', 'LENGTH_KM', 'MAIN_RIV',
                     'HYBAS_L12', 'ORD_STRA']
    missing = [c for c in required_cols if c not in rivers.columns]
    if missing:
        print(f"[SKIP] {watershed_id}: missing columns {missing}")
        skip_count += 1
        continue

    # Keep one record per segment and rename
    seg_df = rivers[required_cols].drop_duplicates(subset='HYRIV_ID').copy()
    seg_df = seg_df.rename(columns={
        'HYRIV_ID':  'seg_id_nat',
        'NEXT_DOWN': 'next_seg_id',    # downstream segment id
        'LENGTH_KM': 'seg_length',     # stream length
        'MAIN_RIV':  'main_river',     # id of the main river
        'HYBAS_L12': 'basin_id',
        'ORD_STRA':  'order',
    })

    # Map downstream basin / basin area
    seg_df['basin_id'] = seg_df['basin_id'].astype('int64')
    seg_df['next_basin_id'] = seg_df['basin_id'].map(basin_next_down)
    seg_df['basin_area']    = seg_df['basin_id'].map(basin_area)   # from SUB_AREA

    n_missing = seg_df['next_basin_id'].isna().sum()
    if n_missing > 0:
        print(f"[WARN] {watershed_id}: {n_missing}/{len(seg_df)} "
              f"basins not found in Level 12 file")
        seg_df['next_basin_id'] = seg_df['next_basin_id'].fillna(0)

    n_missing_area = seg_df['basin_area'].isna().sum()
    if n_missing_area > 0:
        print(f"[WARN] {watershed_id}: {n_missing_area}/{len(seg_df)} "
              f"basins have no SUB_AREA")

    # Unify dtypes
    seg_df['seg_id_nat']    = seg_df['seg_id_nat'].astype('int64')
    seg_df['next_seg_id']   = seg_df['next_seg_id'].astype('int64')   # 0 means river mouth
    seg_df['seg_length']    = seg_df['seg_length'].astype('float32')
    seg_df['main_river']    = seg_df['main_river'].astype('int64')
    seg_df['next_basin_id'] = seg_df['next_basin_id'].astype('int64')
    seg_df['basin_area']    = seg_df['basin_area'].astype('float64')
    seg_df['order']         = seg_df['order'].astype('int32')

    # Column order
    seg_df = seg_df[['seg_id_nat', 'next_seg_id', 'seg_length', 'main_river',
                     'basin_id', 'next_basin_id', 'basin_area', 'order']]

    # Sort
    seg_df = seg_df.sort_values('seg_id_nat', ascending=False).reset_index(drop=True)

    # Save parquet
    out_dir = OUTPUT_BASE_DIR / str(watershed_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{watershed_id}_input.parquet"
    seg_df.to_parquet(str(out_path), index=False)

    print(f"[OK] {watershed_id}: {len(seg_df)} segments -> {out_path}")
    success_count += 1

# Summary
print(f"\n{'='*60}")
print(f"Done! Success: {success_count}, Skipped: {skip_count}")
print(f"Output: {OUTPUT_BASE_DIR}")
