"""Select level 3 basins that intersect the EU and export each basin with its major river reaches."""

import os
import geopandas as gpd

# Path configuration
basin_file = r"E:\dr\riverNet\basin\basin\hybas_eu_lev03_v1c.shp"
river_file = r"E:\dr\riverNet\basin\hydrorivers\HydroRIVERS_v10_eu_shp\HydroRIVERS_v10_eu_shp\HydroRIVERS_v10_eu.shp"
country_file = r"E:\dr\riverNet\global_shp\GlobalCountry\eu_country.shp"
out_base = r"G:\eu_monthly\eu_monthly_lev03_prep"      # output root directory
os.makedirs(out_base, exist_ok=True)


basins = gpd.read_file(basin_file)
rivers = gpd.read_file(river_file)
countries = gpd.read_file(country_file)

if rivers.crs != basins.crs:
    rivers = rivers.to_crs(basins.crs)
if countries.crs != basins.crs:
    countries = countries.to_crs(basins.crs)
try:
    country_geom = countries.geometry.union_all()      # geopandas >= 1.0
except AttributeError:
    country_geom = countries.geometry.unary_union      # shapely compatibility

mask = basins.geometry.intersects(country_geom)        # boolean test only
basins_sel = basins[mask].copy()                       # keep the original geometry intact

print(f"Original basins: {len(basins)}  ->  basins intersecting the EU: {len(basins_sel)}")
if basins_sel.empty:
    raise SystemExit("No basin intersects eu_country; check the CRS or the input files.")

# Self-check: confirm the geometry is untouched
same = basins_sel.geometry.reset_index(drop=True).equals(
    basins.loc[basins_sel.index].geometry.reset_index(drop=True)
)
print(f"Geometry integrity self-check (should be True): {same}")

# Keep only major rivers (ORD_STRA > 2)
if 'ORD_STRA' not in rivers.columns:
    raise SystemExit("The river file has no ORD_STRA column; check the field names.")

major_rivers = rivers[rivers['ORD_STRA'] > 2].copy()
print(f"Original reaches: {len(rivers)}  ->  reaches with ORD_STRA>2: {len(major_rivers)}")

# Assign reaches to basins (spatial join)
print("Spatial join: assigning reaches to basins...")
joined = gpd.sjoin(
    major_rivers,
    basins_sel[['HYBAS_ID', 'geometry']],
    how='inner',
    predicate='within'      # assign only reaches fully inside a basin; drop cross-border ones
)
print(f"Reaches assigned to a basin: {len(joined)}")

# Split and save basin by basin
print("Splitting the output by basin...")
for basin_id, group in joined.groupby('HYBAS_ID'):
    folder = os.path.join(out_base, str(basin_id))
    os.makedirs(folder, exist_ok=True)

    # Save the full basin geometry (original shape)
    basins_sel[basins_sel['HYBAS_ID'] == basin_id].to_file(
        os.path.join(folder, 'basin.shp')
    )

    # Save the major rivers inside this basin
    rivers_in_basin = major_rivers.loc[group.index]
    if not rivers_in_basin.empty:
        rivers_in_basin.to_file(os.path.join(folder, 'major_rivers.shp'))

    print(f"  Basin {basin_id}: saved {len(rivers_in_basin)} major reaches")

    # Report basin IDs with no output directory.
    sel_ids = set(basins_sel['HYBAS_ID'])
    joined_ids = set(joined['HYBAS_ID'])
    no_folder = sorted(sel_ids - joined_ids)  # Basins that intersect the EU but contain no major river reach.

    print("\n" + "=" * 60)
    print(f"Basins after filtering (intersecting): {len(sel_ids)}")
    print(f"Basins with a folder:     {len(joined_ids)}")
    print(f"Basins without a folder:  {len(no_folder)}  (no ORD_STRA>2 reach inside)")
    print("HYBAS_ID values without a folder:")
    for bid in no_folder:
        print(f"  {bid}")
    print("=" * 60)

print(f"\nAll done. Output directory: {out_base}")
# Export combined datasets for inspection.
import os
merge_dir = r"E:\dr\riverNet\basin\eu_lev03_monthly"
os.makedirs(merge_dir, exist_ok=True)

# Combine the selected basins while preserving their geometries.
merged_basins = basins_sel.copy()
merged_basins_path = os.path.join(merge_dir, 'eu_lev03_basins.shp')
merged_basins.to_file(merged_basins_path, encoding='utf-8')
print(f"Merged basins saved: {merged_basins_path}  ({len(merged_basins)} basins)")

# Merge the major rivers already assigned to a basin
major_rivers_in_basins = major_rivers.loc[joined.index.unique()]
merged_rivers_path = os.path.join(merge_dir, 'eu_lev03_major_rivers.shp')
major_rivers_in_basins.to_file(merged_rivers_path, encoding='utf-8')
print(f"Merged major rivers saved: {merged_rivers_path}  ({len(major_rivers_in_basins)} reaches)")

