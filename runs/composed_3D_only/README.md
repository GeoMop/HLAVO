# Composed run with the GIS based 3D model

Two steps: `run_build_model.sh` (GIS -> `geometry/`, needs the GIS data, see "Geometry build")
and `run_simulate.sh` (geometry + materials -> MODFLOW 6, coupled with constant 1D models, see
"Simulation").

## 1D model
`Model1DConstantWeather`: every site returns a constant recharge (`velocity`, m/day). The
`sites` positions (longitude, latitude) tell the 3D model which columns each site owns;
`bottom_depth` is the depth of the 1D model bottom below the 3D model top.

## 3D model
Defined in the `model_3d` section of the config file, see the comments there.

## Simulation (`run_simulate.sh`)
`hlavo simulate config.yaml -w <this folder>` runs the coupled loop with the `Model3DAPI`
backend (`hlavo/composed/model_3d_api.py`, MF6 in-process). Its model builder
`hlavo.deep_model.simulation_build:build_gwf` reads `geometry/geometry.nc` and the materials
of `model_3d.common.model_builder_config.materials` (`hlavo/deep_model/materials.py`) and builds:
DIS (IDOMAIN from the geometry), NPF/STO per cell from its unit, starting head
`top + initial_head_offset`, array recharge (written by the coupling every step), drains on all
top cells, no-flow sides and bottom. Each active column belongs to the nearest 1D site.

Every day (one MF6 time step) the 1D recharge is applied to the columns of its site, MF6 solves
the step, and each site gets back the hydrostatic pressure head at its bottom,
`water_table - (top - bottom_depth)`, averaged over its columns.

Outputs: `model_3d/` (MF6 input files, `gwf.lst`, heads/budget of the last step `gwf.hds`,
`gwf.cbc`), `predictions.jsonl` (`site_prediction` pressure head and velocity per day and site),
logs `hlavo_main.log`, `worker_1d_site_*.log`.

Result of 2026-12-13 (5 days, recharge 3e-4 m/day at all sites): about 25 s; columns per site
1: 4092, 2: 3867, 3: 1198; pressure heads 0.72 to 1.07 m, all finite.

## Geometry build (`run_build_model.sh`)
`hlavo build_model config.yaml -w <this folder>` reads the QGIS project given in
`model_3d.geometry` (GIS rasters needed, DVC) and writes into `geometry/`:
- `geometry.nc`: the model geometry (grid, terrain-following layers, geologic unit of every cell,
  unit base surfaces, boundary polygon); `Geometry.load(<folder>)` in
  `hlavo/deep_model/geometry.py` recreates it without the GIS, e.g. on a cluster;
- `geometry.vtm` (+ `geometry/`): VTK multiblock for ParaView (local XY coordinates), blocks
  `cells` (cell data `material`, `active`), `surface_<unit>`, `boundary`.
Log: `build_model.log`. No material properties and no MODFLOW files (those are built by
`run_simulate.sh`).

The geometry is the only step that needs the GIS. The intended workflow: build it on the
desktop, check `geometry.vtm` in ParaView, copy `geometry/` to the cluster, and build and run
the simulation there from `geometry.nc` alone.

### Code path
`hlavo/main.py` `_run_build_model` -> `Geometry.from_gis(config.yaml)`
(`hlavo/deep_model/geometry.py`) -> `ModelInputs.from_source` (`hlavo/deep_model/qgis_reader.py`,
reads the GIS) -> `Geometry.from_surfaces` (grid layers and materials, no GIS) -> `save` and
`write_vtk`.

### Configuration (`model_3d.geometry`)
| Key | Meaning |
|---|---|
| `qgis_project_path` | QGIS project (`.qgs` or zipped `.qgz`), relative to `config.yaml`. The layer data sources inside it are resolved relative to the project folder (or its project home path). |
| `boundary_layer_name` | Vector layer with the model boundary polygon (here `domain_around_mine`). |
| `raster_group_name` | Layer-tree group with the elevation rasters of the hydrogeological (HG) model (here `HG model layers`). |
| `meshsteps` `x`, `y`, `z` | Cell size dx, dy, dz [m] (here 40 x 40 x 4 m). |

### Processing steps
1. **Boundary polygon.** The boundary layer must hold exactly one feature in S-JTSK
   (Krovak East North, EPSG:5514). A multipolygon is reduced to its largest part; holes are not
   allowed.
2. **Local coordinates.** The first point of the boundary ring, rounded to whole km, becomes
   the local origin (`jtsk_origin`). The grid, `geometry.nc` and the VTK output use local XY
   = S-JTSK minus this origin. `Geometry` converts local XY to and from S-JTSK and WGS84
   lon/lat (`local_to_jtsk`, `local_to_lonlat`, and the inverse functions).
3. **Horizontal grid.** The bounding box of the polygon is extended outwards to multiples of
   dx and dy. This gives `ncol` x `nrow` columns. Row 0 is the northernmost row and column 0 the
   westernmost, as in MODFLOW.
4. **Rasters.** The rasters of the group are read in the order of the QGIS layer tree, top-down,
   so the first one must be the relief (terrain surface). For every raster:
   - the CRS must be EPSG:5514 and a nodata value must be set; a raster that does not overlap the
     bounding box of the polygon is skipped with a warning in the log;
   - nodata is replaced by the internal marker -1000;
   - the raster is resampled bilinearly (`rasterio.warp.reproject`, no CRS change) onto the grid
     columns, i.e. one value per 40 x 40 m column;
   - values outside the polygon are masked (a column counts as inside if the polygon touches it);
   - every surface below the relief is clipped from above by the relief
     (`min(surface, relief)`), so no unit rises above the terrain;
   - the result is stored cropped to its valid data (`RasterLayer`) and placed back onto the
     full (nrow, ncol) grid with NaN for no data (`raster_to_full_grid`).
   The order is then reversed: in `Geometry` the surfaces are bottom-up and the relief is last.
5. **Active columns.** These are the columns touched by the boundary polygon
   (`active_mask_from_boundary`, the same "touched" rule as the raster mask). Cells of other
   columns get the material -1 (inactive, the future MODFLOW IDOMAIN = 0).
6. **Layers (terrain-following).** The number of layers `nlay` covers the elevation range of all
   surfaces: `(ceil(max) - floor(min)) / dz`, rounded to dz. The model top of every column is the
   relief (`top`); columns without relief data get the rounded maximum elevation. Every layer
   has the same thickness dz, `botm[k] = top - (k + 1) * dz`. So every column has the same
   number of layers, and the model bottom, `top - nlay * dz`, follows the relief and is not
   flat.
7. **Materials (geologic units).** Every HG raster is taken as the *base* surface of a unit
   named after the raster. A cell gets a material by the elevation of its centre, column by
   column, going up through the surfaces (`_assign_material`):
   - the cells between the model bottom and the first valid surface belong to the lowest unit,
     so the lowest unit fills the column down to the model bottom;
   - the cells between two consecutive valid surfaces belong to the unit of the lower surface;
   - a surface is valid in a column only if it has data there and lies above the previous valid
     surface. A missing (NaN) or lower surface is skipped, so the unit below continues upwards.
   - The relief closes the column, so the relief "unit" never gets any cells.
   - Lenses (decision D2 in `MILESTONES.md`): a pair `<X>_base` / `<X>_top` bounds one lens
     unit `<X>`. `<X>_top` starts no unit: above it, the column continues with the unit it had
     below `<X>_base`. E.g. `Q_base`, then `Q6_base` .. `Q6_top` is `Q6`, then `Q_base` again.
   `material` holds the index into the list of unit names (bottom-up), -1 outside the model.
8. **Output.** `save` writes `geometry.nc` (netCDF 3, xarray, scipy engine):
   - variables `top` (row, col), `material` (layer, row, col), `surface` (surface_name, row,
     col), `boundary` (boundary_point, xy);
   - coordinates `surface_name` (raster names, bottom-up), `unit` (unit names = index of
     `material`, bottom-up), `x` (col) and `y` (row) of the column centres;
   - attributes: `jtsk_origin_x`/`_y`, `x_min`/`y_min` (south-west grid corner), `dx`, `dy`,
     `dz`.

   `write_vtk` writes `geometry.vtm`:
   - `cells`: a structured grid with the cell data `material` and `active`. The cell nodes take
     the mean top of the neighbouring columns, so the grid looks smooth in ParaView. This is for
     display only: in the model, each column has a single top elevation.
   - `surface_<raster>`: the surfaces at the column centres.
   - `boundary`: the polygon, drawn at the highest model top.

### Current result (build of 2026-12-13)
- Origin S-JTSK (-700000, -961000); grid corner local (-200, -2920) m.
- Shape (nlay, nrow, ncol) = (97, 124, 137). 9157 of 16988 columns are active, 888229 of
  1647836 cells.
- Surfaces from -43.6 to 343.9 m a.s.l., hence 97 layers = 388 m. The relief is 233.8 to
  343.9 m a.s.l.
- 19 rasters, bottom-up: `Pw-merged`, `TCb1-merged`, `TMw-merged`, `TCb2-merged`, `TNw-merged`,
  `TCb3-merged`, `TNg-merged`, `Q_base`, `Q6_base`, `Q6_top`, `Q5_base`, `Q5_top`, `Q3_base`,
  `Q3_top`, `Q2_base`, `Q2_top`, `Q1_base`, `Q1_top`, `relief`.
- 14 units: the 7 Tertiary ones, `Q_base`, the lenses `Q6`, `Q5`, `Q3`, `Q2`, `Q1`, and `relief`
  (no cells). `Pw-merged` fills most cells (576137), `Q_base` 31374; the lenses get only tens to
  thousands of cells (`Q5` 33, `Q1` 2700).

### Open points
- The "Otto TODO" comment in `qgis_reader.py` (`_read_rasters_xml`) says that the polygon
  clipping is not applied. It is applied now (`_mask_raster_full`).

