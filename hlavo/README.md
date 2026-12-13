# HLAVO package overview

Top-level package for the hydrology modeling stack. The active top-level CLI is
[`hlavo/main.py`](/home/hlavo/workspace/hlavo/main.py).

## Top-level scripts

- `main.py` - current package CLI with the active `build_model` and `simulate`
  subcommands
- `pbs_run.sh` - helper script for test composed simulation runs

## Subdirectories

- `composed` - coupled runtime wiring between 1D sites and the 3D deep model;
  currently contains the Dask-based mock integration used by `simulate`
- `deep_model` - MODFLOW 6 based deep vadose zone model build, run, and
  visualization tools together with model resources
- `ingress` - data loading and preprocessing utilities for meteorological,
  moisture-profile, and well data
- `kalman` - Unscented Kalman Filter based 1D assimilation driver and result
  handling
- `misc` - shared config loading and utility helpers
- `soil_parflow` - ParFlow based 1D/surface model classes used by the Kalman
  workflow
- `soil_py` - pure Python Richards solver experiments; not part of the main
  integrated workflow

## Entry script `main.py`

Current top-level subcommands and their call paths:

- `build_model <config_file> [-w <workdir>]`
  - CLI entry: [`hlavo/main.py`](/home/hlavo/workspace/hlavo/main.py) `_run_build_model()`
  - call chain: `Geometry.from_gis(config)`
    ([`hlavo/deep_model/geometry.py`](/home/hlavo/workspace/hlavo/deep_model/geometry.py),
    reads the QGIS project through `qgis_reader.py`) -> `save()` and `write_vtk()`
  - purpose: GIS -> `<workdir>/geometry/geometry.nc` (+ `geometry.vtm` for ParaView); the only
    step that needs the GIS data. No materials and no MODFLOW files.

- `simulate <config_file> [-w <workdir>]`
  - CLI entry: [`hlavo/main.py`](/home/hlavo/workspace/hlavo/main.py) `_run_simulate()`
  - call chain: `run_simulation()`
    ([`hlavo/composed/model_composed.py`](/home/hlavo/workspace/hlavo/composed/model_composed.py))
    -> `setup_models()` -> Dask workers `model1d_worker_entry()` (one per 1D site)
    -> `Model3D.run_loop()` ([`hlavo/composed/model_3d.py`](/home/hlavo/workspace/hlavo/composed/model_3d.py))
    -> backend `model_step()`
  - 3D backends: `Model3DBackendMock`, `Model3DDelay` (mocks) and `Model3DAPI`
    ([`hlavo/composed/model_3d_api.py`](/home/hlavo/workspace/hlavo/composed/model_3d_api.py)):
    MODFLOW 6 in-process through the MODFLOW API. Its model builder for the real model is
    `hlavo.deep_model.simulation_build:build_gwf` (geometry from `build_model` + materials
    from the config).

## Deep model notes

[`hlavo/deep_model`](/home/hlavo/workspace/hlavo/deep_model):

- `qgis_reader.py` - reads the boundary polygon and HG rasters from the QGIS project
- `geometry.py` - `Geometry`: grid, terrain-following layers, geologic units; netCDF + VTK output
- `materials.py` - material parameters per unit as an xarray (`lo`, `init`, `hi` bounds)
- `simulation_build.py` - MF6 groundwater-flow model for `Model3DAPI`
- `visualize_results.py` - former postprocessing of the removed standalone `run_model.py`;
  not working without it (kept for the plots, to be ported)

The standalone scripts (`build_modflow_grid.py`, `add_material_parameters.py`, `run_model.py`,
`coupled_runtime.py`, ...) were removed in milestone 5 (decision D4 in `MILESTONES.md`).
See `runs/composed_3D_only/README.md` for the complete build and simulate workflow.
