# Creation of MODFLOW Based Deep Model

State on 13.12.2026 (milestone 5).

## Main workflow

1. GIS -> geometry (infrequent, on the desktop; needs the GIS data):
   `hlavo build_model <config.yaml> -w <workdir>` -> `<workdir>/geometry/geometry.nc`, `geometry.vtm`
   (`geometry.py`, `qgis_reader.py`).
2. Coupled simulation: `hlavo simulate <config.yaml> -w <workdir>` with the `Model3DAPI` backend
   and the model builder `hlavo.deep_model.simulation_build:build_gwf`, which builds the MF6
   model from the geometry and the materials of the config (`materials.py`).

Example and documentation: `runs/composed_3D_only` (`run_build_model.sh`, `run_simulate.sh`,
README.md). Geologic units, the `Q*_base`/`Q*_top` lenses, and the material config are
described in the docstrings of `geometry.py` and `materials.py`.

The former standalone scripts (`build_modflow_grid.py`, `add_material_parameters.py`,
`run_model.py`, `run_workflow*.sh`) were removed in milestone 5. `visualize_results.py` and the
configs in `config/` belong to them and do not work any more (kept until the plots are ported).

## structure

- `GIS/`: GIS project with resources for Uhelná locality
- `model/`: workdir prepared for potential MODFLOW input/output files produced by model preparation and model run scripts

- `qgis_reader.py` - module to read and resample data from GIS resources, produces numpy arrays
- `geometry.py` - `Geometry` built from the qgis_reader arrays: grid, layers, geologic units
- `materials.py`, `simulation_build.py` - material parameters and the MF6 model for the coupled run



## Paraview states
- `surfaces_blocks.(py | pvsm)` - paraview vizuaization of the surfaces produced by `qgis_reader.py:write_vtk_surfaces()`



### Codex files
- `AGENTS.md`: meta-instructions for how CODEX should operate; project specifics and coding style
- `PLAN.md`: project-specific, describing the general plan
-




- `.codex/config.toml`: deterministic CODEX configuration; we allow dangerous operations because we run inside a Docker sandbox
- `docker/`: Docker container setup with:
  - CODEX support
  - QGIS and PyQGIS installed, but we ultimately **do not use them** (segfaults, and they require read-write access)
  - MODFLOW 6 installed
- `src/`: CODEX working directory
  - `tests/`
    - `run`: script to run tests; a wrapper around `pytest` that captures `stdout`/`stderr`. CODEX must run tests through this wrapper, otherwise it cannot capture output when tests fail.

## CODEX workflow

- Run the CODEX CLI inside the sandbox:  
  `./codex.sh`
- Verify that you have a clean Git state.
- Review code/tests and choose the next compact change, such as:
  - implement a small class with a few methods
  - implement a specific non-trivial function
  - perform a consistent refactor across the codebase
- Instruct CODEX CLI (you can use `Ctrl-J` for a newline; `Enter` = send).
- You can add instructions while it is processing.
- Review changes using a suitable Git client (`git-cola` suggested).
- Run the tests yourself and review test output. 
  Start bash in docker:
  `./codex.sh bash`
- Iterate until you are satisfied with the step you want to achieve.

## Experience

- Make sure CODEX has all the access it needs, including access to scripts it runs. Otherwise, it may attempt mysterious workarounds.
- Make sure it has access to test output; use the wrapper.
- Start with small steps.
- Never commit without code review.
- While CODEX may be capable of larger, pull-request-sized changes with a nuanced `AGENTS.md`,
  the reliability of the current setup is not sufficient for changes that large.
