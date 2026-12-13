# Plan to complete composed and 3D model

> Restored from `origin/main:plan.md`. It used to live in `plan.md` next to `PLAN.md`,
> which collide on case-insensitive file systems (macOS), so `plan.md` got overwritten.
> Keep milestones here; `PLAN.md` holds current goals and the AGENT log.

**Status**
- Milestone 1: done. Test: `tests/composed/test_composed.py`, `tests/composed/test_composed_kalman_mock.py`.
- Milestone 2: done (`0b6b2e4`). Test: `tests/composed/test_prediction_writer.py` (file and ZARR writer variants).
- Milestone 3: done, merged to `main` in PR #44 (2026-12-04). `hlavo/composed/model_3d_api.py` (`Model3DAPI`), test: `tests/composed/test_model_3d_api.py` with injected geometry `tests/composed/modflow_cube.py`.
- Milestone 4: done, merged to `main` in PR #47 (2026-12-07). `hlavo/deep_model/geometry.py` (`Geometry`), test: `tests/deep_model/test_geometry.py`; run: `runs/composed_3D_only/run_build_model.sh` -> `geometry/geometry.nc`, `geometry/geometry.vtm`.
- Milestone 5: done on branch `codex/m5-materials`. `hlavo/deep_model/materials.py`, `hlavo/deep_model/simulation_build.py`; tests: `tests/deep_model/test_materials.py`, `tests/composed/test_model_3d_gis.py`; run: `runs/composed_3D_only/run_simulate.sh`. Decisions D1-D4 implemented.
- Milestone 6: next (pumping wells). Milestone 7: open. Earlier attempts on `ot_milestones`.

## Rules

Slightly modified rules apply for this sprint. 
You are allowed and encouraged to create a single commit with its own branch for each fo the main steps.
You can make separate commits for substantial parts of the work on your own. 

The branches follows a single commit chain without actual branching. Idea is that I will then follow that chain 
later on and merge iteratively smaller bits that I can check.

You can only ask additional questions immediately after starting this plan, never ask once you start working on it.
So overview the plan and test your environment that modeflowapi works for you. Try a minimalistic usage so that it actually call the dynamic library
and verify it runs. I already checked that the package is indeed available.

## Answers to the questions
  1. AGENTS.md says never stage or commit, but plan.md says I’m allowed and encouraged to make branch/commit checkpoints. Which wins for this work?
  
     Follow plan for this goal. I ask you to stage and commit but as I instructed put there the branch for each completed milestone as JB_step_01, ...
     
  2. Should I treat the current dirty worktree as the intended baseline and fix forward from it, including current tracked/untracked composed files, or s
     hould I first reconcile against the older handoff state in STATUS.md?
     
     Good point. Run the update-status skill, but STATUS is not meant to provide authoritative status of the code base, its rather 
     track of history and should in particular track important bug fixes and design choices.
     So, run the skill but check what runs yourself since this branch is a bit broken after a complex merge with kalman developlment.
     I onl managed to make tests/model_1d to work. 
    
     
  3. Do you want me to execute only milestones 1-3 first, then stop for review, or continue into milestones 4-7 after milestone 3 passes?
 
     Just continue to 4 and down to 7, that is just a note about the state that starts to be relevant for the steps 4 - 7.
  
  4. For composed config, should the canonical 1D site input be model_1d.site_ids: [1, ...], or model_1d.sites with longitude/latitude entries? The
     current code and test disagree.
     
     The first option, model_1d.site_ids [ints] with longitude latitude given by 1D  reading parflow node of chmi_stations.
     This is already applied in tests/model_1d
     
  5. For mocks, should KalmanMock / KalmanScalingMock live beside the real Kalman 1D model, or inside hlavo/composed as coupling-test support classes?
  
     Pleas put 1D models into kalman even if those are not kalman in fact but rename them to the pattern SurfaceMocl SurfaceScalingMock and SurfaceKalman.
  
  6. For the simple file writer in milestone 2, what format do you prefer: JSONL, CSV, or a tiny xarray/netCDF-style artifact? For tests, JSONL is the
     simplest to count entries.
     
     Go on with JSONL for readability.
     
  7. For ZARR writer tests, should I generate a minimal local wells store fixture from wells_schema.yaml, or reuse an existing test store if available?
     
     Just read the form the existing wells store given by the STORE_URL in the schema attrs. Use zarr-fuse.open_store.
     
  8. In milestone 3, is flopy acceptable for building the simple cube MODFLOW simulation inside the test setup? It is installed and worked in the smoke
     test.

     Its fine to use flopy as is it fine for building the simulation. I only want to avoid repeated execution of the simulation as coupled with the surface model and rather use the modflowapi and out own loop.
     
## Design decisions

Decisions taken by the user, with the question and the alternatives, so that they can be revisited
if the assumptions change. Each item names the code it affects; implementation is part of the
milestone given. The original questions stay in the `PLAN.md` QaR section (marked as decided).

### D1 Pressure head passed from 3D to 1D (decided 2026-12-13, implemented in M5)
- Question: which pressure head does `Model3DAPI` send to each 1D model
  (`GridMap.site_pressure_heads` in `hlavo/composed/model_3d_api.py`, `Data3DTo1D.pressure_head`)?
  The code sends `water_table - model_top` (pressure at the ground surface), while the
  `Data3DTo1D` docstring says "pressure head at the bottom of the 1D model". The PR #44 review
  (jbrezmorf) suggested the top-layer head instead.
- Options:
  a) hydrostatic pressure at the 1D model bottom: `water_table - (model_top - depth_1d)`;
  b) keep `water_table - model_top` and fix the docstring;
  c) head of the top active cell minus the model top (reviewer's suggestion).
- Choice: **a)**. Reason: MF6 (GWF) does not compute unsaturated pressures, so the top-layer head is
  not a suction; the water table is the quantity MF6 resolves, and the 1D model needs its lower
  boundary condition at its own bottom depth.
- Consequence: the 1D bottom depth `depth_1d` [m below the model top] must be available per site
  (from the 1D model config); `Data3DTo1D` docstring stays as is.
  Implemented as the required key `model_1d.bottom_depth` (one value for all sites, Q1 of the
  M5 plan), read into `Sites1D` (`hlavo/composed/sites_1d.py`).
- Revisit if: the 1D lower boundary moves to the water table, or the 3D model starts computing
  unsaturated flow (e.g. UZF).

### D2 Meaning of the `Q*_top` rasters (decided 2026-12-13, implemented in M5)
- Question: `Geometry._assign_material` (`hlavo/deep_model/geometry.py`) treats every HG raster as
  the base of a unit named after it, so cells above `Q6_top` get the material `Q6_top`
  (12,213 cells in the current build). The pairs `Q*_base`/`Q*_top` look like thin Quaternary
  lenses (e.g. Q6 253 -> 260 m, Q5 270 -> 273 m mean elevation).
- Options:
  a) a `Q*_base`..`Q*_top` pair bounds one body (`Q6`, `Q5`, ...); cells above `Q*_top` fall back to
     the enclosing Quaternary unit (`Q_base`);
  b) keep every raster as the base of its own unit (own material parameters for `Q*_top`);
  c) leave open and ask the author of the HG model layers.
- Choice: **a)** close the lens.
- Consequence: material names become `Q6`, `Q5`, `Q3`, `Q2`, `Q1` instead of `Q*_base`/`Q*_top`;
  the material config of M5 uses these names; geometry has to be rebuilt.
- Revisit if: the geologist confirms that the `*_top` surfaces start separate units.

### D3 Recharge for columns with an inactive top cell (decided 2026-12-13, implemented in M5)
- Question: `Model3DAPI._set_recharge` maps recharge entries to cells through `NODELIST`; a column
  whose top cell is removed by IDOMAIN gets no recharge in MF6.
- Fact: the layers follow the relief, so every active column of the current geometry has all its
  layers active (888,229 active cells = 9,157 active columns x 97 layers); the case does not occur.
- Options:
  a) write the recharge per column directly (entry i = column i), drop the `NODELIST` mapping, and
     assert at simulation build that the top cell of every active column is active;
  b) support it: set `IRCH` to the highest active layer of each column.
- Choice: **a)** assert and simplify.
- Revisit if: the geometry starts removing top cells (e.g. pits, lakes, a non-terrain-following top).

### D4 Removal of the old deep-model code (decided 2026-12-13, done in M5)
- Question: when to remove `hlavo/deep_model/` `build_modflow_grid.py`, `add_material_parameters.py`,
  `grid_to_paraview.py`, `model_3d_cfg.py`, `coupled_runtime.py`, `run_model.py`, `run_workflow.sh`.
  `hlavo/composed/model_3d.py` and `model_3d_api.py` still import `model_3d_cfg` / `coupled_runtime`.
- Options: a) remove at the end of M5, once materials and the simulation build use `Geometry`;
  b) keep until M7 or a later decision.
- Choice: **a)**. Also ends the config split between `hlavo/composed/model_3d.py` and
  `hlavo/deep_model/model_3d_cfg.py`. Keep the stored scenario outputs under
  `hlavo/deep_model/runs/`.
- Revisit if: a feature of the old code (plots, test configs in `deep_model/config`) is not ported yet.

## Milestones

1. Implement super simple unit test for the composed/model_composed.py that just couple model 1D mock (KalmanMock) and model 3D mock, 
   configure them through the config.yaml , follow tests/model_1d. 
   Modify existing mocks as needed, use some simple calculation so that you can check the result of it.
   Preserve datatime64 time tracking, but set the timestep so that you only perform few iterations to check that message passing and 
   synchronization.
   
   Milestone: Test works and effectively test already existing functionality in model_composed, worker_1d and model_3d
   You should not need to modify exiting model_* code, but of course apply fixes if you find bugs. You can also add a minimalistic inspection
   on the way, but remove them before end.
   
2. Goal test reading ZARR inputs and implement ZARR outputs for the coupled model.
   
   Implement KalmanScalingMock: it gets meteo and profiles from Model1D (see the stepmethod). If profiles are available use  mean moisture to set the scaling factor: 
   form 0.1 (zero moisture or not available) up to 0.8 (saturated profiles); return recharge given as scaling_factor * mean percipitation (in mm / m / day) over 48h window
   
   Implement Model3DDelay backend mock that 
   - initial accumulator (water_level) = -60
   - add all recharges * time_step to its inner accumulator
   - simulate drainage: acumulator = - positive_part_of(acumulator - -60) * time_step * 0.1
   - return water_level
   
   Implement the data writer class in two variants one simply writing to a file, other writing to the zarr-fuse store 
   designed by the hlavo/schemas/simulation_schema.yaml.
   The writer will be created in Model3D and it will collect data passed through the queues. These data will go into the site_prediction node,
   writing to the pressure_head (comming from the 3d model) and velocity (m/s , Darcy velocity comming from the 1D model). Fill coordinate "calibration" by the 
   initial datatime  when the writer was created so each simulation will currently has its own "calibration" item.
   The writer would read the wells dataset (using wells_schema.yaml) first to get positions and open intervals of the the wells, these positions will be later used by Model3D to ask the 3D backend 
   for reading the pressure_head values on the wells. Model3D will pass that to the writer and it will write to the well_prediction node of the simulation dataset.
   You may possibly need some tweaks on the simulation schema, this will actually be its first usage.
   
   Create a unit test to test a simulation of a single month from 1.3. 2025, that interval should have data from both the meteo and profiles.
   Use config.yaml in common format to instantiate the new mock classes, pass their parameters from there.
   
   Milestone: All implementations done, two unit test variants: for the file writerand for the ZARR writer, but overwrite URI to store into a local ZARR store.
   For the file writer do through test that correct number of entries of particular variables is there, do not check actual values. For the local zARR store jsut check sizes of coords.
   zarr-fuse open_storeshould allow overriding the schema URI by the system variable ZF_STORE_URL.If it will not work make the scehma copy and do the chenge in it.
   
   
3. make a basic unit test to test modflowapi fitting into structure of the composed.model_composed
   - you use the worker 1D and 1d model mock
   - you create a new Model3DAPI backend implementation having:
      a) initialization method called shortly after construction for building modflow model (just simple cube)
         and call modeflow.initialize()
      b) single step method consisting of
         - get results of the 1D model (passed though the queue) and prescribing it as a recharge on the top of the cube
         - call modflow.update()to perform next step
         - extract pressure heads from the top 
         - return them from the step so that Model3D could send them to 1D through the queue
   The test can use its own config.yaml and an approach applied in tests/model_1d. 
   It is a test only, but the Model3DAPI is a backbone of a new implementation so put all important bits to the implementation.
   Inject model building from the test since that would be test specific (simplistic geometry).
   See composed/modflow_driver_3d for inspiration, it has relatively good structure, but I want different order of steps in the time loop:
   (2.) = (1d model), 3. , 4. (modflow.update), 1. , 5. 
   It is also too wordy, try to make code more compact by deduplicaation and possibly creating attrs classes to pass data around.
   
   Milestone result: working test, no changes in the existing classes should be necessary, excercise writer as well
====   
   Now review the existing code in deep_model, this conains an older code that has its own entrypoints and lot of duplicit code. 
   However there are also several usefull test configurations in deep_model/config and very usefull plots and VTK output. 
   So I want to refactor key functionalities to the new backbone created in the milestones 1 up to 3.
====
4. Wrap the qgis_reader into a minimalistic class for: a) extracting geometry from the GIS project b) forming the modflow mesh with assigned materials.
   The geometry class should be able to be created from mere konfig file and the GIS, but then it should produce files in the workdir so that 
   the geometry class could be recreated just from theat folder now without the GIS. That should allow to separate GIS -> geometry step from actual simulation.
   Point is that we want to create geometry once on the desktop, check it i Paraview and then move to cluster and do remaining calculations there.
   The geometry should have no information about physical properties of the materials or which boundary conditions are applied.
   The geometry class should be abel to call a VTK geometry output function (should already be there) and functions to convert model XY coords to longitude, latitude and to JTSK (Křovák) back and forth.
   The command `hlavo/main.py build_model <config.yaml> <workdir>` used to work in man, but is now broken trying to simplify the Model3D convoluted classes. 
   Your goal is to make it work again but with clean implementation. Make the integration test `runs/composed_3D_only/run_build_model.sh` work again. 
   
5. Read the material properties from the config file into an xarray (variables for different vG paramters), material 'str' valued coord, (lo, init, hi) ... able to specify bounds for calibration.
   See the existing concept enabling prescribing each space dependent quantity a unique per material, but also provide defaults thorugh the `all` virtual material.
   Follow existing code to implement simulation build function it would take a common simulation config class, geometry class and material xarray dataset and it creates 
   the modflow simulation setup for the composed simulation (see the milestone 3.)
   
6. Implement class to represent a single pumping well (read from wells.zarr) able to appply the time dependent pumping to the model, could provide just basic
   representation and be passed to a method of the simulation build class. Idealy if that could be prescribed as a time series so that we just build the simulation and let it go.
   
7. Implement representation of the monitoring well and apply it as a reader to the interrupted modflow loop once after each modflow.update() ; in fact after the update the backend step is comppleted and we return to the Model3D time loop where we should call the backend for exctracting the wells values to write to ZARR throught the writer calss.
