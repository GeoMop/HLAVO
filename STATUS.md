# Status summary

`2026-12-13`: `78b9709` @ `codex/m5-materials` by `otto-severyn-tul (changes prepared by Claude agent)`

## Goal
Fix the pre-existing CI `Tests` failures (missing DVC data, missing S3 credentials) on the PR #48 branch.

## Changes summary
- Unstaged (not committed): [tests/conftest.py](/home/hlavo/workspace/tests/conftest.py) mock stores extended; [test_model_1d.py](/home/hlavo/workspace/tests/model_1d/test_model_1d.py) uses them; [test_well_data.py](/home/hlavo/workspace/tests/ingress/well_data/test_well_data.py) local store via `ZF_STORE_URL` + DVC skip; [wells_schema.yaml](/home/hlavo/workspace/hlavo/ingress/well_data/wells_schema.yaml) month step fixed; [test_qgis_reader.py](/home/hlavo/workspace/tests/deep_model/test_qgis_reader.py) and [test_process_one_meteo_raw.py](/home/hlavo/workspace/tests/ingress/scrapper/test_process_one_meteo_raw.py) skip without their data; PLAN.md, this entry.
- Before the fix, well-data tests run with local secrets wrote to `s3://hlavo-release/wells.zarr` (schema overrides the `STORE_URL` kwarg).

## Verified
- `dev/hlavo run bash tests/run`: 33 passed, 8 skipped, 0 failed (local, DVC data and `.secrets_env` present).

## Open items
- Not committed/pushed; CI (no DVC, no secrets) not yet run on the changes.
- `test_well_data.py` `__main__` block calls the tests without fixtures (was already broken).
- Release store `s3://hlavo-release/wells.zarr` may have been overwritten by earlier local test runs; check its content.

`2026-12-13`: `2fc36e2` @ `codex/m5-materials` by `otto-severyn-tul (changes prepared by Claude agent)`

## Goal
Milestone 5: materials xarray, MF6 simulation built from `Geometry` + materials for `Model3DAPI`, decisions D1-D4.

## Changes summary
- Committed on `codex/m5-materials` (from `main` `e7ee6a0`): `faf1c0a` docs/plan, `9612b20` D2 lens units ([geometry.py](/home/hlavo/workspace/hlavo/deep_model/geometry.py): `surface_names`, derived `material_names`), `64d9d46` [materials.py](/home/hlavo/workspace/hlavo/deep_model/materials.py), `19c3c78` [simulation_build.py](/home/hlavo/workspace/hlavo/deep_model/simulation_build.py) + [sites_1d.py](/home/hlavo/workspace/hlavo/composed/sites_1d.py) + D1 pressure / D3 recharge in [model_3d_api.py](/home/hlavo/workspace/hlavo/composed/model_3d_api.py), `9cf6fb3` [runs/composed_3D_only](/home/hlavo/workspace/runs/composed_3D_only/README.md) simulates with `Model3DAPI`, `2fc36e2` old deep-model code removed (D4).
- Interface change: 3D backends take `model_1d_cfg`; model builders take `(sim, Sites1D, config, ComposedData)`; `Model3DAPI` requires `model_1d.sites` and `model_1d.bottom_depth`.
- Geometry file format changed (`surface_name` coordinate): geometries built before M5 must be rebuilt.
- Docs commit after `2fc36e2`: [MILESTONES.md](/home/hlavo/workspace/MILESTONES.md) M5 status, [PLAN.md](/home/hlavo/workspace/PLAN.md) AGENT log and QaR, this entry.

## Verified
- `dev/hlavo run python -m pytest tests/composed tests/deep_model`: 22 passed (docker).
- `dev/hlavo run bash tests/run`: 31 passed, 7 skipped, 3 failed; the 3 failures (scraper test data missing, well_data `KeyError: 'molar'`) also fail without the M5 changes.
- `hlavo build_model runs/composed_3D_only/config.yaml`: 14 units (lenses Q6, Q5, Q3, Q2, Q1).
- `hlavo simulate runs/composed_3D_only/config.yaml`: exit 0 in ~25 s, 888229 active cells, pressure heads 0.72-1.07 m, all finite.

## Open items
- PR for `codex/m5-materials` not opened yet.
- QaR 2026-12-13 "M5 follow-ups" in [PLAN.md](/home/hlavo/workspace/PLAN.md): Kalman configs lack `sites`/`bottom_depth`, `visualize_results.py` broken, `doc/design.md`/`doc/models.md` stale, Kalman ignores `pressure_at_bottom`, only top layer convertible.
- Next: Milestone 6 (pumping wells).

`2026-12-13`: `e7ee6a0` @ `main` by `otto-severyn-tul (changes prepared by Claude agent)`

## Goal
Checkpoint after M3 and M4 were merged into `main`; refresh the milestone status.

## Changes summary
- Committed (by jbrezmorf): PR #44 (M3, `Model3DAPI`) merged 2026-12-04; PR #47 (M4, `Geometry`) merged 2026-12-07 (`e7ee6a0`), with `076fe56` (`Geometry.material` docstring) and `f03a519` (`.gitignore` no longer ignores `hlavo/deep_model/GIS`, which is DVC-tracked).
- Unstaged: [MILESTONES.md](/home/hlavo/workspace/MILESTONES.md) status block (M3, M4 merged; M5 next) and new section "Design decisions", [PLAN.md](/home/hlavo/workspace/PLAN.md) AGENT log, this entry.
- Local checkout switched from `codex/m4-geometry` to `main`, fast-forwarded to `origin/main`.

## Verified
- `gh` review of PR #44 / #47: no new review comments after the merges; no issue activity since 2026-12-03.
- CI `Tests` on `main`: 18 passed, 8 skipped, 5 failed, 1 error; only the known tests without data files or S3 credentials fail. `test_model_3d_api` passes, `test_geometry` 4 passed / 1 skipped.
- No tests run locally for this checkpoint (docs only).

## Open items
- Decisions for M5 taken 2026-12-13, recorded in [MILESTONES.md](/home/hlavo/workspace/MILESTONES.md) "Design decisions" D1-D4; not implemented yet (code still sends `water_table - top`, `Q*_top` units, NODELIST recharge mapping, old deep-model code present).
- PR #44 review threads were never answered (drafted replies not posted).
- Nit in `076fe56`: "Build from ..." should read "Built from ..." in `Geometry.material` docstring.
- Next: Milestone 5 (materials xarray, simulation build for `Model3DAPI`).

`2026-12-04`: `94fb0c8` @ `codex/m3-modflowapi` by `otto-severyn-tul (changes prepared by Claude agent)`

## Goal
Address the review comments of jbrezmorf on PR #44 (M3, `Model3DAPI`).

## Changes summary
- Unstaged: [hlavo/composed/model_3d_api.py](/home/hlavo/workspace/hlavo/composed/model_3d_api.py) docstrings: array shapes, dtypes and meaning in `GridMap` and its methods, `_set_recharge` argument format, where `full_heads` is used. Docs only.
- Unstaged: [hlavo/composed/model_composed.py](/home/hlavo/workspace/hlavo/composed/model_composed.py) comment: the 1D results reach `simulation.zarr` as `site_prediction/velocity` through `Model3D.writer`.
- Unstaged: [PLAN.md](/home/hlavo/workspace/PLAN.md) AGENT log and QaR (conda env lacks `modflow6`); this entry.
- Not merged yet: `origin/main` (`a0c3e2b`, PR #46 and docs; no conflicts, unrelated files).

## Verified
- `dev/hlavo run pytest tests/composed -vv -s -o faulthandler_timeout=60`: 6 passed (2026-12-04, docker image 0.2.0).
- `runs/composed_3d_writer/run_simulate.sh` from a clean state (`inputs/`, `simulation.zarr`, logs deleted): exit 0, `site_prediction` 31 x 2 x 1, `velocity` and `pressure_head` all finite.

## Open items
- `GridMap.site_pressure_heads`: which pressure the 3D model passes to 1D (water table - top, or top-layer head - top); reviewer decision (QaR 2026-10-14).
- Commit, merge `origin/main`, push, reply to the review threads.
- CI `Tests` still fails on the known data/S3 tests; dashboard "Containerize HLAVO backend" fails on the PR.

`2026-10-23`: `c8ab2b2` @ `codex/m4-geometry` by `otto-severyn-tul (changes prepared by Claude agent)`

## Goal
Milestone 4: geometry class around `qgis_reader` (GIS -> geometry files -> geometry without GIS), `build_model` working again.

## Changes summary
- Branch `codex/m4-geometry` created from `codex/m3-modflowapi` (`c8ab2b2`).
- Staged: new [hlavo/deep_model/geometry.py](/home/hlavo/workspace/hlavo/deep_model/geometry.py) and [tests/deep_model/test_geometry.py](/home/hlavo/workspace/tests/deep_model/test_geometry.py); [hlavo/main.py](/home/hlavo/workspace/hlavo/main.py) `build_model`; `build_modflow_grid.py` imports the moved helpers; `qgis_reader.py` required config keys; `runs/composed_3D_only` README, executable scripts; `.gitignore`; [MILESTONES.md](/home/hlavo/workspace/MILESTONES.md), [PLAN.md](/home/hlavo/workspace/PLAN.md); this entry.

## Verified
- `dev/hlavo run pytest tests/deep_model/test_geometry.py -vv`: 5 passed (2026-10-23).
- `runs/composed_3D_only/run_build_model.sh`: `geometry/geometry.nc` (9 MB), `geometry/geometry.vtm`; geometry identical to the former build (`model_with_mine/grid_materials.npz`).

## Open items
- Visual check of `geometry.vtm` in ParaView (user).
- QaR in [PLAN.md](/home/hlavo/workspace/PLAN.md): unit naming / layer depth remarks, removal of the old deep-model code in M5.
- Next: M5 (materials xarray, simulation build from `Geometry` + materials for `Model3DAPI`).

`2026-10-23`: `ba3cd22` @ `codex/m3-modflowapi` by `otto-severyn-tul (changes prepared by Claude agent)`

## Goal
Fix the precipitation unit of `SurfaceScalingMock` so `runs/composed_3d_writer` produces a realistic recharge.

## Changes summary
- Committed `ba3cd22`: 1D inputs read in the main process; `runs/composed_3d_writer` writes `simulation.zarr`.
- Staged: [hlavo/kalman/model_1d.py](/home/hlavo/workspace/hlavo/kalman/model_1d.py) `SurfaceScalingMock` converts the precipitation to m/day from the variable attribute `unit` (pint registry of zarr_fuse); new [tests/model_1d/test_surface_scaling_mock.py](/home/hlavo/workspace/tests/model_1d/test_surface_scaling_mock.py); APCP of [tests/composed/test_prediction_writer.py](/home/hlavo/workspace/tests/composed/test_prediction_writer.py) 10 mm/day in mm/s; run config comment and README; [PLAN.md](/home/hlavo/workspace/PLAN.md); this entry.

## Verified
- `dev/hlavo run pytest tests/model_1d/test_surface_scaling_mock.py tests/composed -vv -s -o faulthandler_timeout=60`: 8 passed (2026-10-23).
- `runs/composed_3d_writer/run_simulate.sh`: `velocity` 0 to 4.4e-3 m/day, level -60 to -59.985 m in `simulation.zarr`.

## Open items
- Commit, push, check CI; PR #44 review comment on `GridMap.site_pressure_heads` (QaR).
- Next milestone: M4.

`2026-10-23`: `7468573` @ `codex/m3-modflowapi` by `otto-severyn-tul (changes prepared by Claude agent)`

## Goal
Make `runs/composed_3d_writer` (2 sites) write its predictions: all ZARR access in the main process (decision with jbrezmorf, option D in [doc/question_zarr_fuse_open_store.md](/home/hlavo/workspace/doc/question_zarr_fuse_open_store.md)).

## Changes summary
- Committed `7468573`: comments at the MODFLOW API calls in [hlavo/composed/model_3d_api.py](/home/hlavo/workspace/hlavo/composed/model_3d_api.py).
- Staged: `load_inputs` of the 1D model classes ([hlavo/kalman/model_1d.py](/home/hlavo/workspace/hlavo/kalman/model_1d.py), `Model1DData.load_sites` / `from_datasets`), inputs loaded in `setup_models` ([hlavo/composed/model_composed.py](/home/hlavo/workspace/hlavo/composed/model_composed.py)) and passed to the workers ([hlavo/composed/worker_1d.py](/home/hlavo/workspace/hlavo/composed/worker_1d.py)); [tests/model_1d/test_model_1d.py](/home/hlavo/workspace/tests/model_1d/test_model_1d.py); run README, question doc, [PLAN.md](/home/hlavo/workspace/PLAN.md); this entry.

## Verified
- `dev/hlavo run pytest tests/composed -vv -s -o faulthandler_timeout=60`: 6 passed (2026-10-23).
- `runs/composed_3d_writer/run_simulate.sh`: finished (31 steps, both 1D workers done); `simulation.zarr` contains `site_prediction` (`velocity`, `pressure_head`, 31 x 2 x 1, finite) and `well_prediction` (`water_level`).

## Open items
- Recharge near zero (`APCP` mm/s vs mm/day, QaR); zarr_fuse read-only open (option A) as a later improvement; large inputs for long runs may need `client.scatter`.
- Commit, push, check CI; PR #44 review comment on `GridMap.site_pressure_heads` (QaR).
- Next milestone: M4.

`2026-10-15`: `94fb0c8` @ `codex/m3-modflowapi` by `otto-severyn-tul (changes prepared by Claude agent)`

## Goal
Checkpoint after pushing the `calibration` fixes to PR #44.

## Changes summary
- Committed `cda6757` (calibration as datetime in writer and schema, schema test times) and merged `origin/codex/m3-modflowapi` (`3bc98e9`) as `94fb0c8`; pushed, branch in sync with `origin`.

## Verified
- CI `Tests` run #257 on `94fb0c8` (zarr_fuse `main` from GitHub): 12 passed, 7 skipped, 5 failed, 1 error. Failing only the known tests without data or S3 credentials: `test_qgis_reader` (2), `test_process_one_meteo_raw`, `test_well_data` (2), `test_model_1d::test_step` (error). `tests/composed` and `tests/schemas` pass on CI.
- CI `HLAVO Dashboard - pull request` run #118 fails in "Containerize HLAVO backend" (exit code 125), as on `3bc98e9` (run #117); unrelated to this branch's code.

## Open items
- QaR in [PLAN.md](/home/hlavo/workspace/PLAN.md): review comment on `GridMap.site_pressure_heads`, CI data/S3 tests, zarr_fuse pinning, velocity unit, zarr_fuse writes on open, guessed default in `Model3DBackendMock`, writer `mode="w"`.
- Next milestone: M4 (geometry class around `qgis_reader`, `build_model`).

`2026-10-14`: `7481208` @ `codex/m3-modflowapi` by `otto-severyn-tul (changes prepared by Claude agent)`

## Goal
Fix the CI failures of the M3 branch caused by the `calibration` coordinate (writer and schema) and the wrong expected times in the schema test, before the review of PR #44 continues.

## Changes summary
- Remote: PR #43 (M2) merged into `main` (`688d0f8`, 2026-09-30); jbrezmorf merged `main` into `codex/m3-modflowapi` (`3bc98e9`, only adds the api.met.no header in `hlavo/ingress/scrapper/endpoints_config.yaml`); the local branch is 2 commits behind. PR #44 now targets `main`.
- Staged: [hlavo/composed/prediction_writer.py](/home/hlavo/workspace/hlavo/composed/prediction_writer.py) writes `calibration` as `datetime64[m]`, checked in [tests/composed/test_prediction_writer.py](/home/hlavo/workspace/tests/composed/test_prediction_writer.py) (prepared 2026-09-30).
- Staged: [hlavo/schemas/simulation_schema.yaml](/home/hlavo/workspace/hlavo/schemas/simulation_schema.yaml) without `type: str[16]` for both `calibration` coordinates; [tests/schemas/test_simulation.py](/home/hlavo/workspace/tests/schemas/test_simulation.py) expected `date_time` in UTC for CET winter input; [PLAN.md](/home/hlavo/workspace/PLAN.md) AGENT log and QaR; this entry.

## Verified
- `dev/hlavo run pytest tests/schemas tests/composed/test_prediction_writer.py -vv`: 3 passed (2026-10-14).
- `dev/hlavo run pytest tests/composed -vv -s -o faulthandler_timeout=60`: 6 passed (2026-10-14, zarr_fuse `a2a23c5`); the `ERROR` log lines come from the intended failure in `test_setup_models_fails_fast_when_1d_worker_fails`.
- Writer fix alone: `dev/hlavo run pytest tests/composed -vv -s -o faulthandler_timeout=60`: 6 passed (2026-09-30, zarr_fuse `a2a23c5`).

## Open items
- Commit, pull `3bc98e9` (no overlapping files), push; check CI `Tests`. Remaining expected CI failures: missing data files and S3 credentials (QaR). CI installs zarr_fuse `main`, now `7886db2` (changed `dtype_converter`), local venv has `a2a23c5`.
- PR #44 review comment on `GridMap.site_pressure_heads` (QaR in [PLAN.md](/home/hlavo/workspace/PLAN.md)).
- Next milestone: M4 (geometry class around `qgis_reader`, `build_model`).

`2026-09-30`: `2012f9b` @ `codex/m3-modflowapi` by `otto-severyn-tul (changes prepared by Claude agent)`

## Goal
Milestone 3 (`Model3DAPI`, MODFLOW 6 through modflowapi) on top of the reviewed M2 branch, plus the coding-rule fixes found when checking the M3 code against `python_coding.md`.

## Changes summary
- Committed `2a951fa`: [hlavo/composed/model_3d_api.py](/home/hlavo/workspace/hlavo/composed/model_3d_api.py) `Model3DAPI` backend, `close` of writer and backend in `Model3D.run_loop`, Dask deadlock fix (`compute(scheduler="synchronous")`), test [tests/composed/test_model_3d_api.py](/home/hlavo/workspace/tests/composed/test_model_3d_api.py) with [tests/composed/modflow_cube.py](/home/hlavo/workspace/tests/composed/modflow_cube.py).
- Committed `2012f9b`: merge of `codex/m2-zarr-coupled-output` (`3c01cbf` bookkeeping, `c6fb00a` run `runs/composed_3d_writer`), conflict-free.
- Staged: coding-rule fixes in [hlavo/composed/model_3d_api.py](/home/hlavo/workspace/hlavo/composed/model_3d_api.py) (required `time_step_hours` and `ims`, single `libmf6` location, `initialize()` once, `??` unit marker), `close()` on all backends ([hlavo/composed/model_3d.py](/home/hlavo/workspace/hlavo/composed/model_3d.py), [hlavo/deep_model/coupled_runtime.py](/home/hlavo/workspace/hlavo/deep_model/coupled_runtime.py)), `ims` in the test config; [PLAN.md](/home/hlavo/workspace/PLAN.md) AGENT log and QaR; this entry.
- Unstaged (review of jbrezmorf): no `try` blocks in `hlavo/composed` and `tests/composed` (new fixture `dask_client` in [tests/composed/conftest.py](/home/hlavo/workspace/tests/composed/conftest.py)), MF6 API documentation in [hlavo/composed/model_3d_api.py](/home/hlavo/workspace/hlavo/composed/model_3d_api.py), flopy package comments in [tests/composed/modflow_cube.py](/home/hlavo/workspace/tests/composed/modflow_cube.py).
- Staged: removal from the index of the generated `runs/composed_3d_writer/inputs` and `runs/composed_3d_writer/simulation.zarr` (105 files committed in `c6fb00a`); files stay on disk and are ignored.

## Verified
- `2a951fa`: `dev/hlavo run pytest tests/composed -vv -s -o faulthandler_timeout=60`: 6 passed (2026-09-23).
- Coding-rule fixes: `dev/hlavo run pytest tests/composed -vv -s -o faulthandler_timeout=60`: 6 passed (2026-09-30); libmf6 found at `/home/hlavo/miniconda3/envs/hlavo/lib/libmf6.so`, heads identical to `2a951fa`.
- Review changes (no try blocks, `dask_client` fixture, API docs): same command, 6 passed (2026-09-30); only zarr `UnstableSpecificationWarning` and `.partial` warnings (see the zarr_fuse QaR).

## Open items
- Review changes committed and pushed as `012db1c`. CI `Tests` failed on it: `modflowapi` missing in the CI venv (collection errors in `tests/composed`). Fixed in `7481208`: `modflowapi` added to [pyproject.toml](/home/hlavo/workspace/pyproject.toml). CI run #252 then failed in `test_zarr_prediction_writer_coord_sizes` (zarr_fuse `main` encodes the datetime-unit `calibration` coordinate; the writer wrote a string). Unstaged fix in [hlavo/composed/prediction_writer.py](/home/hlavo/workspace/hlavo/composed/prediction_writer.py) (`calibration` as `datetime64[m]`) and its test; verified locally with zarr_fuse `a2a23c5` (as on CI): `tests/composed` 6 passed; commit, push, check CI. The other CI failures (data files, S3 credentials, timezone) are pre-existing and also on `main`, see QaR.
- Open QaR items in [PLAN.md](/home/hlavo/workspace/PLAN.md): velocity unit, zarr_fuse writes on open ([doc/question_zarr_fuse_open_store.md](/home/hlavo/workspace/doc/question_zarr_fuse_open_store.md)), guessed default in `Model3DBackendMock`, writer `mode="w"`.
- Next milestone: M4 (geometry class around `qgis_reader`, `build_model`).

`2026-09-30`: `3c01cbf` @ `codex/m2-zarr-coupled-output` by `otto-severyn-tul (changes prepared by Claude agent)`

## Goal
Add a run `runs/composed_3d_writer`: the composed model (Model1D + SurfaceScalingMock, Model3DDelay) over March 2025 writing its predictions into a local ZARR store, running without network access.

## Changes summary
- Committed on top of `3c01cbf`: [runs/composed_3d_writer/config.yaml](/home/hlavo/workspace/runs/composed_3d_writer/config.yaml), [runs/composed_3d_writer/run_simulate.sh](/home/hlavo/workspace/runs/composed_3d_writer/run_simulate.sh), [runs/composed_3d_writer/prepare_inputs.py](/home/hlavo/workspace/runs/composed_3d_writer/prepare_inputs.py) (synthetic local profile/meteo/wells stores + schema copies in `inputs/`, called by `run_simulate.sh`), [runs/composed_3d_writer/README.md](/home/hlavo/workspace/runs/composed_3d_writer/README.md).
- Committed: [hlavo/kalman/model_1d.py](/home/hlavo/workspace/hlavo/kalman/model_1d.py) and [hlavo/composed/prediction_writer.py](/home/hlavo/workspace/hlavo/composed/prediction_writer.py) load with `.compute(scheduler="synchronous")`, identical to the Dask deadlock fix in `2a951fa` on `codex/m3-modflowapi`.
- Committed: `.gitignore` (run outputs `simulation.zarr`, `inputs`), [PLAN.md](/home/hlavo/workspace/PLAN.md) QaR items (APCP unit, writer `mode="w"`, duplicated input builders, deadlock wording, zarr_fuse writes on open).
- Committed: [doc/question_zarr_fuse_open_store.md](/home/hlavo/workspace/doc/question_zarr_fuse_open_store.md): open question with options for the zarr_fuse issue below.

## Verified
- `runs/composed_3d_writer/run_simulate.sh 2>&1 | tee runs/composed_3d_writer/run.log`:
  - with S3 inputs: failed, connection timeout to `s3.cl4.du.cesnet.cz` (S3 server problem); switched to local inputs.
  - local inputs, before the deadlock fix: `prepare_inputs.py` wrote all three stores; the run hung in the meteo load of site 2 (Dask deadlock).
  - local inputs, with the deadlock fix: fails at the start with `ContainsGroupError ... at path 'Uhelna'` from `zf.open_store` in `load_meteo_data` (concurrent opens of the same store by the two 1D workers); the fail-fast loop reported it immediately.
- No unit tests run after the two-line deadlock change on this branch (same change passed `tests/composed` on `codex/m3-modflowapi`).

## Open items
- Decide the zarr_fuse fix ([doc/question_zarr_fuse_open_store.md](/home/hlavo/workspace/doc/question_zarr_fuse_open_store.md)); the run cannot pass with 2 sites until then (1 site as a stopgap).
- After the run passes: check `simulation.zarr` contents and the README inspection command, add the AGENT log entry, run `tests/composed`.
- The run is committed in its failing state (2 sites); see the first open item.

`2026-09-30`: `eb16876` @ `codex/m2-zarr-coupled-output` by `otto-severyn-tul (changes prepared by Claude agent)`

## Goal
Finish Milestone 2 (zarr inputs and outputs of the composed model) after the July merge, and fix the issues found on the way before starting Milestone 3.

## Changes summary
- Committed `a418d43` (2026-07-09, user): bug fixes after the July 9th meeting; it also placed the `Kalman*`/`Surface*` aliases inside `Model1DConstantWeather.step()` (IndentationError) and overwrote `plan.md` with the `PLAN.md` content (case collision on macOS).
- Committed `0b6b2e4`: [hlavo/kalman/model_1d.py](/home/hlavo/workspace/hlavo/kalman/model_1d.py) alias placement fix, `site_id` argument of `SurfaceScalingMock.kalman_step()`, `moisture_sigma` from the config for mocks; [hlavo/composed/model_3d.py](/home/hlavo/workspace/hlavo/composed/model_3d.py) `Model3DDelay.initial_heads_to_1d()` returns the initial water level; [tests/composed/test_composed_kalman_mock_config.yaml](/home/hlavo/workspace/tests/composed/test_composed_kalman_mock_config.yaml) uses the canonical `SurfaceMock`.
- Committed `eb16876`: [MILESTONES.md](/home/hlavo/workspace/MILESTONES.md) restored milestone plan with status (M1, M2 done) and `plan.md` removed; fail-fast `_receive_from_1d` in [hlavo/composed/model_3d.py](/home/hlavo/workspace/hlavo/composed/model_3d.py) with the 1D futures passed from [hlavo/composed/model_composed.py](/home/hlavo/workspace/hlavo/composed/model_composed.py); half-open `dataset_time_slice` in [hlavo/kalman/model_1d.py](/home/hlavo/workspace/hlavo/kalman/model_1d.py); new fail-fast test in [tests/composed/test_composed_kalman_mock.py](/home/hlavo/workspace/tests/composed/test_composed_kalman_mock.py).
- Unstaged: [PLAN.md](/home/hlavo/workspace/PLAN.md) AGENT log and QaR entries for the above, and this entry (bookkeeping only).
- Branch `codex/m3-modflowapi` (`2a951fa`) builds on this one: Milestone 3 `Model3DAPI` and the Dask deadlock fix in `Model1DData.from_config()`.

## Verified
- `dev/hlavo run pytest tests/composed -vv -s` from the host (docker image), 2026-09-23: 4 passed at `0b6b2e4`, 5 passed at `eb16876`. Not re-run for this bookkeeping-only update.
- From the test logs: the first 1D step receives `bottom_head=-60.0`; `SurfaceScalingMock` recharge is 0.0045 m/day on 4 steps (2 sites x 2 profile dates) and 0.001 m/day otherwise; the fail-fast test gets the worker `ValueError` within about 1 s; no `queue_get` scheduler tracebacks.

## Open items
- `test_zarr_prediction_writer_coord_sizes` can hang intermittently on this branch (Dask deadlock in `Model1DData.from_config()`); the fix is only in `2a951fa` on `codex/m3-modflowapi`.
- Velocity unit mismatch (schema m/s vs. m/day in the code), leftover compatibility code, the `plan.md` deletion when merging to `main`, and stale untracked test stores: see QaR in [PLAN.md](/home/hlavo/workspace/PLAN.md).
- The known zarr v3 `UnstableSpecificationWarning` for fixed-length UTF32 strings remains.

`2026-06-08`: `cae58ef` @ `codex/m2-zarr-coupled-output` by `Codex <codex@openai.com>`

## Goal
Tighten Milestone 2 of the composed coupling plan so the mock naming, config shape, and writer tests match the intended design instead of relying on ad hoc compatibility only.

## Changes summary
- Unstaged: [hlavo/kalman/model_1d.py](/home/hlavo/workspace/hlavo/kalman/model_1d.py) now defines canonical `SurfaceMock` and `SurfaceScalingMock` names, keeps `KalmanMock` and `KalmanScalingMock` as compatibility aliases, and makes the scaling mock use an explicit trailing 48-hour precipitation window before converting mean precipitation from `mm/day` to `m/day`.
- Unstaged: [tests/composed/test_prediction_writer.py](/home/hlavo/workspace/tests/composed/test_prediction_writer.py) now uses canonical Milestone 2 config keys: `model_3d.backend_class_name`, `model_1d.site_ids`, and `kalman_class_name: "SurfaceScalingMock"`.
- Unstaged: [tests/composed/test_composed_config.yaml](/home/hlavo/workspace/tests/composed/test_composed_config.yaml) now uses `kalman_class_name: "SurfaceMock"` instead of the legacy mock name.
- Unstaged: [hlavo/composed/model_3d.py](/home/hlavo/workspace/hlavo/composed/model_3d.py) now resolves `backend_class_name` safely from either the canonical top-level field or the older nested location without eager fallback evaluation.
- Unstaged from earlier in this thread and still relevant: [hlavo/composed/model_composed.py](/home/hlavo/workspace/hlavo/composed/model_composed.py) accepts canonical `model_1d.site_ids` and still tolerates legacy `model_1d.sites` by deriving positional ids.

## Verified
- `python -m py_compile /home/hlavo/workspace/hlavo/kalman/model_1d.py /home/hlavo/workspace/tests/composed/test_prediction_writer.py`
  compile check passed.
- `PYTEST_ADDOPTS='tests/composed/test_prediction_writer.py::test_file_prediction_writer_counts_entries -vv -s -o faulthandler_timeout=15' ./tests/run`
  result: `1 passed`.
- `PYTEST_ADDOPTS='tests/composed/test_prediction_writer.py tests/composed/test_composed.py -vv -s -o faulthandler_timeout=20' ./tests/run`
  result: `3 passed`.

## Open items
- The composed runtime still carries compatibility paths for legacy `Kalman*` mock names and legacy `model_1d.sites`; the tests now use the canonical Milestone 2 shape, but repository-wide cleanup of old configs was not done in this step.
- Zarr-based tests still emit existing warnings about unstable fixed-length UTF32 dtypes and transient `.partial` objects; no storage-layer cleanup was attempted here.

`2026-06-05`: `92c170a` @ `codex/m1-composed-mock-test` by `Jan Brezina`

## Goal
Resolve the `tests/composed/test_composed.py` merge by keeping the local `Model1DConstantWeather` target state and split the incoming zarr-backed `Model1D` + `KalmanMock` coverage into its own test/config pair.

## Changes summary
- Staged: [tests/composed/test_composed.py](/home/hlavo/workspace/tests/composed/test_composed.py) is resolved to the local constant-weather orchestration test again.
- Staged: [tests/composed/test_composed_kalman_mock.py](/home/hlavo/workspace/tests/composed/test_composed_kalman_mock.py) adds a separate composed test that copies the production schemas, rewrites them to temporary local `file://` zarr stores, fills those stores through `zarr_fuse`, and exercises `Model1D` with `KalmanMock`.
- Staged: [tests/composed/test_composed_kalman_mock_config.yaml](/home/hlavo/workspace/tests/composed/test_composed_kalman_mock_config.yaml) adds the dedicated config for the new zarr-backed case, including the minimal `kalman_config.measurements_noise_*` keys still required by `Model1D.create_kalman_measurements_config(...)`.
- Clean after conflict resolution: [tests/composed/test_composed_config.yaml](/home/hlavo/workspace/tests/composed/test_composed_config.yaml) stays on the local `Model1DConstantWeather` setup and no longer carries the incoming zarr-mock variant inline.

## Verified
- `python3 -m py_compile tests/composed/test_composed.py tests/composed/test_composed_kalman_mock.py`
  result: compile checks passed after the merge split.
- `timeout 90s python3 - <<'PY' ...`
  result: direct reproduction of the new zarr-backed composed path completed to `2025-03-07T00:00:00`; the initial hang was traced to missing `kalman_config.measurements_noise_level` / `measurements_noise_distr_type` in the new config and then fixed.
- `PYTEST_ADDOPTS='tests/composed/test_composed.py -q tests/composed/test_composed_kalman_mock.py -q' timeout 300s tests/run`
  result: both composed tests passed; pytest reported only the expected `zarr` `UnstableSpecificationWarning` warnings for fixed-length UTF32 string dtypes in the temporary mock stores.

## Open items
- The new zarr-backed composed test still emits `zarr` `UnstableSpecificationWarning` warnings for fixed-length UTF32 string arrays. The test passes, but the temporary store layout is not warning-free.

`2026-06-04`: `2a57707` @ `main` by `Codex <codex@openai.com>`

## Goal
Resolve the `STATUS.md` merge conflict by reconciling the local export-geometry handoff with the newer composed/logging handoff and keeping the status history consistent with the current worktree.

## Changes summary
- Resolved the conflict in [STATUS.md](/home/hlavo/workspace/STATUS.md) by keeping both branches' handoff entries, newest first, instead of dropping either the `2026-06-03` composed/logging work or the `2026-04-29` export-geometry work.
- Cleaned the `2026-06-03` status entry so it reflects the final local state rather than an intermediate reverted ParFlow attempt: [tests/soil_parflow/test_parflow_model.py](/home/hlavo/workspace/tests/soil_parflow/test_parflow_model.py) carries the interface fix, while [hlavo/soil_parflow/parflow_model.py](/home/hlavo/workspace/hlavo/soil_parflow/parflow_model.py) keeps the original production behavior.
- Removed merge-helper snapshots `STATUS_BACKUP_1616747.md`, `STATUS_BASE_1616747.md`, `STATUS_LOCAL_1616747.md`, and `STATUS_REMOTE_1616747.md` after folding their content into the main status history.

## Verified
- `grep -R -n '<<<<<<<\|=======\|>>>>>>>' STATUS*`
  result: conflict markers were present only in `STATUS.md` and `STATUS_BACKUP_1616747.md` before the merge cleanup.
- `git rev-parse --short HEAD`
  result: current `HEAD` is `2a57707` on `main`, used for this reconciliation checkpoint.

## Open items
- This reconciliation pass did not rerun runtime or pytest commands; it only merged the two diverged status histories and corrected the top handoff entry to match the present files.

`2026-06-03`: `4a5cf2e` @ `MS_distr` by `Codex`

## Goal
Fix `runs/composed_1d_only` visibility and noisy output problems while checking whether the apparent infinite loop is still non-advancing.

## Changes summary
- Tracked/uncommitted: [hlavo/misc/logging_utils.py](/home/hlavo/workspace/hlavo/misc/logging_utils.py) now owns the shared HLAVO logging setup, and [hlavo/main.py](/home/hlavo/workspace/hlavo/main.py) plus [hlavo/composed/worker_1d.py](/home/hlavo/workspace/hlavo/composed/worker_1d.py) call that common implementation instead of carrying duplicated handler/root-level logic.
- Tracked/uncommitted: [hlavo/kalman/model_1d.py](/home/hlavo/workspace/hlavo/kalman/model_1d.py) no longer branches on `KalmanMock`; `Model1D` always loads datasets through `Model1DData.from_config(...)`.
- Tracked/uncommitted: [tests/conftest.py](/home/hlavo/workspace/tests/conftest.py), [tests/composed/test_composed.py](/home/hlavo/workspace/tests/composed/test_composed.py), and [tests/composed/test_composed_config.yaml](/home/hlavo/workspace/tests/composed/test_composed_config.yaml) now create local zarr-backed mock profile/surface stores via a pytest fixture, inject the generated schema paths into a temporary runtime config, and keep the composed Dask test on a single mock 1D site.
- Tracked/uncommitted: [hlavo/main.py](/home/hlavo/workspace/hlavo/main.py), [hlavo/composed/worker_1d.py](/home/hlavo/workspace/hlavo/composed/worker_1d.py), and [hlavo/misc/logging_utils.py](/home/hlavo/workspace/hlavo/misc/logging_utils.py) now centralize HLAVO logging: root stdout stays `INFO`, the `hlavo` logger tree stays `DEBUG`, and per-site worker debug logs go to files such as `worker_1d_site_1.log` rather than the main `calculation.log`.
- Tracked/uncommitted: [tests/soil_parflow/test_parflow_model.py](/home/hlavo/workspace/tests/soil_parflow/test_parflow_model.py) was corrected to the current ParFlow wrapper contract instead of changing production behavior: `parflow.log` is checked for ParFlow success text, and `velocity` is expected as a face-centered `NZ + 1` array while `pressure` and `moisture` remain cell-centered `NZ` arrays. [hlavo/soil_parflow/parflow_model.py](/home/hlavo/workspace/hlavo/soil_parflow/parflow_model.py) keeps its original interface.
- Tracked/uncommitted: [hlavo/composed/model_3d.py](/home/hlavo/workspace/hlavo/composed/model_3d.py) now tolerates the merge split in 3D config shape by accepting `model_3d.backend_class_name` from either the top level or `model_3d.common`, and the mock backend again reads `time_step_hours` from the config object it actually receives. [hlavo/kalman/model_1d.py](/home/hlavo/workspace/hlavo/kalman/model_1d.py) now supports mock configs with `site_ids` as well as `sites`, and restores `sensor_depth` in the synthetic mock dataset so measurement setup does not crash. [tests/schemas/test_simulation.py](/home/hlavo/workspace/tests/schemas/test_simulation.py) now resolves the simulation schema by repository path rather than the current working directory.
- Tracked/uncommitted: [runs/composed_1d_only/composed_config.yaml](/home/hlavo/workspace/runs/composed_1d_only/composed_config.yaml), [tests/model_1d/composed_config.yaml](/home/hlavo/workspace/tests/model_1d/composed_config.yaml), and [tests/model_1d/test_model_1d.py](/home/hlavo/workspace/tests/model_1d/test_model_1d.py) now use the config-defined two-hour simulation window `2025-03-06T00:00:00` to `2025-03-06T02:00:00`.
- Tracked/uncommitted: [tests/composed/test_composed_config.yaml](/home/hlavo/workspace/tests/composed/test_composed_config.yaml), [tests/composed/test_composed.py](/home/hlavo/workspace/tests/composed/test_composed.py), and [hlavo/kalman/model_1d.py](/home/hlavo/workspace/hlavo/kalman/model_1d.py) update the composed mock test to the current config schema and provide in-memory mock datasets for `KalmanMock`.
- Tracked/uncommitted: [hlavo/composed/model_3d.py](/home/hlavo/workspace/hlavo/composed/model_3d.py) lets the mock 3D backend use `model_3d.common.time_step_hours`, and [hlavo/kalman/kalman_state.py](/home/hlavo/workspace/hlavo/kalman/kalman_state.py) allows empty measurement structures to encode as an empty vector.
- Tracked/uncommitted: [hlavo/kalman/kalman.py](/home/hlavo/workspace/hlavo/kalman/kalman.py), [hlavo/kalman/model_1d.py](/home/hlavo/workspace/hlavo/kalman/model_1d.py), [hlavo/misc/auxiliary_functions.py](/home/hlavo/workspace/hlavo/misc/auxiliary_functions.py), and [hlavo/soil_parflow/parflow_model.py](/home/hlavo/workspace/hlavo/soil_parflow/parflow_model.py) replace raw print diagnostics with logging, summarize array/dataset DEBUG diagnostics, make ParFlow scratch directory names unique by process/thread/time, and report Kalman local target/completion progress.
- Tracked/uncommitted: [hlavo/composed/model_3d.py](/home/hlavo/workspace/hlavo/composed/model_3d.py) preserves mock backend `site_id -> head` mappings and returns the final loop time; [hlavo/composed/model_composed.py](/home/hlavo/workspace/hlavo/composed/model_composed.py) no longer converts that final time through `float()`.
- Staged before this coding work: [PLAN.md](/home/hlavo/workspace/PLAN.md) and [dev/.codex_docker/config.toml](/home/hlavo/workspace/dev/.codex_docker/config.toml) had pre-existing tracked edits. [PLAN.md](/home/hlavo/workspace/PLAN.md) now also contains this session's AGENT log and QaR notes.

## Verified
- `python3 -m py_compile hlavo/kalman/kalman_state.py hlavo/misc/logging_utils.py hlavo/main.py hlavo/composed/worker_1d.py` passed.
- `timeout 180s bash runs/run_0.sh simulate runs/composed_1d_only/composed_config.yaml -w runs/composed_1d_only` passed after the shared logging refactor and the minimal `MeasurementsStructure.encode()` regression fix.
- `python3 -m py_compile hlavo/composed/model_composed.py hlavo/kalman/model_1d.py tests/conftest.py tests/composed/test_composed.py` passed.
- `PYTEST_ADDOPTS='tests/composed/test_composed.py -q' timeout 120s tests/run` passed after removing the `KalmanMock` branch and moving mock data setup into the fixture-backed local zarr store.
- `python3 -m py_compile hlavo/composed/model_3d.py hlavo/kalman/model_1d.py hlavo/kalman/kalman_state.py tests/composed/test_composed.py tests/model_1d/test_model_1d.py` passed.
- `PYTEST_ADDOPTS='tests/composed/test_composed.py -q' timeout 120s tests/run` passed: `1 passed`.
- `python3 -m py_compile hlavo/composed/worker_1d.py` passed after simplifying the worker-specific log routing.
- `PYTEST_ADDOPTS='tests/composed/test_composed.py -q' timeout 180s tests/run` passed after removing the worker `contextvars` filter: `1 passed`.
- `python3 -m py_compile hlavo/misc/logging_utils.py hlavo/composed/worker_1d.py` passed after merging the worker file-handler helper into `logging_utils.py`.
- `PYTEST_ADDOPTS='tests/composed/test_composed.py -q' timeout 180s tests/run` passed after moving worker file-handler setup to the shared utility: `1 passed`.
- `python3 -m py_compile hlavo/misc/logging_utils.py hlavo/composed/worker_1d.py hlavo/main.py` passed after switching the shared logging helpers to explicit logger parameters and `LevelFormatter()`.
- `PYTEST_ADDOPTS='tests/composed/test_composed.py -q' timeout 180s tests/run` passed after updating the logging call sites to `set_hlavo_loggers(...)`: `1 passed`.
- `python3 -m py_compile hlavo/misc/logging_utils.py hlavo/main.py hlavo/composed/worker_1d.py` passed after collapsing the helper API back to fixed root/stdout and `hlavo`/debug destinations.
- `PYTEST_ADDOPTS='tests/composed/test_composed.py -q' timeout 180s tests/run` passed after switching call sites to `ensure_debug_file_handler(...)`: `1 passed`.
- `python3 -m py_compile hlavo/soil_parflow/parflow_model.py tests/soil_parflow/test_parflow_model.py` passed after reverting the production-only ParFlow changes and moving the fix into the test.
- `PYTEST_ADDOPTS='tests/soil_parflow/test_parflow_model.py -q tests/model_1d/test_model_1d.py -q' timeout 240s tests/run` passed, confirming the face-centered `velocity` shape is still compatible with the model_1d / Kalman path.
- `python3 -m py_compile hlavo/composed/model_3d.py hlavo/kalman/model_1d.py tests/schemas/test_simulation.py` passed after restoring merge compatibility for the composed mock config path and the schema test path.
- `timeout 180s python3 -m pytest tests/composed/test_composed.py -q -s` passed: `1 passed`.
- `PYTEST_ADDOPTS='tests/composed/test_composed.py -q tests/schemas/test_simulation.py -q' timeout 240s tests/run` passed: `2 passed`.
- `PYTEST_ADDOPTS='tests/model_1d/test_model_1d.py -q' timeout 180s tests/run` passed: `1 passed, 3 skipped`.
- `timeout 180s bash runs/run_0.sh simulate runs/composed_1d_only/composed_config.yaml -w runs/composed_1d_only` passed. Stdout showed exactly two 3D intervals (`00:00 -> 01:00`, `01:00 -> 02:00`), each with `[UKF] step 01/01 complete: parflow_evals=33, model_iterations=1320`, and final 3D time `2025-03-06T02:00:00`.
- `grep -E "botocore|s3fs|aiohttp" -n runs/composed_1d_only/calculation.log | tail -20` produced no output after narrowing DEBUG to `hlavo.*`.
- `grep -n "DEBUG.*hlavo.kalman" runs/composed_1d_only/calculation.log | tail -5` produced no output, while the same grep on `runs/composed_1d_only/worker_1d_site_1.log` showed Kalman DEBUG records.
- `tail runs/composed_1d_only/worker_1d_site_1.log` confirmed worker Kalman DEBUG records are written to the per-site worker log after separating worker file logging from `calculation.log`.
- `python3 -m py_compile hlavo/misc/auxiliary_functions.py hlavo/composed/worker_1d.py hlavo/kalman/model_1d.py hlavo/kalman/kalman.py hlavo/soil_parflow/parflow_model.py hlavo/composed/model_3d.py hlavo/composed/model_composed.py hlavo/main.py` passed.
- `timeout 70s bash runs/run_0.sh simulate runs/composed_1d_only/composed_config.yaml -w runs/composed_1d_only` timed out while progressing, with stdout showing 1D worker start, `[UKF] Step 1/24`, step 1 completion, and step 2 start; no raw `value`, `data array`, or `sqrt func call` prints appeared.
- `python3 -m py_compile hlavo/misc/logging_utils.py hlavo/main.py hlavo/composed/worker_1d.py hlavo/kalman/model_1d.py hlavo/kalman/kalman.py` passed after message-format changes.
- `timeout 65s bash runs/run_0.sh simulate runs/composed_1d_only/composed_config.yaml -w runs/composed_1d_only` timed out while progressing, with stdout showing compact INFO lines such as `20:34:36 INFO  [UKF] step 01/24 target=2025-03-06T01:00:00` and `20:35:02 INFO  [UKF] step 01/24 complete: parflow_evals=33, model_iterations=1320`.
- `tail runs/composed_1d_only/calculation.log` confirmed worker Kalman DEBUG records are written and state arrays/datasets are summarized rather than dumped as full arrays.
- `timeout 300s tests/run` timed out after progress markers `F.....`; `timeout 180s env PYTEST_ADDOPTS='-x' tests/run` stopped at the first failure in `tests/composed/test_composed.py::test_setup_models_uses_real_dask_queues_with_config_mocks`.

## Open items
- The fixture-backed composed mock test passes, but it emits `zarr` warnings about `Uhelna` / `parflow` not being recognized as components of a Zarr hierarchy. The minimal local store layout is sufficient for the test but not warning-free.
- Integrated runs in this environment can warn that Dask port `8787` is already in use and pick another dashboard port. The run still succeeds.
- The completed `runs/composed_1d_only` process still reports `Unclosed client session` warnings from `aiohttp` at shutdown. The simulation succeeds, but cleanup of the underlying zarr/S3 or Dask client sessions should be reviewed separately.

`2026-04-29`: `cfad588` @ `main` by `Codex`

## Goal
Add reusable Paraview exports for built deep-model workspaces, including QGIS input surfaces and a terrain-conforming geometry grid, and verify them on `runs/composed_test/workdir`.

## Changes summary
- Unstaged: [hlavo/main.py](/home/hlavo/workspace/hlavo/main.py) `export_geometry` now writes both the intermediate QGIS surfaces multiblock and the terrain-conforming geometry export when `model_3d.geometry` is present in the config.
- Unstaged: [hlavo/deep_model/build_modflow_grid.py](/home/hlavo/workspace/hlavo/deep_model/build_modflow_grid.py) now writes [surfaces.vtm](/home/hlavo/workspace/runs/composed_test/workdir/model_with_mine/surfaces.vtm) alongside `grid_materials.npz` during model build by reusing `qgis_reader.write_vtk_surfaces(...)`.
- Unstaged: [hlavo/deep_model/grid_to_paraview.py](/home/hlavo/workspace/hlavo/deep_model/grid_to_paraview.py) now computes curved node Z only from active columns and exports active cells only, so the final geometry is an active-only `UnstructuredGrid` `.vtu` without the distorted inactive shell at the outer boundary.
- Unstaged: [runs/composed_test/run_export_geometry.sh](/home/hlavo/workspace/runs/composed_test/run_export_geometry.sh) now uses `runs/run_0.sh` and targets `grid_materials.vtu`.
- Untracked: [tests/test_main_export_geometry.py](/home/hlavo/workspace/tests/test_main_export_geometry.py) covers the revised CLI export and verifies the curved grid contents through `pyvista`.
- Relevant generated artifacts: [surfaces.vtm](/home/hlavo/workspace/runs/composed_test/workdir/model_with_mine/surfaces.vtm) and [grid_materials.vtu](/home/hlavo/workspace/runs/composed_test/workdir/model_with_mine/grid_materials.vtu) were written from the existing testcase geometry.

## Verified
- `python3 -m py_compile hlavo/main.py hlavo/deep_model/build_modflow_grid.py hlavo/deep_model/grid_to_paraview.py tests/test_main_export_geometry.py`
  result: compile checks passed.
- `cd tests && PYTEST_ADDOPTS="test_main_export_geometry.py" bash ./run`
  result: `1 passed in 2.73s`.
- `python3 -m hlavo.main export_geometry runs/composed_test/config.yaml -w runs/composed_test/workdir -o runs/composed_test/workdir/model_with_mine/grid_materials.vtu`
  result: wrote [surfaces.vtm](/home/hlavo/workspace/runs/composed_test/workdir/model_with_mine/surfaces.vtm) and [grid_materials.vtu](/home/hlavo/workspace/runs/composed_test/workdir/model_with_mine/grid_materials.vtu).
- `python` + `pyvista.read(...)` on both outputs
  result: `surfaces.vtm` is readable as `MultiBlock` with 20 blocks; `grid_materials.vtu` is readable as active-only `UnstructuredGrid` with `1242182` cells and `cell_data=['materials', 'active', 'vtkOriginalCellIds']`.

## Open items
- Only the focused export test was run through `tests/run`; no broader project test pass is claimed.
- [runs/composed_test/run_export_geometry.sh](/home/hlavo/workspace/runs/composed_test/run_export_geometry.sh) now follows the repo rule and uses `runs/run_0.sh`, but local verification in this session had to call `python3 -m hlavo.main ...` directly because `run_0.sh` failed here with `docker not found on PATH`.

`2026-04-25`: `7e8010` @ `main` by `Jan Brezina <jan.brezina@tul.cz>`

## Goal
Finalize the `zf` dataset/store inspection CLI, expose it as an installed console command, and move ingress well-data tests and helpers onto explicit local `STORE_URL` overrides instead of schema rewriting or remote-store access.

## Changes summary
- `HEAD` is now `7e8010`; relevant committed work in this thread is present in [pyproject.toml](/home/hlavo/workspace/pyproject.toml), [hlavo/tools/zf.py](/home/hlavo/workspace/hlavo/tools/zf.py), [hlavo/main.py](/home/hlavo/workspace/hlavo/main.py), [hlavo/tools/README.md](/home/hlavo/workspace/hlavo/tools/README.md), [hlavo/misc/aux_zarr_fuse.py](/home/hlavo/workspace/hlavo/misc/aux_zarr_fuse.py), [hlavo/ingress/well_data/well_data.py](/home/hlavo/workspace/hlavo/ingress/well_data/well_data.py), [hlavo/ingress/well_data/well_data_process.py](/home/hlavo/workspace/hlavo/ingress/well_data/well_data_process.py), and [tests/ingress/well_data/test_well_data.py](/home/hlavo/workspace/tests/ingress/well_data/test_well_data.py).
- The `zf` CLI is now available through packaging via `zf = "hlavo.tools.zf:main"` in `pyproject.toml`.
- [hlavo/tools/zf.py](/home/hlavo/workspace/hlavo/tools/zf.py) now uses `zarr_fuse.open_store(...)` only, matches a single full-path glob like `profiles.zarr/Uhelna/profiles*`, streams matched nodes via generator traversal, supports `-p` / `--print-dataset`, and reports per-store open errors without aborting the whole run.
- [hlavo/misc/aux_zarr_fuse.py](/home/hlavo/workspace/hlavo/misc/aux_zarr_fuse.py) now defaults shared dotenv loading to repo-root `.secrets_env`.
- [hlavo/ingress/well_data/well_data.py](/home/hlavo/workspace/hlavo/ingress/well_data/well_data.py) now accepts `STORE_URL` passthrough kwargs in `_remove_zarr_store()`, `_open_zarr_schema()`, `read_draw()`, and `read_sections_water_levels()`, so callers can operate on local zarr stores directly through `zarr_fuse` kwargs.
- [hlavo/ingress/well_data/well_data_process.py](/home/hlavo/workspace/hlavo/ingress/well_data/well_data_process.py) now imports plotting explicitly from `well_data_plot` instead of incorrectly calling `pdf_plot_all` through the `well_data` implementation module.
- [tests/ingress/well_data/test_well_data.py](/home/hlavo/workspace/tests/ingress/well_data/test_well_data.py) now uses temporary local `STORE_URL` paths, does not monkeypatch schema helpers, and normalizes `read_df()` results to pandas before pandas-specific assertions.
- Untracked but relevant: [tests/test_main_dataset.py](/home/hlavo/workspace/tests/test_main_dataset.py) is present in the working tree and covers the `zf` CLI against local test storages; it is not committed yet.

## Verified
- `python -m py_compile hlavo/tools/zf.py hlavo/main.py tests/test_main_dataset.py`
- `cd tests && PATH=/home/hlavo/workspace/dev/venv-docker/bin:$PATH PYTEST_ADDOPTS="test_main_dataset.py" bash ./run`
  result: `3 passed`
- `python -m hlavo.tools.zf -p 'profiles.zarr/Uhelna/profiles'`
  confirmed `-p` prints the xarray dataset repr for a matched node.
- `python -m py_compile hlavo/ingress/well_data/well_data.py hlavo/ingress/well_data/well_data_process.py tests/ingress/well_data/test_well_data.py`
- `cd tests && PATH=/home/hlavo/workspace/dev/venv-docker/bin:$PATH PYTEST_ADDOPTS="ingress/well_data/test_well_data.py" bash ./run`
  latest observed log state after the local `STORE_URL` and dataframe-type fixes: `tests/pytest.log` stayed at `..`; the previous `AttributeError: 'DataFrame' object has no attribute 'empty'` failure is fixed, but the final heavy water-level test did not complete within the waits used in this thread, so no full pass is claimed.
- `python -m py_compile hlavo/ingress/well_data/well_data_process.py`
  confirmed the `pdf_plot_all` import fix is syntactically valid.

## Open items
- `tests/ingress/well_data/test_well_data.py::test_borehole_water_level` remains slow/heavy in this environment; the local-store path and dataframe-type failure are fixed, but the thread did not wait for a full green completion.
- `zf` still emits the existing `hlavo_surface_schema.yaml` warning about `date_time` being defined in both `VARS` and `COORDS` when that schema is deserialized.
- [tests/test_main_dataset.py](/home/hlavo/workspace/tests/test_main_dataset.py) is still untracked.

`2026-04-24`: `d663eee` @ `main` by `Jan Brezina <jan.brezina@tul.cz>`

## Goal
Exercise the composed runtime through real Dask queues using config-selected mocks only, and leave `setup_models()` testable without monkeypatching internal runtime objects.

## Changes summary
- `HEAD` is now `d663eee` (`Test full mock model_composed.`).
- Committed: added [tests/composed/test_composed.py](/home/hlavo/workspace/tests/composed/test_composed.py) and [tests/composed/test_composed_config.yaml](/home/hlavo/workspace/tests/composed/test_composed_config.yaml).
- The composed test now calls [hlavo/composed/model_composed.py](/home/hlavo/workspace/hlavo/composed/model_composed.py) `setup_models()` directly, uses a real `LocalCluster` / `Client` and real Dask `Queue`s, and relies on config-selected mocks only (`KalmanMock` and `Model3DBackendMock`) rather than monkeypatching `Model3DConfig`, `Model3D`, or the 1D worker entrypoint.
- Relevant tracked files are currently clean; the worktree still contains many unrelated untracked files outside this task.

## Verified
- `cd tests && PATH=/home/hlavo/workspace/dev/venv-docker/bin:$PATH PYTEST_ADDOPTS="composed/test_composed.py" bash ./run`
  result: `1 passed in 2.50s`
- `git log -1 --stat --summary --format=fuller`
  confirmed `d663eee` adds only the two composed test files.

## Open items
- The test covers real Dask queue orchestration with config-selected mocks, but it does not exercise the real 3D backend or a real one-step Kalman coupling API.
- The repository remains dirty because of unrelated untracked files; none of them were normalized here.

`2026-04-24`: `82c5c79` @ `main` by `Codex`

## Goal
Split the composed runtime into dedicated modules, remove direct 1D/3D model class selection from testcase configs, simplify `Model1D`, and verify the `runs/composed_3D_only` simulate path through `runs/run_0.sh`.

## Changes summary
- Staged, not committed: added [hlavo/composed/model_1d.py](/home/hlavo/workspace/hlavo/composed/model_1d.py), [hlavo/composed/model_3d.py](/home/hlavo/workspace/hlavo/composed/model_3d.py), and [hlavo/composed/model_composed.py](/home/hlavo/workspace/hlavo/composed/model_composed.py); [hlavo/composed/composed_model_mock.py](/home/hlavo/workspace/hlavo/composed/composed_model_mock.py) has been removed, and [hlavo/main.py](/home/hlavo/workspace/hlavo/main.py), [hlavo/composed/__init__.py](/home/hlavo/workspace/hlavo/composed/__init__.py), and [hlavo/composed/run_composed.sh](/home/hlavo/workspace/hlavo/composed/run_composed.sh) now point to the split modules.
- Staged, not committed: [hlavo/composed/model_1d.py](/home/hlavo/workspace/hlavo/composed/model_1d.py) no longer carries `Model1DMock`; `Model1D` now only handles queue plumbing and Kalman selection, resolves `model_1d.kalman_class_name` via `hlavo.misc.class_resolve.resolve_named_class()`, and implements a local `KalmanMock` with a deterministic single-step fixed-velocity API.
- Staged, not committed: [hlavo/composed/model_3d.py](/home/hlavo/workspace/hlavo/composed/model_3d.py) now resolves the backend class from `backend_class_name`, and includes a minimal local `Model3DBackendMock`.
- Staged, not committed: [hlavo/deep_model/model_3d_cfg.py](/home/hlavo/workspace/hlavo/deep_model/model_3d_cfg.py) and [hlavo/deep_model/coupled_runtime.py](/home/hlavo/workspace/hlavo/deep_model/coupled_runtime.py) use `backend_class_name` with compatibility fallback from legacy `class_name`.
- Staged, not committed: [hlavo/kalman/__init__.py](/home/hlavo/workspace/hlavo/kalman/__init__.py) now exports `Kalman`, `KalmanFilter`, `KalmanFilterMock`, and `KalmanMock` names for resolver lookup.
- Staged, not committed: [runs/composed_3D_only/config.yaml](/home/hlavo/workspace/runs/composed_3D_only/config.yaml) no longer contains `model_1d.class_name` or `model_3d.common.class_name`; it now uses `model_1d.kalman_class_name: "KalmanMock"` and `model_1d.mock_velocity: 3.0e-4`.

## Verified
- `python -m py_compile hlavo/main.py hlavo/composed/__init__.py hlavo/composed/model_1d.py hlavo/composed/model_3d.py hlavo/composed/model_composed.py hlavo/kalman/__init__.py hlavo/deep_model/model_3d_cfg.py hlavo/deep_model/coupled_runtime.py`
  compile checks passed.
- `bash runs/run_0.sh simulate runs/composed_3D_only/config.yaml -w runs/composed_3D_only`
  first failed at import time because `hlavo.composed.composed_model_mock` had been removed before entrypoints were rewired.
- `bash runs/run_0.sh simulate runs/composed_3D_only/config.yaml -w runs/composed_3D_only`
  with the compatibility shim temporarily restored, the split runtime completed to `t=15.0`.
- `bash runs/run_0.sh simulate runs/composed_3D_only/config.yaml -w runs/composed_3D_only`
  with `KalmanMock` and `mock_velocity: 0.0`, MODFLOW failed on the first step with `Simulation convergence failure` and exit code `1`.
- `bash runs/run_0.sh simulate runs/composed_3D_only/config.yaml -w runs/composed_3D_only`
  with `KalmanMock` and `mock_velocity: 3.0e-4`, the testcase completed to `t=15.0`; final 1D worker results were `1D model 0 done`, `1D model 1 done`, and `1D model 2 done`.
- `bash runs/run_0.sh simulate runs/composed_3D_only/config.yaml -w runs/composed_3D_only`
  rerun after removing both `model_1d.class_name` and `model_3d.common.class_name` from the testcase config also completed to `t=15.0`.

## Open items
- If `model_1d.kalman_class_name` is set to `Kalman` / `KalmanFilter`, `Model1D.step()` currently falls back to pressure-head passthrough because a real one-step Kalman coupling API is not wired yet.
- The 3D testcase still logs sanitization of many invalid heads in [hlavo/deep_model/coupled_runtime.py](/home/hlavo/workspace/hlavo/deep_model/coupled_runtime.py) (`759607` cells each step); this was observed but not debugged here.

`2026-04-21`: `347e41a` @ `Ot_modflow` by `Jan Brezina <jan.brezina@tul.cz>`

## Goal
Simplify config handling and composed/deep-model entrypoints, and align [hlavo/README.md](/home/hlavo/workspace/hlavo/README.md) with the current top-level CLI and workflow state.

## Changes summary
- `HEAD` is now `347e41a` (`Simplify config and compose`). Since the previous recorded status baseline `757aa51`, the branch also includes commit `085de9f` (`Combined config.yaml`).
- Committed work simplifies config handling and the composed runtime across [hlavo/main.py](/home/hlavo/workspace/hlavo/main.py), [hlavo/composed/composed_model_mock.py](/home/hlavo/workspace/hlavo/composed/composed_model_mock.py), [hlavo/deep_model/build_modflow_grid.py](/home/hlavo/workspace/hlavo/deep_model/build_modflow_grid.py), [hlavo/deep_model/add_material_parameters.py](/home/hlavo/workspace/hlavo/deep_model/add_material_parameters.py), [hlavo/deep_model/run_model.py](/home/hlavo/workspace/hlavo/deep_model/run_model.py), [hlavo/deep_model/qgis_reader.py](/home/hlavo/workspace/hlavo/deep_model/qgis_reader.py), [hlavo/deep_model/model_3d_cfg.py](/home/hlavo/workspace/hlavo/deep_model/model_3d_cfg.py), [hlavo/misc/config.py](/home/hlavo/workspace/hlavo/misc/config.py), [hlavo/misc/class_resolve.py](/home/hlavo/workspace/hlavo/misc/class_resolve.py), and [runs/composed_3D_only/config.yaml](/home/hlavo/workspace/runs/composed_3D_only/config.yaml).
- [hlavo/README.md](/home/hlavo/workspace/hlavo/README.md) is committed in `347e41a` and now documents the current `build_model` / `simulate` top-level subcommands, their call paths, the deep-model artifact names, and the current composed coupling implementation.
- Relevant tracked files are currently clean, but the worktree still contains many unrelated untracked files and generated artifacts; no new staged or unstaged tracked changes were present when this status was updated.

## Verified
- `git log --oneline --decorate --no-merges 757aa51..HEAD`
  observed committed range: `085de9f Combined config.yaml`, `347e41a Simplify config and compose`
- `git show --stat --summary --format=fuller HEAD`
  confirmed `HEAD` metadata and the committed file set for `347e41a`
- `git log -1 --stat -- hlavo/README.md`
  confirmed the current [hlavo/README.md](/home/hlavo/workspace/hlavo/README.md) rewrite is part of `347e41a`
- `git status --short -- hlavo/README.md STATUS.md`
  confirmed no tracked modifications to those files at the time of this update

## Open items
- This status refresh did not rerun runtime or test commands; it only reconciled the handoff record against Git history and the current worktree.
- The repository remains dirty because of many untracked files outside this status task; they were not reviewed or normalized here.

`2026-04-12`: `757aa51` @ `Ot_modflow` by `Jan Brezina <jan.brezina@tul.cz>`

## Goal
Finish the composed 3D-only runtime/config cleanup, centralize class resolution, and simplify the CLI/build entrypoint path.

## Changes summary
- `HEAD` is now `757aa51` (`Simplify main.py`). Since the previous status baseline `8dd6469`, committed work simplified [hlavo/composed/composed_model_mock.py](/home/hlavo/workspace/hlavo/composed/composed_model_mock.py), [hlavo/composed/__init__.py](/home/hlavo/workspace/hlavo/composed/__init__.py), [hlavo/kalman/kalman.py](/home/hlavo/workspace/hlavo/kalman/kalman.py), [hlavo/main.py](/home/hlavo/workspace/hlavo/main.py), [hlavo/deep_model/build_modflow_grid.py](/home/hlavo/workspace/hlavo/deep_model/build_modflow_grid.py), [runs/run_0.sh](/home/hlavo/workspace/runs/run_0.sh), [runs/composed_3D_only/config.yaml](/home/hlavo/workspace/runs/composed_3D_only/config.yaml), and [pyproject.toml](/home/hlavo/workspace/pyproject.toml).
- The composed runtime now uses config-driven class selection via a shared resolver, keeps `setup_models()` focused on orchestration, resolves 3D end time in `Model3D`, and uses fixed `model_with_mine` / `model_with_mine_work` testcase subdirs while keeping `model_3d.name` in config as the MODFLOW stem.
- `main.py` no longer writes an intermediate translated YAML for `build_model`; the build path now passes an in-memory translated config into [hlavo/deep_model/build_modflow_grid.py](/home/hlavo/workspace/hlavo/deep_model/build_modflow_grid.py).
- `pyproject.toml` now defines the `hlavo` console script, and `runs/run_0.sh` uses `python3 -m hlavo.main`.
- Uncommitted but relevant: [hlavo/misc/class_resolve.py](/home/hlavo/workspace/hlavo/misc/class_resolve.py) and [hlavo/misc/__init__.py](/home/hlavo/workspace/hlavo/misc/__init__.py) are still untracked in the working tree.

## Verified
- `python3 -m py_compile hlavo/main.py hlavo/deep_model/build_modflow_grid.py`
- `python3 -m py_compile hlavo/composed/composed_model_mock.py`
- `bash runs/run_0.sh --help`

## Open items
- The latest turn did not rerun the full `simulate` path after the final `pyproject.toml` / `run_0.sh` entrypoint refactor; only CLI/help and compile checks were re-verified after that step.
- `runs/composed_3D_only/config.yaml` still carries `measurements_config.measurements_file` for `Model1DMock`; thread note says this should likely become optional for the mock path.

`2026-04-12`: `8dd6469` @ `Ot_modflow` by `Jan Brezina <jan.brezina@tul.cz>`

## Goal
Make `runs/composed_3D_only` simulation runnable through `runs/run_0.sh` and document the `AGENT:` comment handling rule.

## Changes summary
- `HEAD` commit `8dd6469` (`Safer mf6 lookup adn inital pressure head treatment.`) updates [hlavo/composed/composed_model_mock.py](/home/hlavo/workspace/hlavo/composed/composed_model_mock.py) so startup can read initial heads from `uhelna.ic` when `uhelna.hds` does not exist yet.
- Staged, not committed: [runs/composed_3D_only/config.yaml](/home/hlavo/workspace/runs/composed_3D_only/config.yaml) now points to testcase-local model folders `model_with_mine` and `model_with_mine_work` while keeping the `AGENT:` comments intact.
- Staged, not committed: [AGENTS.md](/home/hlavo/workspace/AGENTS.md) now states that `AGENT:` comments are active developer instructions and must not be removed, rewritten, or moved unless implemented in the same change.
- Unstaged: [runs/run_0.sh](/home/hlavo/workspace/runs/run_0.sh) now uses `dev/venv-docker/bin/python`, resolves its real path, and prepends that interpreter directory to `PATH` so `mf6` is found without Python-side guessing.
- Unrelated dirty file still present: [dev/hlavo](/home/hlavo/workspace/dev/hlavo).

## Verified
- Ran `bash runs/run_0.sh simulate runs/composed_3D_only/config.yaml -w runs/composed_3D_only`.
- The run completed to `t=15.0` and produced `runs/composed_3D_only/model_with_mine_work/uhelna.hds`.
- Final 1D states reported by the run: `926.3612461459841`, `966.1570124097129`, `803.4881194643854`.

## Open items
- Measurement CSV resolution is still wrong for this testcase: the run looks for `runs/composed_3D_only/runs/column/...`, so Kalman setup is skipped.
- Working tree is not clean; the status above separates committed, staged, and unstaged changes only for files relevant to this thread.
