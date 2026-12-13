"""Milestone 5: Model3DAPI with the deep-model builder (geometry + materials -> MF6).

A small synthetic `Geometry` (no GIS data, runs on CI) is saved to `<workdir>/geometry` as
`hlavo build_model` would do; `hlavo.deep_model.simulation_build:build_gwf` builds the MF6 model
from it and the coupled loop runs with two constant-weather 1D sites.
"""
from __future__ import annotations

import json
from pathlib import Path

import flopy
import numpy as np
import yaml

from hlavo.composed import model_composed
from hlavo.deep_model.geometry import GEOMETRY_DIRNAME, Geometry
from hlavo.deep_model.materials import PARAMETERS
from hlavo.deep_model.simulation_build import MODEL_NAME

N_DAYS = 5
RECHARGE = {0: 0.01, 1: 0.0}  # m/day from the constant 1D models
BOTTOM_DEPTH = 2.0  # m
HEAD_OFFSET = -1.0  # m, starting head below the model top
JTSK_ORIGIN = np.array([-700000.0, -961000.0])
XY_MIN = np.array([0.0, 0.0])
STEP = np.array([100.0, 100.0, 5.0])


def _geometry() -> Geometry:
    """4 x 6 columns; units bottom-up: "A" (base 0 m), lens "L" (10..20 m), relief 40 m.
    Column (3, 5) lies outside the boundary."""
    nrow, ncol = 4, 6
    surfaces = np.stack([
        np.zeros((nrow, ncol)),
        np.full((nrow, ncol), 10.0),
        np.full((nrow, ncol), 20.0),
        np.full((nrow, ncol), 40.0),
    ])
    active = np.ones((nrow, ncol), dtype=bool)
    active[3, 5] = False
    w, h = ncol * STEP[0], nrow * STEP[1]
    ring = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h], [0.0, 0.0]])
    return Geometry.from_surfaces(
        jtsk_origin=JTSK_ORIGIN, xy_min=XY_MIN, step=STEP, boundary=ring,
        active_columns=active, surfaces=surfaces, surface_names=("A", "L_base", "L_top", "relief"),
    )


def _write_config(tmp_path: Path, geometry: Geometry) -> Path:
    # Site 0 in the west, site 1 in the east half of the grid.
    site_xy = np.array([[50.0, 250.0], [550.0, 150.0]])
    lonlat = geometry.local_to_lonlat(site_xy)
    materials = {"all": {param: 1.0e-5 for param in PARAMETERS}}
    materials["all"].update(specific_yield=[0.05, 0.1, 0.2], porosity=0.3, vG_alpha=1.0, vG_n=2.0)
    materials["L"] = {"horizontal_conductivity": 1.0e-7, "vertical_conductivity": 1.0e-7}
    config = {
        "seed": 123456,
        "start_datetime": "2025-03-01T00:00:00",
        "end_datetime": f"2025-03-{1 + N_DAYS:02d}T00:00:00",
        "model_3d": {
            "backend_class_name": "Model3DAPI",
            "common": {
                "name": "uhelna",
                "time_step_hours": 24.0,
                "ims": {"complexity": "MODERATE"},
                "model_builder": "hlavo.deep_model.simulation_build:build_gwf",
                "model_builder_config": {
                    "simulation": {"drain_conductance": 100.0, "initial_head_offset": HEAD_OFFSET},
                    "materials": materials,
                },
                "writer": {"class_name": "FilePredictionWriter"},
            },
        },
        "model_1d": {
            "model_1d_class_name": "Model1DConstantWeather",
            "site_ids": [0, 1],
            "bottom_depth": BOTTOM_DEPTH,
            "sites": [
                {"longitude": float(lon), "latitude": float(lat), "velocity": RECHARGE[i]}
                for i, (lon, lat) in enumerate(lonlat)
            ],
        },
    }
    config_path = tmp_path / "model_3d_gis_config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path


def test_model_3d_api_with_geometry_and_materials(tmp_path, dask_client):
    work_dir = tmp_path / "workdir"
    geometry = _geometry()
    geometry.save(work_dir / GEOMETRY_DIRNAME)
    config_path = _write_config(tmp_path, geometry)

    final_time = model_composed.setup_models(work_dir=work_dir, config_path=config_path, client=dask_client)
    assert final_time == np.datetime64(f"2025-03-{1 + N_DAYS:02d}T00:00:00")

    # MF6 input: IDOMAIN from the geometry, K per unit in m/day (lens L less permeable).
    sim = flopy.mf6.MFSimulation.load(sim_ws=str(work_dir / "model_3d"), verbosity_level=0, load_only=["dis", "npf"])
    gwf = sim.get_model(MODEL_NAME)
    np.testing.assert_array_equal(gwf.dis.idomain.array, geometry.active.astype(int))
    k = gwf.npf.k.array
    lens = geometry.material == geometry.material_names.index("L")
    np.testing.assert_allclose(k[lens], 1.0e-7 * 86400.0)
    np.testing.assert_allclose(k[geometry.active & ~lens], 1.0e-5 * 86400.0)

    rows = [json.loads(line) for line in (work_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    site_rows = [row for row in rows if row["node"] == "site_prediction"]
    assert len(site_rows) == N_DAYS * 2
    heads = {s: np.array([r["pressure_head"] for r in site_rows if r["site_id"] == s]) for s in (0, 1)}
    initial = HEAD_OFFSET + BOTTOM_DEPTH  # water table 1 m below the top, 1D bottom 2 m below the top
    assert np.all(np.isfinite(heads[0])) and np.all(np.isfinite(heads[1]))
    # The recharged west site rises above the start; the east site gets less water and stays lower.
    assert heads[0][-1] > initial, heads[0]
    assert np.all(heads[1] < heads[0]), (heads[0], heads[1])
    assert np.all(heads[0] < BOTTOM_DEPTH), heads[0]  # drains keep the water table below the top
