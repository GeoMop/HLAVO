"""MODFLOW 6 groundwater-flow model of the deep zone from the geometry and the materials.

`build_gwf` is the model builder of `Model3DAPI` for the real (GIS based) model, configured by::

    model_3d:
      common:
        model_builder: "hlavo.deep_model.simulation_build:build_gwf"
        model_builder_config:
          simulation:
            drain_conductance: 1.0      # [m^2/day] conductance of the top drains
            initial_head_offset: -1.0   # [m] starting head relative to the model top
          materials: {...}              # see hlavo/deep_model/materials.py

It reads the geometry written by `hlavo build_model` (`<workdir>/geometry/geometry.nc`, see
hlavo/deep_model/geometry.py) and adds to the simulation (which already holds TDIS):

- DIS:  the structured grid with terrain-following layers; IDOMAIN = 1 for the cells inside
        the model (`Geometry.active`), 0 elsewhere. The origin is the local south-west corner.
- NPF:  hydraulic conductivity K, K33 per cell from its unit; the top layer is convertible
        (unconfined), the layers below are confined, as in the former deep model.
- STO:  specific storage and specific yield per cell, transient.
- IC:   starting head = model top + `initial_head_offset` in every cell.
- RCHA: array-based recharge, zero here; `Model3DAPI` writes the 1D recharge every step.
- DRN:  a drain on every active top cell at the model top elevation (seepage to the surface).
- OC:   heads and budget of the last time step saved to `gwf.hds`, `gwf.cbc`.
The lateral sides and the bottom are no-flow (MF6 default).

Each active column belongs to the nearest 1D site (`GwfSetup.cell_owner`); inactive columns to
`NO_SITE`. Every site must lie in an active column.

Units: the material config is in SI (conductivity m/s); MF6 runs in meters and days.
"""
from __future__ import annotations

import logging

import attrs
import flopy
import numpy as np

from hlavo.composed.common_data import ComposedData
from hlavo.composed.model_3d_api import NO_SITE, SECONDS_PER_DAY, GwfSetup
from hlavo.composed.sites_1d import Sites1D
from hlavo.deep_model.geometry import GEOMETRY_DIRNAME, Geometry
from hlavo.deep_model.materials import cell_values, materials_from_config

LOG = logging.getLogger(__name__)

MODEL_NAME = "gwf"
RECHARGE_PACKAGE = "rcha"
# Value written to the cells outside the model (IDOMAIN = 0): MF6 needs finite numbers there,
# but never uses them.
UNUSED = 1.0


@attrs.define(frozen=True)
class SimulationConfig:
    """Boundary conditions and the initial state, `model_builder_config.simulation`.

    drain_conductance:   [m^2/day] conductance of the drain on every active top cell.
    initial_head_offset: [m] starting head relative to the model top (negative = below).
    """
    drain_conductance: float
    initial_head_offset: float

    @classmethod
    def from_config(cls, raw: dict) -> "SimulationConfig":
        missing = sorted({"drain_conductance", "initial_head_offset"} - set(raw))
        assert not missing, f"model_builder_config.simulation: missing keys {missing}"
        unknown = sorted(set(raw) - {"drain_conductance", "initial_head_offset"})
        assert not unknown, f"model_builder_config.simulation: unknown keys {unknown}"
        config = cls(drain_conductance=float(raw["drain_conductance"]),
                     initial_head_offset=float(raw["initial_head_offset"]))
        assert config.drain_conductance > 0.0, "drain_conductance must be > 0"
        return config


def site_columns_owner(geometry: Geometry, sites: Sites1D) -> np.ndarray:
    """(nrow, ncol) int: site_id of the nearest 1D site for active columns, `NO_SITE` elsewhere."""
    site_xy = geometry.lonlat_to_local(sites.lonlat)  # (n_sites, 2)
    xc, yc = np.meshgrid(geometry.x_centers, geometry.y_centers)  # (nrow, ncol)
    dist2 = (xc[..., None] - site_xy[:, 0]) ** 2 + (yc[..., None] - site_xy[:, 1]) ** 2
    nearest = np.asarray(sites.site_ids)[np.argmin(dist2, axis=-1)]
    active_columns = geometry.active.any(axis=0)
    # The column of every site must be active (input check of the site positions).
    dx, dy = geometry.step[:2]
    col = np.floor((site_xy[:, 0] - geometry.xy_min[0]) / dx).astype(int)
    row = geometry.shape[1] - 1 - np.floor((site_xy[:, 1] - geometry.xy_min[1]) / dy).astype(int)
    nrow, ncol = geometry.shape[1:]
    inside = (0 <= row) & (row < nrow) & (0 <= col) & (col < ncol)
    outside = [s for s, ok in zip(sites.site_ids, inside) if not ok]
    assert not outside, f"1D sites outside the model grid: {outside}, local XY {site_xy[~inside].tolist()}"
    inactive = [s for s, r, c in zip(sites.site_ids, row, col) if not active_columns[r, c]]
    assert not inactive, f"1D sites in inactive model columns: {inactive}"
    return np.where(active_columns, nearest, NO_SITE)


def build_gwf(sim: flopy.mf6.MFSimulation, sites: Sites1D, config: dict, composed: ComposedData) -> GwfSetup:
    """Model builder for `Model3DAPI`: the GWF model of the geometry in `<workdir>/geometry`."""
    geometry = Geometry.load(composed.workdir / GEOMETRY_DIRNAME)
    assert "materials" in config and "simulation" in config, (
        "model_builder_config needs the sections 'materials' and 'simulation'"
    )
    materials = materials_from_config(config["materials"], geometry.material_names)
    sim_cfg = SimulationConfig.from_config(config["simulation"])
    nlay, nrow, ncol = geometry.shape
    active = geometry.active
    # D3 (MILESTONES.md): recharge and drains act on the top cell of a column; layers follow the
    # relief, so every active column must have an active top cell.
    assert np.array_equal(active[0], active.any(axis=0)), "Active columns with an inactive top cell"

    gwf = flopy.mf6.ModflowGwf(sim, modelname=MODEL_NAME, save_flows=True)
    # DIS: structured grid; delr = column width (x), delc = row height (y).
    flopy.mf6.ModflowGwfdis(
        gwf, length_units="METERS", nlay=nlay, nrow=nrow, ncol=ncol,
        delr=float(geometry.step[0]), delc=float(geometry.step[1]),
        xorigin=float(geometry.xy_min[0]), yorigin=float(geometry.xy_min[1]),
        top=geometry.top, botm=geometry.botm, idomain=active.astype(int),
    )

    def per_cell(param: str, scale: float = 1.0) -> np.ndarray:
        return np.where(active, cell_values(materials, param, geometry.material) * scale, UNUSED)

    convertible = np.zeros(nlay, dtype=int)
    convertible[0] = 1
    # NPF: K, K33 [m/day] from m/s.
    flopy.mf6.ModflowGwfnpf(
        gwf, icelltype=convertible,
        k=per_cell("horizontal_conductivity", SECONDS_PER_DAY),
        k33=per_cell("vertical_conductivity", SECONDS_PER_DAY),
    )
    # STO: SS [1/m], SY [-]; transient in the single stress period.
    flopy.mf6.ModflowGwfsto(
        gwf, iconvert=convertible, ss=per_cell("specific_storage"), sy=per_cell("specific_yield"),
        transient={0: True},
    )
    # IC: starting head [m].
    strt = np.broadcast_to(geometry.top + sim_cfg.initial_head_offset, geometry.shape)
    flopy.mf6.ModflowGwfic(gwf, strt=np.array(strt))
    # RCHA: recharge [m/day] per column, set by Model3DAPI every step.
    flopy.mf6.ModflowGwfrcha(gwf, pname=RECHARGE_PACKAGE, recharge=0.0)
    # DRN: (cell, elevation [m], conductance [m^2/day]) on every active top cell.
    rows, cols = np.nonzero(active[0])
    drains = [[(0, int(r), int(c)), float(geometry.top[r, c]), sim_cfg.drain_conductance]
              for r, c in zip(rows, cols)]
    flopy.mf6.ModflowGwfdrn(gwf, stress_period_data={0: drains})
    # OC: heads and budget of the last step.
    flopy.mf6.ModflowGwfoc(
        gwf, head_filerecord=f"{MODEL_NAME}.hds", budget_filerecord=f"{MODEL_NAME}.cbc",
        saverecord=[("HEAD", "LAST"), ("BUDGET", "LAST")],
    )

    cell_owner = site_columns_owner(geometry, sites)
    LOG.info("GWF model: shape %s, %d active cells, %d drains, %d units; columns per site %s",
             geometry.shape, int(active.sum()), len(drains), len(geometry.material_names),
             {s: int((cell_owner == s).sum()) for s in sites.site_ids})
    return GwfSetup(gwf=gwf, recharge_package=RECHARGE_PACKAGE, cell_owner=cell_owner)
