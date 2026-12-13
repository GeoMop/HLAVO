"""The 1D sites as seen by the 3D model: their positions and the depth of the 1D model bottom."""
from __future__ import annotations

import attrs
import numpy as np


@attrs.define(frozen=True, eq=False)
class Sites1D:
    """1D sites coupled to the 3D model, read from the `model_1d` config section.

    site_ids:     site_id of every 1D model, in the order of `model_1d.site_ids`.
    lonlat:       (n_sites, 2) float, WGS84 (longitude, latitude) [deg] of every site,
                  from `model_1d.sites[i].longitude` / `.latitude`.
    bottom_depth: depth [m] of the 1D model bottom below the 3D model top (`model_1d.bottom_depth`),
                  the same for all sites. The 3D model gives the 1D models the pressure head at
                  this depth (decision D1 in MILESTONES.md).
    """
    site_ids: tuple[int, ...]
    lonlat: np.ndarray
    bottom_depth: float

    def __attrs_post_init__(self) -> None:
        assert self.lonlat.shape == (len(self.site_ids), 2), (
            f"lonlat shape {self.lonlat.shape} != ({len(self.site_ids)}, 2)"
        )
        assert self.bottom_depth >= 0.0, f"model_1d.bottom_depth must be >= 0, got {self.bottom_depth}"

    @classmethod
    def from_config(cls, model_1d_cfg: dict) -> "Sites1D":
        site_ids = tuple(int(site_id) for site_id in model_1d_cfg["site_ids"])
        assert "sites" in model_1d_cfg, "model_1d.sites (longitude, latitude of every site) is required by the 3D model"
        sites = model_1d_cfg["sites"]
        assert len(sites) == len(site_ids), (
            f"model_1d.sites has {len(sites)} entries, model_1d.site_ids {len(site_ids)}"
        )
        assert "bottom_depth" in model_1d_cfg, "model_1d.bottom_depth [m] is required by the 3D model"
        return cls(
            site_ids=site_ids,
            lonlat=np.array([[float(s["longitude"]), float(s["latitude"])] for s in sites]),
            bottom_depth=float(model_1d_cfg["bottom_depth"]),
        )
