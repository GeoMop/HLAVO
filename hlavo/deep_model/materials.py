"""Material properties of the geologic units of the deep (3D) model.

The config section `model_3d.materials` gives the physical parameters of every geologic unit of
the `Geometry` (`Geometry.material_names`)::

    materials:
      all:                              # defaults of every parameter, all keys required
        horizontal_conductivity: 1.0e-6         # fixed value: lo = init = hi
        specific_yield: [0.05, 0.1, 0.2]        # [lo, init, hi]: calibration bounds
        ...
      Q_base:                           # a unit name: overrides the defaults for that unit
        horizontal_conductivity: [1.0e-6, 1.0e-5, 1.0e-4]

`materials_from_config` turns it into an xarray Dataset: coordinate `material` (unit names, in the
order of `Geometry.material_names`, so the `Geometry.material` index selects the row), coordinate
`bound` = ("lo", "init", "hi"), one variable per parameter with dims (material, bound). The model
uses the "init" values; "lo" and "hi" are the bounds for a future calibration.

Units are those of the config (SI, see `PARAMETERS`); the simulation build converts them for
MODFLOW (days, meters). The materials hold no boundary conditions and no time settings.
"""
from __future__ import annotations

import logging

import numpy as np
import xarray as xr

LOG = logging.getLogger(__name__)

ALL = "all"
BOUNDS = ("lo", "init", "hi")
# Material parameters: name -> (unit, description). Every one is required in `materials.all`.
PARAMETERS = {
    "horizontal_conductivity": ("m/s", "horizontal saturated hydraulic conductivity (MF6 NPF K)"),
    "vertical_conductivity": ("m/s", "vertical saturated hydraulic conductivity (MF6 NPF K33)"),
    "specific_storage": ("1/m", "specific storage (MF6 STO SS)"),
    "specific_yield": ("-", "specific yield of convertible cells (MF6 STO SY)"),
    "porosity": ("-", "porosity; not used by MF6 GWF yet"),
    "vG_alpha": ("1/m", "van Genuchten alpha; not used by MF6 GWF yet"),
    "vG_n": ("-", "van Genuchten n; not used by MF6 GWF yet"),
}


def _bounds(value, where: str) -> tuple[float, float, float]:
    """Config value -> (lo, init, hi): a number is a fixed value, a list gives [lo, init, hi]."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value), float(value), float(value)
    assert isinstance(value, (list, tuple)) and len(value) == 3, (
        f"{where}: expected a number or [lo, init, hi], got {value!r}"
    )
    lo, init, hi = (float(v) for v in value)
    assert lo <= init <= hi, f"{where}: bounds must satisfy lo <= init <= hi, got {value!r}"
    return lo, init, hi


def materials_from_config(materials_cfg: dict, material_names: tuple[str, ...]) -> xr.Dataset:
    """Material parameters per unit and bound, see the module doc.

    materials_cfg:  the `model_3d.materials` config mapping.
    material_names: unit names of the geometry (`Geometry.material_names`), bottom-up.
    """
    assert isinstance(materials_cfg, dict), "model_3d.materials must be a mapping"
    assert ALL in materials_cfg, "model_3d.materials.all (default parameters) is required"
    unknown_units = sorted(set(materials_cfg) - {ALL} - set(material_names))
    assert not unknown_units, f"model_3d.materials: units {unknown_units} not in the geometry units {material_names}"
    defaults = materials_cfg[ALL]
    missing = sorted(set(PARAMETERS) - set(defaults))
    assert not missing, f"model_3d.materials.all: missing parameters {missing}"

    values = {param: np.empty((len(material_names), len(BOUNDS))) for param in PARAMETERS}
    for i, unit in enumerate(material_names):
        section = materials_cfg.get(unit, {})
        assert isinstance(section, dict), f"model_3d.materials.{unit} must be a mapping"
        unknown = sorted(set(section) - set(PARAMETERS))
        assert not unknown, f"model_3d.materials.{unit}: unknown parameters {unknown}"
        for param in PARAMETERS:
            source = unit if param in section else ALL
            value = section[param] if param in section else defaults[param]
            values[param][i] = _bounds(value, f"model_3d.materials.{source}.{param}")
    unknown = sorted(set(defaults) - set(PARAMETERS))
    assert not unknown, f"model_3d.materials.all: unknown parameters {unknown}"

    ds = xr.Dataset(
        data_vars={
            param: (("material", "bound"), values[param], {"units": unit, "description": doc})
            for param, (unit, doc) in PARAMETERS.items()
        },
        coords={"material": list(material_names), "bound": list(BOUNDS)},
        attrs={"description": "HLAVO deep model material parameters, see hlavo/deep_model/materials.py"},
    )
    overridden = sorted(set(materials_cfg) - {ALL})
    LOG.info("Materials: %d units, overrides for %s", len(material_names), overridden)
    return ds


def cell_values(materials: xr.Dataset, param: str, material: np.ndarray, bound: str = "init") -> np.ndarray:
    """Parameter value of every cell from its unit index.

    material: int array (any shape) of unit indices (`Geometry.material`), -1 = outside the model.
    Returns a float array of the same shape, NaN outside the model.
    """
    per_unit = materials[param].sel(bound=bound).values
    return np.where(material >= 0, per_unit[np.maximum(material, 0)], np.nan)
