"""Material parameters from the config (hlavo/deep_model/materials.py)."""
import numpy as np
import pytest

from hlavo.deep_model.materials import BOUNDS, PARAMETERS, cell_values, materials_from_config

UNITS = ("A", "L", "relief")


def _config() -> dict:
    defaults = {param: 1.0 for param in PARAMETERS}
    defaults["horizontal_conductivity"] = [1.0e-7, 1.0e-6, 1.0e-5]
    return {"all": defaults, "L": {"horizontal_conductivity": 1.0e-4, "specific_yield": [0.1, 0.2, 0.3]}}


def test_defaults_and_overrides():
    ds = materials_from_config(_config(), UNITS)
    assert list(ds["material"].values) == list(UNITS)
    assert list(ds["bound"].values) == list(BOUNDS)
    assert set(ds.data_vars) == set(PARAMETERS)
    kh = ds["horizontal_conductivity"]
    np.testing.assert_allclose(kh.sel(material="A").values, [1.0e-7, 1.0e-6, 1.0e-5])
    np.testing.assert_allclose(kh.sel(material="L").values, [1.0e-4] * 3)
    np.testing.assert_allclose(ds["specific_yield"].sel(material="L").values, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(ds["specific_yield"].sel(material="relief").values, [1.0] * 3)
    assert kh.attrs["units"] == "m/s"


def test_cell_values():
    ds = materials_from_config(_config(), UNITS)
    material = np.array([[1, 0], [-1, 0]])
    values = cell_values(ds, "horizontal_conductivity", material)
    np.testing.assert_allclose(values, [[1.0e-4, 1.0e-6], [np.nan, 1.0e-6]])


@pytest.mark.parametrize("change, message", [
    (lambda c: c.pop("all"), "all"),
    (lambda c: c["all"].pop("porosity"), "missing parameters"),
    (lambda c: c.update(sand={"porosity": 0.3}), "not in the geometry units"),
    (lambda c: c["L"].update(k=1.0), "unknown parameters"),
    (lambda c: c["L"].update(porosity=[0.3, 0.2, 0.4]), "lo <= init <= hi"),
])
def test_invalid_config(change, message):
    config = _config()
    change(config)
    with pytest.raises(AssertionError, match=message):
        materials_from_config(config, UNITS)
