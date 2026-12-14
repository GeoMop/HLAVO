import os
import numpy as np
import xarray as xr
import pytest
from pathlib import Path

from hlavo.composed.common_data import ComposedData
from hlavo.kalman.model_1d import Model1D
from hlavo.misc.aux_zarr_fuse import load_dotenv
from hlavo.misc.config import load_config

script_dir = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------



def _test_measurements_dataset():
    date_time = np.array(
        [
            "2025-03-06T00:00:00",
            "2025-03-06T02:00:00",
            "2025-03-18T00:00:00",
            "2025-03-18T01:00:00",
            "2025-04-16T03:00:00",
        ],
        dtype="datetime64[ns]",
    )
    site_id = np.array([1], dtype=np.int32)
    depth_level = np.arange(5, dtype=np.int32)
    moisture = np.full((date_time.size, site_id.size, depth_level.size), 0.2)

    return xr.Dataset(
        data_vars={
            "moisture": (("date_time", "site_id", "depth_level"), moisture),
            "longitude": (("date_time", "site_id"), np.full((date_time.size, site_id.size), 14.889853)),
            "latitude": (("date_time", "site_id"), np.full((date_time.size, site_id.size), 50.863565)),
        },
        coords={
            "date_time": date_time,
            "site_id": site_id,
            "depth_level": depth_level,
        },
    )


def _test_meteo_dataset():
    date_time = np.array(
        ["2025-03-06T00:00:00", "2025-03-06T01:00:00", "2025-03-06T02:00:00"],
        dtype="datetime64[ns]",
    )
    site_id = np.array([1], dtype=np.int32)
    shape = (date_time.size, site_id.size)

    return xr.Dataset(
        data_vars={
            "precipitation": (("date_time", "site_id"), np.zeros(shape)),
            "temperature": (("date_time", "site_id"), np.full(shape, 273.15)),
        },
        coords={
            "date_time": date_time,
            "site_id": site_id,
        },
    )


def build_model(schema_files: dict | None = None):
    """
    Shared factory usable by pytest fixtures AND __main__.

    schema_files: optional replacement of the config `model_1d.schema_files` (profiles, surface).
    The pytest fixture uses the local mock stores (tests/conftest.py), so the test runs without
    S3 credentials (CI). __main__ keeps the release S3 stores from the config.
    """
    load_dotenv()   # load zarr secrets
    cfg, cfg_path = load_config(script_dir / "composed_config.yaml")
    if schema_files is not None:
        cfg['model_1d']['schema_files'] = {key: str(path) for key, path in schema_files.items()}
    workdir = script_dir / "sandbox"

    parflow_dir = os.environ.get('PARFLOW_DIR', None)
    if parflow_dir is None:
        os.environ['PARFLOW_DIR'] = str(script_dir.parent.parent / "dev/parflow_install")
    composed = ComposedData.from_config(workdir, cfg, cfg_path)

    site_id = 1
    inputs = Model1D.load_inputs(composed, [site_id], cfg['model_1d'])
    model = Model1D.from_config(
        composed,
        site_id=site_id,
        config=cfg['model_1d'],
        inputs=inputs[site_id],
    )

    return model


# ---------------------------------------------------------------------------
# Pytest fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def model(local_mock_profile_surface_store):
    return build_model(schema_files=local_mock_profile_surface_store)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
@pytest.mark.skip
def test_measurements_preparation(model):
    from filterpy.kalman import UnscentedKalmanFilter
    from hlavo.kalman.parallel_ukf import ParallelUKF

    assert isinstance(model.ukf, (UnscentedKalmanFilter, ParallelUKF))
    assert isinstance(model.data.profiles_dataset, xr.Dataset)
    assert np.all(model.measurements_dataset["site_id"].values == model.site_id)

@pytest.mark.skip
def test_measurement_for_time(model):
    start_datetime = np.datetime64("2025-03-18T01:00:00")
    end_datetime = np.datetime64("2025-04-16T03:00:00")

    meas = model.get_dataset_values_for_time(model.measurements_dataset, start_datetime, end_datetime)
    times = meas["date_time"].values

    assert times.min() >= start_datetime
    assert times.max() <= end_datetime

@pytest.mark.skip
def test_get_long_lat(model):
    target = np.datetime64("2025-03-18T00:00:00")
    lon, lat = model.get_long_lat(target)

    assert lon == 14.889853
    assert lat == 50.863565


def test_step(model):
    # PLAN requires this test to use the config-defined time window.
    start = model.composed.start
    target = model.composed.end

    from filterpy.kalman import UnscentedKalmanFilter
    from hlavo.kalman.parallel_ukf import ParallelUKF

    assert isinstance(model.data.profiles_dataset, xr.Dataset)
    assert isinstance(model.data.surface_dataset, xr.Dataset)
    assert isinstance(model.ukf, (UnscentedKalmanFilter, ParallelUKF))
    assert target - start == np.timedelta64(2, "h")
    assert model.site_id in model.data.profiles_dataset["site_id"].values
    assert model.site_id in model.data.surface_dataset["site_id"].values
    assert np.isfinite(model.longitude)
    assert np.isfinite(model.latitude)

    n_depths = len(model.data.profiles_dataset["depth_level"])
    assert model.R_matrix.shape == (n_depths, n_depths)
    assert np.allclose(model.R_matrix, model.moisture_sigma * np.eye(n_depths))

    measurements = model.data.profiles_dataset.sel(date_time=slice(start, target))
    meteo = model.data.surface_dataset.sel(date_time=slice(start, target))
    assert measurements.sizes["date_time"] > 0
    assert meteo.sizes["date_time"] > 0
    assert measurements["date_time"].values.min() >= start
    assert measurements["date_time"].values.max() <= target
    assert meteo["date_time"].values.min() >= start
    assert meteo["date_time"].values.max() <= target

    velocity = model.step(start, target, pressure_at_bottom=1.0)
    model.save_results()
    assert np.isscalar(velocity)
    assert not np.isnan(velocity)


# ---------------------------------------------------------------------------
# __main__ support (manual execution)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Running tests manually...\n")

    model = build_model()

    test_measurements_preparation(model)
    print("✓ measurements_preparation passed")

    test_measurement_for_time(model)
    print("✓ measurement_for_time passed")

    test_get_long_lat(model)
    print("✓ get_long_lat passed")

    test_step(model)
    print("✓ step passed")


    print("\nAll tests passed.")
