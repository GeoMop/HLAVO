from __future__ import annotations

import logging
import uuid
from pathlib import Path

import yaml
from dask.distributed import Client, LocalCluster, Queue

from hlavo.composed.common_data import ComposedData
from hlavo.composed.worker_1d import model1d_worker_entry, model_1d_class
from hlavo.composed.model_3d import Model3D
from hlavo.misc.aux_zarr_fuse import load_dotenv
from hlavo.misc.config import load_config

LOG = logging.getLogger(__name__)



def setup_models(work_dir, config_path, client):
    work_dir = Path(work_dir).resolve()
    config_path = Path(config_path).resolve()

    load_dotenv()  # load zarr secrets
    config_data, _ = load_config(config_path)
    composed = ComposedData.from_config(work_dir, config_data, config_path)
    model_1d_cfg = config_data["model_1d"]
    locations_1d = [int(site_id) for site_id in model_1d_cfg["site_ids"]]

    queue_names_3d_to_1d = []
    futures_1d = []

    queue_prefix = f"q-{uuid.uuid4().hex}"
    queue_name_1d_to_3d = f"{queue_prefix}-1d-to-3d"
    Queue(queue_name_1d_to_3d, client=client)


    model_3d = Model3D(composed, config_data['model_3d'], locations_1d, model_1d_cfg)
    #t_end = model_3d.resolve_t_end()

    # All ZARR input is read here, in the main process (the 3D side), and each 1D worker gets
    # its site's data: zarr_fuse.open_store writes on every open, so stores opened concurrently
    # by several workers collide (doc/question_zarr_fuse_open_store.md).
    inputs_1d = model_1d_class(model_1d_cfg).load_inputs(composed, locations_1d, model_1d_cfg)

    for site_id in locations_1d:
        q_name_3d_to_1d = f"{queue_prefix}-3d-to-1d-{site_id}"
        Queue(q_name_3d_to_1d, client=client)
        queue_names_3d_to_1d.append(q_name_3d_to_1d)

        fut = client.submit(
            model1d_worker_entry,
            composed,
            site_id,
            model_1d_cfg,
            inputs_1d[site_id],
            q_name_3d_to_1d,
            queue_name_1d_to_3d,
        )
        futures_1d.append(fut)
        LOG.info("[SETUP] Submitted Model1D site_id=%s", site_id)

    final_state_3d = model_3d.run_loop(
        queue_names_out_to_1d=queue_names_3d_to_1d,
        queue_name_in_from_1d=queue_name_1d_to_3d,
        worker_futures=dict(zip(locations_1d, futures_1d)),
    )

    LOG.info("[SETUP] Waiting for all 1D models to finish...")
    # A failed 1D worker was already reported (and re-raised) by the 3D loop; see model_3d._receive_from_1d.
    # The futures return only a status string. The 1D results reach the result store through the
    # queue: every step's `Data1DTo3D.velocity` is written by `Model3D.writer` to
    # `site_prediction/velocity` (with the 3D `pressure_head`). Anything else the 1D model keeps
    # (KalmanFilter: `kalman_results.pkl`) is saved by its own `save_results()` into its workdir,
    # not into the store.
    results_1d = [future.result() for future in futures_1d]
    LOG.info("[SETUP] 1D model results: %s", results_1d)

    return final_state_3d


def run_simulation(work_dir: Path, config_path: Path) -> None:
    with LocalCluster(n_workers=4, threads_per_worker=1) as cluster, Client(cluster) as client:
        setup_models(work_dir, config_path, client)
