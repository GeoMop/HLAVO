"""Deep (3D) model: GIS -> geometry (`geometry`, `qgis_reader`), materials (`materials`),
MODFLOW 6 model for the coupled run (`simulation_build`)."""

from .geometry import Geometry
from .materials import materials_from_config
from .qgis_reader import (
    BoundaryPolygon,
    Grid,
    GeometryConfig,
    ModelInputs,
    QgisProjectReader,
    RasterLayer,
    write_vtk_surfaces,
)

__all__ = [
    "Geometry",
    "materials_from_config",
    "GeometryConfig",
    "RasterLayer",
    "BoundaryPolygon",
    "Grid",
    "ModelInputs",
    "QgisProjectReader",
    "write_vtk_surfaces",
]
