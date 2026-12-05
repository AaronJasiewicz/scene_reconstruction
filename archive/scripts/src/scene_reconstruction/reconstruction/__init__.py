"""Mesh backend registration. Implement reconstruct(observations, *, spacing, max_edge) -> Surface."""
from importlib import import_module

BACKENDS = {"pcl": "pcl", "pyvista": "pyvista_fit"}


def mesher(name):
    """Import only the backend requested by the caller."""
    return import_module(f".{BACKENDS[name]}", __name__).reconstruct
