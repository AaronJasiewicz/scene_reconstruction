"""Wrap each entity of a saved platform-frame triangle mesh with CGAL Alpha_wrap_3."""
import argparse
from pathlib import Path

import numpy as np
from CGAL import CGAL_Alpha_wrap_3 as aw
from CGAL.CGAL_Kernel import Point_3
from CGAL.CGAL_Polyhedron_3 import Polyhedron_3

from ..surfaces import Surface, load_surfaces, save_surfaces


def wrap(mesh, alpha_m, offset_m):
    """Return a closed triangle surface enclosing the input faces at the given metric scales."""
    if not np.isfinite([alpha_m, offset_m]).all() or min(alpha_m, offset_m) <= 0:
        raise ValueError("Alpha and offset must be finite and positive")
    if not len(mesh.faces):
        return Surface.empty()
    points = aw.Point_3_Vector()
    points.reserve(len(mesh.points))
    for xyz in mesh.points.tolist():
        points.append(Point_3(*xyz))
    faces = aw.Polygon_Vector()
    faces.reserve(len(mesh.faces))
    for indices in mesh.faces.tolist():
        faces.append(aw.Int_Vector(indices))
    result = Polyhedron_3()
    aw.alpha_wrap_3(points, faces, alpha_m, offset_m, result)
    if result.empty() or not (result.is_closed() and result.is_pure_triangle() and result.is_valid()):
        raise ValueError("CGAL returned an invalid wrap")
    coords = []
    for i, vertex in enumerate(result.vertices()):
        vertex.set_id(i)
        p = vertex.point()
        coords.append((p.x(), p.y(), p.z()))
    triangles = []
    for facet in result.facets():
        h = facet.halfedge()
        triangles.append((h.vertex().id(), h.next().vertex().id(), h.prev().vertex().id()))
    return Surface(np.array(coords), np.array(triangles, dtype=np.int32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--alpha-mm", type=float, required=True)
    parser.add_argument("--offset-mm", type=float, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output archive")
    meshes, frame, _ = load_surfaces(args.source)
    wrapped = {k: wrap(m, args.alpha_mm / 1000, args.offset_mm / 1000) for k, m in meshes.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_surfaces(args.output, wrapped, frame, "cgal_alpha_wrap")


if __name__ == "__main__":
    main()
