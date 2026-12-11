"""Metric CGAL surface wrapping with an isolated, bounded native worker."""
from zipfile import BadZipFile
import subprocess
import sys
import numpy as np
from .surfaces import Surface


def backend_version():
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("cgal")
    except PackageNotFoundError:
        return "unversioned_or_unavailable"


def wrap(mesh, alpha_m, offset_m):
    """Return a closed triangle surface enclosing the input faces at the given metric scales."""
    from CGAL import CGAL_Alpha_wrap_3 as aw
    from CGAL.CGAL_Kernel import Point_3
    from CGAL.CGAL_Polyhedron_3 import Polyhedron_3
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


def wrap_in_worker(directory, surface, alpha, offset, timeout):
    if not len(surface.faces):
        return Surface.empty(),"No visible metric cells for this owner"
    src,dst=directory/"in.npz",directory/"out.npz"
    dst.unlink(missing_ok=True)
    np.savez(src,points=surface.points,faces=surface.faces)
    cmd=[sys.executable,"-m","wrist_reconstruction.alpha_wrap",str(src),str(dst),str(alpha),str(offset)]
    try:
        job=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)
    except subprocess.TimeoutExpired:
        return Surface.empty(),f"CGAL exceeded the configured {timeout:g} s"
    if job.returncode:
        last=(job.stderr or job.stdout).strip().splitlines()
        return Surface.empty(),f"CGAL worker exit {job.returncode}: {last[-1] if last else 'no diagnostic'}"
    try:
        with np.load(dst,allow_pickle=False) as result:
            points,faces=result["points"],result["faces"]
        if (points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all() or
                faces.ndim!=2 or faces.shape[1]!=3 or not len(faces) or
                not np.issubdtype(faces.dtype,np.integer) or faces.min()<0 or faces.max()>=len(points)):
            raise ValueError("invalid indexed triangles")
    except (OSError,ValueError,TypeError,KeyError,EOFError,BadZipFile) as exc:
        return Surface.empty(),f"Invalid CGAL output: {exc}"
    return Surface(points,faces),None


if __name__ == "__main__":
    src, dst, alpha, offset = sys.argv[1:]
    with np.load(src, allow_pickle=False) as data:
        mesh = wrap(Surface(data["points"], data["faces"]), float(alpha), float(offset))
    np.savez(dst, points=mesh.points, faces=mesh.faces)
