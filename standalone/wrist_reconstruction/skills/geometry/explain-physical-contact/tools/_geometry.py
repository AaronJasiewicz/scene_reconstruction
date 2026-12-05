"""Family-preserving shape parameters and queries against the actual triangle material."""
import numpy as np
from scipy.spatial.transform import Rotation
from vtkmodules.vtkCommonCore import vtkDoubleArray
from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from wrist_reconstruction.exterior.primitives import probe_sections
from wrist_reconstruction.exterior.centerline import stations
from wrist_reconstruction.exterior.shapes import envelope_distance, mesh_from_stations
from wrist_reconstruction.material.shell import as_poly
from wrist_reconstruction.surfaces import Surface


class MeshField:
    """Cache a VTK locator for signed closest-triangle distances in metres."""
    def __init__(self, mesh):
        """Build a signed-distance locator.

        Inputs: closed oriented material triangles in scene metres.
        Returns: a reusable locator on this instance.
        """
        self.poly = as_poly(mesh)
        self.field = vtkImplicitPolyDataDistance()
        self.field.SetInput(self.poly)

    def __call__(self, xyz):
        """Query signed distances to the material.

        Inputs: N scene points in metres.
        Returns: N signed distances in metres, negative in material.
        """
        if not len(xyz):
            return np.empty(0)
        data = numpy_to_vtk(np.ascontiguousarray(xyz, dtype=np.float64))
        out = vtkDoubleArray()
        self.field.FunctionValue(data, out)
        return vtk_to_numpy(out).copy()

    def closest_points(self, xyz: np.ndarray) -> np.ndarray:
        """Find the paired subject point on its material mesh for each target site.

        Inputs: N target sites in the shared scene frame, metres.
        Returns: N nearest subject triangle points in the same frame and order.
        """
        nearest = np.empty((len(xyz), 3))
        for index, point in enumerate(xyz):
            self.field.EvaluateFunctionAndGetClosestPoint(point, nearest[index])
        return nearest


class Shape:
    """Parameterize a rigid material, straight frustum, or smooth radial sweep.

    The first six variables are mm of translation and rotation-vector degrees.
    Native sweep controls can shift in three dimensions and change
    radius. Straight controls retain a common axis and a linear taper.
    """
    def __init__(self, mesh, family, controls, rigid=False):
        """Bind the eligible reconstruction parameters.

        Inputs: nominal material, fitted family, metric controls and rigid-mode choice.
        Returns: a parameterization referenced to the nominal material.
        """
        self.mesh, self.family = mesh, family
        self.controls = np.asarray(controls, float)
        self.tube = family.endswith("swept_tube")
        self.rigid = rigid or family not in ("cylinder","tapered_cylinder","swept_tube","uniform_swept_tube")
        self.origin = mesh.points.mean(axis=0)
        self.field = MeshField(mesh) if self.rigid else None
        self.nr = 1 if family in ("cylinder","uniform_swept_tube") else (len(self.controls) if self.tube else 2)
        self.nc = 3*len(self.controls) if self.tube else 1
        self.size = 6 if self.rigid else 6 + self.nc + self.nr

    def transform(self, points, x):
        """Apply the rigid part of a candidate pose.

        Inputs: scene XYZ and a parameter vector with translation in mm and rotation in degrees.
        Returns: transformed points in scene metres.
        """
        return Rotation.from_rotvec(np.deg2rad(x[3:6])).apply(points-self.origin) + self.origin + x[:3]/1000

    def parameters(self, x):
        """Return centers and radii in metres at a feasible family configuration.

        Inputs: candidate parameter vector relative to the nominal shape.
        Returns: station centers and radii in metres.
        """
        k = self.controls.copy()
        if not self.rigid:
            axial = x[6:6+self.nc]/1000
            radii = x[6+self.nc:]/1000
            if self.tube:
                k[:,:3] += axial.reshape(-1,3)
            else:
                axis = k[-1,:3]-k[0,:3]
                length = np.linalg.norm(axis)
                if length + axial[0] <= 0:
                    raise ValueError("Degenerate straight axis")
                k[:,:3] += np.linspace(-.5,.5,len(k))[:,None]*axial[0]*axis/length
            k[:,3] += np.interp(np.linspace(0,1,len(k)), np.linspace(0,1,len(radii)), radii)
        if k.size:
            k[:,:3] = self.transform(k[:,:3],x)
        return k

    def probes(self, x):
        """Return deterministic silhouette samples attached to the geometric parameters.

        Inputs: candidate parameter vector.
        Returns: deterministic scene XYZ in metres for silhouette tests.
        """
        if self.rigid:
            return self.transform(self.mesh.points,x)
        k = stations(self.parameters(x),self.tube)
        return probe_sections(k, "tube" if self.tube else "frustum").reshape(-1,3)

    def distance(self, xyz, x):
        """Evaluate the current geometric family.

        Inputs: scene XYZ and family parameters.
        Returns: one signed metric distance per query.
        """
        if self.rigid:
            rot = Rotation.from_rotvec(np.deg2rad(x[3:6]))
            return self.field(rot.inv().apply(xyz-self.origin-x[:3]/1000)+self.origin)
        return envelope_distance(xyz, stations(self.parameters(x),self.tube), self.tube)

    def surface(self, x):
        """Construct the candidate material.

        Inputs: family parameters.
        Returns: oriented triangle mesh in scene metres.
        """
        if self.rigid:
            return Surface(self.transform(self.mesh.points,x),self.mesh.faces)
        return mesh_from_stations(stations(self.parameters(x),self.tube), self.tube)


def intersecting_material(a, b):
    """Check triangle intersection and containment, including disconnected components.

    Inputs: two closed material meshes in the same metric frame.
    Returns: whether the interiors overlap beyond the configured numerical resolution.
    """
    from vtkmodules.vtkCommonTransforms import vtkTransform
    from vtkmodules.vtkFiltersModeling import vtkCollisionDetectionFilter
    from wrist_reconstruction.settings import settings

    tolerance = settings().relations.intersection_epsilon_mm / 1000
    overlap = np.minimum(a.points.max(0), b.points.max(0)) - np.maximum(a.points.min(0), b.points.min(0))
    if np.any(overlap <= 0):
        return False

    polys = (as_poly(a), as_poly(b))
    fields = (MeshField(a), MeshField(b))
    detector = vtkCollisionDetectionFilter()
    for i, poly in enumerate(polys):
        detector.SetInputData(i, poly)
        detector.SetTransform(i, vtkTransform())
    detector.SetCollisionModeToAllContacts()
    detector.SetBoxTolerance(0.)
    detector.SetCellTolerance(0.)
    detector.Update()
    if detector.GetNumberOfContacts():
        # A triangle touching another triangle is permitted. Check the common interior
        # on the inward side of each intersecting pair, including edge-on-edge crossings.
        for poly, field in zip(polys, reversed(fields)):
            if np.any(field(poly.points) < -tolerance):
                return True
        lines = detector.GetContactsOutput()
        ids = vtk_to_numpy(lines.GetLines().GetData()).reshape(-1, 3)[:, 1:]
        centers = vtk_to_numpy(lines.GetPoints().GetData())[ids].mean(axis=1)
        normals = []
        for i, mesh in enumerate((a, b)):
            cells = vtk_to_numpy(detector.GetContactCells(i))
            tri = mesh.points[mesh.faces[cells]]
            normal = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
            lengths = np.linalg.norm(normal, axis=1, keepdims=True)
            normals.append(normal / np.maximum(lengths, np.finfo(float).eps))
        inward = -(normals[0]+normals[1])
        lengths = np.linalg.norm(inward,axis=1,keepdims=True)
        inward /= np.maximum(lengths,np.finfo(float).eps)
        # Scale the probe to the angle between the two outward normals.
        cosine = np.abs((inward*normals[0]).sum(axis=1))
        valid = cosine > np.sqrt(np.finfo(float).eps)
        probe = centers[valid]+inward[valid]*(2*tolerance/cosine[valid,None])
        if np.any((fields[0](probe) < -tolerance) & (fields[1](probe) < -tolerance)):
            return True

    for inner, outer in zip(polys, reversed(fields)):
        components = inner.connectivity()
        _, first = np.unique(components.point_data["RegionId"],return_index=True)
        if np.any(outer(components.points[first]) < -tolerance):
            return True
    return False
