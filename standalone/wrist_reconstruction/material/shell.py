"""Construct a uniform inward material shell on a local metric grid and open identified faces."""
import math
from wrist_reconstruction.settings import settings
import numpy as np
import pyvista as pv
from scipy import ndimage
from vtkmodules.vtkImagingStencil import vtkPolyDataToImageStencil, vtkImageStencilToImage
from vtkmodules.util.numpy_support import vtk_to_numpy
from wrist_reconstruction.surfaces import Surface
from wrist_reconstruction.material.rim import shell_thickness
from wrist_reconstruction.material.openings import Aperture, connected_faces, localize


def validate_policy(cfg):
    """Reject under-resolved walls, invalid distances and unsafe-sized numerical grids."""
    keys = {"voxel_mm","minimum_wall_cells","max_grid_cells","cap_normal_deg","anchor_tolerance_px",
            "planar_core_deg","minimum_planar_fraction","max_plane_rms_mm"}
    if set(cfg) - {"wall_prior_mm"} != keys or any(type(v) not in (int, float) or not np.isfinite(v) for v in cfg.values()):
        raise ValueError("Expected finite numeric topology parameters from the shipped profile")
    if ("wall_prior_mm" in cfg and cfg["wall_prior_mm"] <= 0) or (cfg["voxel_mm"] <= 0 or type(cfg["minimum_wall_cells"]) != int
        or cfg["minimum_wall_cells"] < 2
        or type(cfg["max_grid_cells"]) != int or cfg["max_grid_cells"] < 1
        or not 0 < cfg["planar_core_deg"] < cfg["cap_normal_deg"] < 90 or cfg["anchor_tolerance_px"] < 0
        or not 0 < cfg["minimum_planar_fraction"] <= 1 or cfg["max_plane_rms_mm"] <= 0):
        raise ValueError("Invalid topology settings or wall too thin for configured grid")


def as_poly(surface):
    faces = surface.faces
    return pv.PolyData(surface.points, np.column_stack((np.full(len(faces), 3), faces)))


def as_surface(poly):
    return Surface(np.asarray(poly.points), np.asarray(poly.faces).reshape(-1,4)[:,1:].astype(np.int32))


def manifold(poly):
    """Check for boundary and nonmanifold edges in triangulated material or exterior."""
    return poly.n_cells > 0 and not poly.extract_feature_edges(
        boundary_edges=True, non_manifold_edges=True, feature_edges=False, manifold_edges=False).n_cells


def inside_grid(poly, origin, shape, step):
    """Fill voxel centers inside a closed triangle surface with VTK's scanline stencil."""
    stencil = vtkPolyDataToImageStencil()
    stencil.SetInputData(poly)
    stencil.SetOutputOrigin(*origin)
    stencil.SetOutputSpacing(step, step, step)
    stencil.SetOutputWholeExtent(0,int(shape[0]-1),0,int(shape[1]-1),0,int(shape[2]-1))
    image = vtkImageStencilToImage()
    image.SetInputConnection(stencil.GetOutputPort())
    image.SetInsideValue(1)
    image.SetOutsideValue(0)
    image.SetOutputScalarTypeToUnsignedChar()
    image.Update()
    values = vtk_to_numpy(image.GetOutput().GetPointData().GetScalars())
    return values.reshape(shape, order="F").astype(bool)


class CollapsedCavity(ValueError):
    """The inferred uniform wall consumes or disconnects the cavity."""


class HollowMeshGenerator:
    """Shell any connected watertight exterior whose specified mouths can be localized on its faces."""

    def __init__(self, policy):
        validate_policy(policy)
        self.policy = policy

    def generate(self, exterior, openings, views, *, closed_bottom=None):
        """Return material mesh, validated aperture patches and numerical diagnostics in SI units."""
        cfg = self.policy
        poly, mesh = self.oriented_exterior(exterior)
        apertures = [localize(mesh, spec, views, cfg) for spec in openings]
        width, evidence = shell_thickness(mesh, apertures, openings, views, cfg)
        try:
            surface, mouths, info = self._shell(poly, mesh, apertures, closed_bottom, width)
        except CollapsedCavity:
            from wrist_reconstruction.recovery.scope import recovering
            if not (recovering() and settings().recovery.allow_resolution_wall and
                    evidence["basis"] == "rgb_edge_pairs"):
                raise
            # A lip width need not equal a uniform wall and floor. Keep the
            # original estimate with the resolution-based alternative.
            fallback, alternative = shell_thickness(mesh, apertures, [], views, cfg)
            if fallback >= width:
                raise
            surface, mouths, info = self._shell(poly, mesh, apertures, closed_bottom, fallback)
            evidence = dict(alternative, rejected_uniform_offset=evidence)
        info["thickness"] = evidence
        return surface, mouths, info

    def from_face_patches(self, exterior, patches):
        """Shell an exterior with named connected face-index patches from any opening localizer."""
        poly, mesh = self.oriented_exterior(exterior)
        apertures = []
        for region, indices in patches.items():
            indices = np.asarray(indices)
            if (indices.ndim != 1 or not len(indices) or not np.issubdtype(indices.dtype, np.integer)
                or np.min(indices) < 0 or np.max(indices) >= len(mesh.faces)
                or len(np.unique(indices)) != len(indices) or len(connected_faces(mesh.faces[indices])) != 1):
                raise ValueError("Each named aperture needs one connected set of existing face indices")
            tri = mesh.points[mesh.faces[indices]].astype(float)
            cross = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
            area2 = np.linalg.norm(cross, axis=1)
            normal = cross.sum(axis=0)
            if np.linalg.norm(normal) == 0:
                raise ValueError("Opening patch has no net outward direction")
            center = np.average(tri.mean(axis=1), weights=area2, axis=0)
            apertures.append(Aperture(region, indices, normal/np.linalg.norm(normal), center, area2.sum()/2, {}, {}))
        width, evidence = shell_thickness(mesh, apertures, [], {}, self.policy)
        surface, mouths, info = self._shell(poly, mesh, apertures, None, width)
        info["thickness"] = evidence
        return surface, mouths, info

    @staticmethod
    def oriented_exterior(exterior):
        """Validate a connected closed exterior and orient it while preserving face indices."""
        points, faces = exterior.points, exterior.faces
        if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer) or faces.min() < 0 or faces.max() >= len(points)):
            raise ValueError("Expected finite metric vertices and valid indexed triangles")
        poly = as_poly(exterior)
        if not manifold(poly) or poly.connectivity().cell_data["RegionId"].max() != 0:
            raise ValueError("Shelling requires one closed edge-manifold exterior")
        poly = poly.compute_normals(cell_normals=True, point_normals=False, consistent_normals=True,
                                    auto_orient_normals=True, split_vertices=False)
        mesh = as_surface(poly)
        if not np.array_equal(np.sort(mesh.faces, axis=1), np.sort(exterior.faces, axis=1)):
            raise ValueError("Exterior orientation changed face indexing")
        return poly, mesh

    def _shell(self, poly, mesh, apertures, closed_bottom, width_mm):
        cfg = self.policy
        wall = width_mm / 1000
        step = min(cfg["voxel_mm"] / 1000, wall / cfg["minimum_wall_cells"])
        marked = np.concatenate([a.triangles for a in apertures]) if apertures else []
        if len(marked) != len(np.unique(marked)):
            raise ValueError("Opening hypotheses select overlapping cap faces")

        if closed_bottom is not None:
            base = mesh.points[:, 2].min()
            lower_opening = any(a.normal[2] <= -np.cos(np.deg2rad(cfg["cap_normal_deg"])) and
                                mesh.points[mesh.faces[a.triangles], 2].min() <= base + step for a in apertures)
            if closed_bottom == lower_opening:
                raise ValueError("Opening locations contradict closed_bottom in the platform vertical frame")

        # Distances to retained exterior triangles thicken the sides, floor and aperture
        # edge inward. Removing a cap from this distance calculation connects the cavity
        # to the mouth without subtracting an infinite cutter through other walls.
        pad = wall + settings().sampling.shell_padding_cells*step
        origin = mesh.points.min(axis=0).astype(float) - pad
        shape = np.ceil((mesh.points.max(axis=0) + pad - origin)/step).astype(int) + 1
        platform_shape = shape
        basis = None
        if math.prod(map(int, shape)) > cfg["max_grid_cells"]:
            from wrist_reconstruction.recovery.scope import recovering
            if not recovering():
                raise ValueError(f"Requested grid {shape.tolist()} exceeds max_grid_cells")
            # Empty corners in a world-aligned grid can dominate memory. Plan a
            # second layout before allocating. Never change pitch or wall width.
            center = np.mean(mesh.points, axis=0, dtype=float)
            _, _, axes = np.linalg.svd(mesh.points-center, full_matrices=False)
            axes[-1] = np.cross(axes[0], axes[1])
            basis = axes.T
            local = (mesh.points-center) @ basis
            # Place the first sample half a cell away from a flat outer face.
            origin = local.min(axis=0) - pad - step/2
            shape = np.ceil((local.max(axis=0)+pad-origin)/step).astype(int)+1
            if math.prod(map(int, shape)) > cfg["max_grid_cells"]:
                raise ValueError(f"Platform {platform_shape.tolist()} and local {shape.tolist()} "
                                 "grids exceed max_grid_cells")
            poly = as_poly(Surface(local, mesh.faces))
        occupied = inside_grid(poly, origin, shape, step)
        # A scan-converted distance is used only to bound evaluation. Within the band,
        # the distances, material interface and mouth edges come from the original triangles.
        band_cells = wall/step + settings().sampling.shell_padding_cells
        inner_band = occupied & (ndimage.distance_transform_edt(occupied) <= band_cells)
        band = inner_band | (~occupied & (ndimage.distance_transform_edt(~occupied) <= band_cells))
        retained = np.ones(poly.n_cells, bool)
        if apertures:
            retained[marked] = False
        if not retained.any():
            raise ValueError("No exterior walls remain after selecting the openings")
        walls = poly.extract_cells(retained).extract_surface() if apertures else poly
        field = np.full(shape, step, np.float32)
        core = occupied.copy()
        cells = np.argwhere(band)
        batch_size = settings().sampling.distance_batch_size
        for start in range(0, len(cells), batch_size):
            ijk = cells[start:start+batch_size]
            grid_points = pv.PolyData(origin + ijk*step)
            phi = grid_points.compute_implicit_distance(poly)["implicit_distance"]
            distance = (np.abs(grid_points.compute_implicit_distance(walls)["implicit_distance"])
                        if apertures else np.abs(phi))
            indices = tuple(ijk.T)
            field[indices] = np.maximum(phi, distance - wall)
            occupied[indices] = phi < 0
            core[indices] = phi <= -wall
        material = field < 0
        if not core.any() or ndimage.label(core)[1] != 1:
            raise CollapsedCavity("Uniform offset produces an empty or disconnected inner cavity")
        if ndimage.label(material)[1] != 1:
            raise ValueError("Shell material is disconnected at this resolution")

        # Each mouth must independently pierce the formerly closed wall and lead into the core.
        free_inside = occupied & ~material
        reachable = ndimage.binary_propagation(core, mask=free_inside)
        if (free_inside & ~reachable).any():
            raise ValueError("An inferred void is disconnected from the main cavity")
        entrance = reachable & ndimage.binary_dilation(~occupied)
        # Separate exterior entry ports even when their passages meet inside the object.
        labels, count = ndimage.label(entrance, structure=np.ones((3,3,3), bool))
        if count != len(apertures):
            raise ValueError(f"Expected {len(apertures)} openings, found {count} connected entrances")
        outside = ~ndimage.binary_fill_holes(material)
        if bool((core & outside).any()) != bool(apertures):
            raise ValueError("Exterior/cavity flood-fill disagrees with proposed topology")
        face_owner = np.full(poly.n_cells, -1)
        for index, aperture in enumerate(apertures):
            face_owner[aperture.triangles] = index
        owners = []
        for label in range(1, count+1):
            mouths = np.argwhere(labels == label)
            closest = poly.find_closest_cell(origin + mouths*step)
            matches = np.unique(face_owner[np.atleast_1d(closest)])
            if len(matches) != 1 or matches[0] < 0:
                raise ValueError("Through-wall region extends beyond its selected cap")
            owners.append(int(matches[0]))
        if len(set(owners)) != len(owners):
            raise ValueError("Openings cannot be assigned to distinct proposed cap patches")

        grid = pv.ImageData(dimensions=shape, spacing=(step,)*3, origin=origin)
        grid.point_data["material"] = -field.ravel(order="F")  # Flying Edges orients outward from positive material.
        skin = grid.contour([0.], scalars="material", method="flying_edges").triangulate().clean()
        if not manifold(skin):
            raise ValueError("Extracted shell has boundary or nonmanifold edges")
        info = {"grid_xyz": shape.tolist(), "voxel_mm": step * 1000, "model_cavity_ml": round((poly.volume-skin.volume)*1e6, 2),
                "material_ml": round(skin.volume*1e6, 2), "through_openings": count,
                "material_watertight": True, "cavity_reachable_from_outside": bool(apertures)}
        surface = as_surface(skin)
        if basis is not None:
            # Mouth references and bottom checks remain in the platform frame.
            surface = Surface(surface.points @ basis.T + center, surface.faces)
            info["grid_layout"] = dict(frame="principal_axes", platform_grid_xyz=platform_shape.tolist(),
                                       center_m=center.tolist(), platform_from_grid_rotation=basis.tolist())
        return surface, apertures, info
