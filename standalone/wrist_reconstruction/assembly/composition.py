"""Fit rigid compound material by local edits and compare complete projections in both wrists."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from .evidence import grade_surface, loss, preserves_support
from .volume import Grid, search_bounds
from wrist_reconstruction.rgbd import project


@dataclass
class Primitive:
    family: str
    center: np.ndarray
    axes: np.ndarray
    radii: np.ndarray

    def occupied(self, grid):
        u = np.abs((grid.xyz-self.center) @ self.axes / self.radii)
        if self.family == "ellipsoid":
            return np.einsum("ij,ij->i", u, u) <= 1
        if self.family == "cylinder":
            return (u[:, 0] <= 1) & (np.sum(u[:, 1:]**2, axis=1) <= 1)
        if self.family in ("native_patch","raw_extension_patch","registered_patch"):
            support = {"native_patch":grid.strict_evidence, "raw_extension_patch":grid.raw_extension,
                       "registered_patch":grid.evidence}[self.family]
            return (u.max(axis=1) <= 1) & support
        if self.family == "box":
            return u.max(axis=1) <= 1
        raise ValueError(f"Unsupported compound family {self.family}")

    def record(self):
        return dict(family=self.family, center_m=self.center.tolist(),
                    axes=self.axes.tolist(), radii_m=self.radii.tolist())


def hypotheses(grid, cells, families):
    pts = grid.xyz[cells]
    if not len(pts):
        return []
    middle = pts.mean(axis=0)
    _, vectors = np.linalg.eigh((pts-middle).T @ (pts-middle))
    axes = vectors[:, ::-1].copy()
    axes[:, -1] *= np.linalg.det(axes)
    uvw = (pts-middle) @ axes
    low, high = uvw.min(axis=0), uvw.max(axis=0)
    radii = (high-low+grid.pitch)/2
    mid = middle + axes @ ((low+high)/2)
    return [Primitive(f, mid, axes, radii) for f in families]


def partition(grid, cells):
    """Split a residual only to propose alternatives. Both original masks grade the result."""
    if np.count_nonzero(cells) < 2:
        return []
    blocks, count = ndimage.label(cells.reshape(grid.shape))
    if count > 1:
        labels = blocks.ravel()
        sizes = np.bincount(labels[cells])
        ids = np.argsort(-sizes[1:], kind="stable") + 1
        return [labels == ids[0], cells & (labels != ids[0])]
    pts = grid.xyz[cells]
    _, axes = np.linalg.eigh(np.cov(pts.T))
    along = grid.xyz @ axes[:, -1]
    left = cells & (along <= np.median(along[cells]))
    right = cells & ~left
    return [left, right] if left.any() and right.any() else []


class ProjectionCache:
    """Image-space shortlist using one ray bin per projected cell; final grades use native pixels."""
    def __init__(self, grid, eyes):
        self.rows = []
        for eye in eyes.values():
            uv, z = project(eye.view, grid.xyz)
            h, w = eye.mask.shape
            f = max(eye.view["K"][0,0], eye.view["K"][1,1])
            step = max(1, round(f * grid.pitch / np.median(z[grid.evidence])))
            shape = ((h+step-1)//step, (w+step-1)//step)
            xy = np.floor(np.nan_to_num(uv, nan=-step) / step).astype(int)
            valid = (z > 0) & (xy[:,0] >= 0) & (xy[:,1] >= 0) & (xy[:,0] < shape[1]) & (xy[:,1] < shape[0])
            pixels = np.clip(xy[:,1]*shape[1]+xy[:,0], 0, np.prod(shape)-1)
            yy, xx = np.where(eye.mask)
            target = np.zeros(shape, bool)
            target[yy//step, xx//step] = True
            ids = np.flatnonzero(valid)
            x, y = np.clip(np.rint(uv[ids]).astype(int), [0,0], [w-1,h-1]).T
            _, hidden, foreign, free = eye.rays(z[ids], y, x)
            visible = valid.copy()
            visible[ids[hidden]] = False
            conflict = np.zeros_like(visible)
            conflict[ids] = foreign | free
            self.rows.append((pixels, visible, conflict, target.ravel()))

    def loss(self, occupied, cfg):
        value = 0.
        for pixels, visible, conflict, mask in self.rows:
            footprint = np.zeros_like(mask)
            footprint[pixels[visible & occupied]] = True
            nconflict = len(np.unique(pixels[conflict & occupied]))
            value += (np.count_nonzero(mask ^ footprint)+cfg.conflict_weight*nconflict)/mask.sum()
        return value / len(self.rows)


def combine(terms, size):
    positive = np.zeros(size, bool)
    negative = np.zeros(size, bool)
    for sign, _, mask in terms:
        if sign == "add":
            positive |= mask
        else:
            negative |= mask
    return positive & ~negative


def propose(grid, terms, current, cfg):
    """Add missing support, subtract exterior residuals, and revise or simplify prior operations."""
    for sign, cells in (("add", grid.evidence & ~current), ("subtract", current & ~grid.evidence)):
        for index,region in enumerate([cells, *partition(grid, cells)]):
            # Local implicit patches can complete an observed residual but do
            # not replace the very first geometric hypothesis with the whole hull.
            families = [f for f in cfg.families if terms or not f.endswith("_patch") or
                        (index and region.sum() < cells.sum())]
            for p in hypotheses(grid, region, families):
                yield sign, terms + [(sign, p, p.occupied(grid))]
    for i, (sign, _, mask) in enumerate(terms):
        rest = terms[:i]+terms[i+1:]
        yield "remove", rest
        # Refit a single primitive to its own evidence-supported region.
        cells = mask & (grid.evidence if sign == "add" else ~grid.evidence)
        for p in hypotheses(grid, cells, cfg.families):
            yield "refine", rest + [(sign, p, p.occupied(grid))]
        for j in range(i):
            other_sign, _, other = terms[j]
            if other_sign != sign:
                continue
            for p in hypotheses(grid, (mask | other) & (grid.evidence if sign == "add" else ~grid.evidence), cfg.families):
                yield "merge", [t for k,t in enumerate(terms) if k not in (i,j)] + [(sign, p, p.occupied(grid))]


def program_cost(terms, cfg):
    return sum(cfg.patch_cost if p.family.endswith("_patch") else 1. for _,p,_ in terms)


def native_candidate(grid, terms, eyes, cfg, complexity):
    filled = combine(terms, len(grid.xyz))
    mesh = grid.mesh(filled)
    scores, panels, maps = grade_surface(eyes, mesh, details=True)
    energy = loss(scores, cfg) + complexity*program_cost(terms,cfg)
    # Segmentation overlap alone cannot justify quietly erasing a verified portion
    # of a previous fit. The caller separately compares support per native wrist.
    return energy, mesh, scores, panels, maps


def improves(eyes, old, new):
    if old is None:
        return True
    if new[0] >= old[0] or any(new[2][s]["iou"] < v["iou"] for s,v in old[2].items()):
        return False
    return preserves_support(eyes, old[3],new[3],old[4],new[4])


def reconstruct(eyes, cloud, cfg, workers, *, continuous=False):
    if not eyes:
        raise ValueError("Rigid composition needs a localized object mask")
    if len(eyes) == 1 and (cloud is None or not len(cloud.points)):
        raise ValueError("A single localized wrist needs measured metric samples")
    bounds = search_bounds(eyes, cloud)
    total = sum(e.mask.sum() for e in eyes.values())
    # Nine fitted parameters: centre, rotation and semiaxes. BIC on native mask samples.
    complexity = float(cfg.complexity_weight * 9 * np.log(total)/(2*total))
    program = []
    trace = []
    best = None
    coarse_stats = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for resolution in cfg.grid_cells:
            grid = Grid.build(eyes, cloud, resolution, bounds)
            if not grid.evidence.any():
                continue
            cache = ProjectionCache(grid, eyes)
            terms = [(s,p,p.occupied(grid)) for s,p in program]
            current = combine(terms, len(grid.xyz))
            local_best = native_candidate(grid, terms, eyes, cfg, complexity) if current.any() else None
            coarse_stats.append(dict(pitch_m=grid.pitch, origin_m=grid.origin.tolist(), shape=list(map(int,grid.shape)),
                                     cells=len(current),
                                     supported_cells=int(grid.evidence.sum()),
                                     single_or_stereo_raw_cells=int((grid.evidence & grid.single_raw).sum()),
                                     stereo_raw_cells=int((grid.evidence & grid.observed).sum()),
                                     depth_hidden_cells=int((grid.evidence & grid.hidden).sum())))
            for _ in range(cfg.max_edits):
                shortlist = []
                seen = set()
                for action, candidate in propose(grid, terms, current, cfg):
                    filled = combine(candidate, len(current))
                    if not filled.any() or np.array_equal(filled, current):
                        continue
                    key = np.packbits(filled).tobytes()
                    if key in seen:
                        continue
                    seen.add(key)
                    score = cache.loss(filled,cfg) + complexity*program_cost(candidate,cfg)
                    if grid.observed.any():
                        score += cfg.depth_weight * np.count_nonzero(grid.observed & grid.evidence & ~filled)/max(1, grid.evidence.sum())
                    shortlist.append((score, action, candidate))
                shortlist.sort(key=lambda t: t[0])
                finalists = shortlist[:cfg.native_shortlist]
                jobs = [pool.submit(native_candidate,grid,t,eyes,cfg,complexity) for _,_,t in finalists]
                alternatives = [(job.result(), action, candidate) for (_,action,candidate), job in zip(finalists,jobs)]
                admitted = [v for v in alternatives if improves(eyes, local_best, v[0])]
                if not admitted:
                    break
                local_best, action, terms = min(admitted, key=lambda a:a[0][0])
                current = combine(terms, len(grid.xyz))
                trace.append(dict(operation=action, pitch_m=grid.pitch, terms=len(terms), loss=local_best[0]))
            if local_best and (best is None or improves(eyes,best[0],local_best)):
                program = [(s,p) for s,p,_ in terms]
                best = (local_best, grid, current.copy())
    if best is None:
        raise ValueError("No supported compound surface at the available two-wrist resolution")
    (energy, mesh, scores, panels, maps), grid, occupied = best
    pitch = grid.pitch
    continuity = None
    if continuous:
        from .connectivity import close_resolved_gaps, consistent_change
        from wrist_reconstruction.material.shell import as_poly, manifold
        def groups(surf):
            return len(np.unique(as_poly(surf).connectivity().cell_data["RegionId"]))
        prior_count = groups(mesh)
        continuity = {"original_regions":prior_count,"result":"retained"}
        proposal = close_resolved_gaps(grid,occupied,eyes) if prior_count>1 else None
        if proposal is not None:
            filled,radius=proposal
            trial=grid.mesh(filled)
            next_count=groups(trial)
            detail=grade_surface(eyes,trial,details=True)
            continuity.update(candidate_regions=next_count,radius_cells=radius)
            if (next_count < prior_count and manifold(as_poly(trial)) and
                consistent_change(eyes,(scores,panels,maps),detail)):
                added=np.flatnonzero(filled & ~occupied)
                continuity.update(result="inferred_local_joins",added_cells=len(added))
                mesh=trial
                scores,panels,maps=detail
                energy=loss(scores,cfg)+complexity*program_cost(terms=[(s,p,None) for s,p in program],cfg=cfg)

    report = dict(operations=[dict(operation=s, **p.record()) for s,p in program],
                  coordinates="platform_m", voxel_pitch_m=pitch, objective=energy,
                  accepted_edits=trace, levels=coarse_stats, wrists=scores,
                  hidden_surface_evidence="inferred", complexity_per_term=complexity)
    if continuity is not None:
        report["continuity_refinement"]=continuity
    return mesh, panels, report
