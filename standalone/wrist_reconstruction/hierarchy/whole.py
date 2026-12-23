"""Independent calibrated support from the original masks of one physical owner."""
from dataclasses import dataclass
import numpy as np
from wrist_reconstruction.assembly.volume import Grid, search_bounds
from . import NUMERICAL_ERRORS, failure_note
from .contract import needs_template
from .geometry import camera_front_cells
from .sightlines import conflicts


@dataclass
class Whole:
    bounds: tuple
    witnesses: np.ndarray
    # These are hypotheses. Only their camera-facing cells can enter the visible layer.
    core: np.ndarray | None = None
    band: np.ndarray | None = None
    error: str | None = None
    interior: np.ndarray | None = None
    protected: bool = False


def prepare(instances, eyes, clouds, cfg):
    """Take a snapshot before any crop refinement. Never pool masks across owners."""
    whole, failures = {}, {}
    for name, spec in instances.items():
        if len(eyes[name]) < 2:
            failures[name] = "fewer_than_two_localized_masks"
            continue
        try:
            limits = search_bounds(eyes[name], clouds.get(name))
            grid = Grid.build(eyes[name], None, cfg.grid_axis_budget, limits)
            whole[name] = Whole(limits, grid.xyz[grid.evidence], protected=needs_template(spec))
        except NUMERICAL_ERRORS as exc:
            failures[name] = failure_note(exc)
    return whole, failures


def sample(whole, lattice, eyes, checks, cfg):
    """Resample the full frusta once at final pitch, independently of selected parts."""
    for name, item in whole.items():
        try:
            # Templates use the same angular observations but cannot coarsen
            # the local fitting grid of a different object.
            size = float(np.max(item.bounds[1]-item.bounds[0]))
            pitch = max(lattice.pitch, size/cfg.grid_axis_budget) if item.protected else lattice.pitch
            grid = Grid.build(eyes[name], None, cfg.grid_axis_budget, item.bounds, lattice_pitch=pitch)
            supported = grid.evidence.copy()
            if checks and len(eyes[name]) < len(checks):
                supported &= ~conflicts(checks, eyes[name], name, grid.xyz, pitch)
            # Exclude uncertain foreground from positive interior evidence. Keep
            # the wider registered envelope as a separate, competing hypothesis.
            item.interior = lattice.keys(grid.xyz[grid.raw_extension & supported], require_all=True)
            item.core = lattice.keys(grid.xyz[grid.strict_evidence & supported], require_all=True)
            item.band = lattice.keys(grid.xyz[supported], require_all=True)
        except NUMERICAL_ERRORS as exc:
            item.error = failure_note(exc)


def retain(whole, eyes, bank):
    """Keep even template envelopes as evidence. Their material still requires a topology fit."""
    from .decisions import cell_digest
    evidence = {}
    for name, item in whole.items():
        if item.error or item.core is None or item.band is None:
            continue
        bank["whole/"+name+"/strict"] = item.core
        bank["whole/"+name+"/registered"] = item.band
        evidence[name] = dict(cameras=list(eyes[name]), strict_cells=len(item.core),
                              registered_cells=len(item.band), geometry_sha256=cell_digest(item.core,item.band))
    return evidence


def partition(cells, eyes, lattice):
    seen = camera_front_cells(eyes, lattice.xyz(cells), lattice.pitch)
    return cells[seen], cells[~seen]


def dominant_body(samples, lattice):
    """A competing continuous body, leaving the complete evidence untouched for grading."""
    from scipy import ndimage
    if not len(samples):
        return samples
    indices = lattice.indices(samples)
    local = tuple((indices-indices.min(axis=0)).T)
    occupancy = np.zeros(tuple(np.max(local, axis=1)+1), bool)
    occupancy[local] = True
    labels, _ = ndimage.label(occupancy)
    components = labels[local]
    largest = 1 + np.argmax(np.bincount(components)[1:])
    return samples[components == largest]


def solid_completion(owner, samples, eyes, lattice, peers, anchors, checks, *, exteriors=None):
    """Connect a continuous solid before ranking. Never fill an open tunnel.

    This is one proposal. Keep unmodified masks in the same competition.
    Reserve peer material and entrances, use the same path cost as downstream
    connectivity repair, and count every addition as inferred.
    """
    from scipy import ndimage
    from .joins import supported_joins
    from .owner_completion import search_domain, evidence_cost
    from .wrap_geometry import blocked_cells

    region = search_domain(lattice,samples,eyes)
    # Opening triangles refer to the fitted exterior, before wall construction.
    exteriors = {n:(exteriors or {}).get(n,fit.surface) for n,fit in anchors.items()}
    blocked = blocked_cells(owner,set(),lattice,region,exteriors,anchors,peers,lattice.pitch)
    allowed = np.setdiff1d(region,np.union1d(samples,blocked))
    costs = evidence_cost(owner,lattice.xyz(allowed),eyes,checks or {},lattice.pitch)
    joins = supported_joins(samples,allowed,lattice,costs=costs)
    occupied = np.union1d(samples,joins)
    indices = lattice.indices(occupied)
    lo = indices.min(axis=0)
    shape = tuple(indices.max(axis=0)-lo+1)
    filled = np.zeros(shape,bool)
    filled[tuple((indices-lo).T)] = True
    enclosed = ndimage.binary_fill_holes(filled) & ~filled
    air = np.ravel_multi_index((np.argwhere(enclosed)+lo).T,lattice.shape)
    return np.union1d(joins,np.intersect1d(air,allowed))


def region_support(work, fit, cells):
    from wrist_reconstruction.observation.visibility import projected_pixels
    support = {}
    xyz = work.lattice.xyz(cells)
    for part in work.parts:
        if part.key not in fit.choices:
            continue
        support[part.key] = {}
        for side,mask in part.seeds.items():
            _,x,y,_ = projected_pixels(work.views[side],xyz)
            pixels = np.ravel_multi_index((y,x),mask.shape)
            support[part.key][side] = int(mask.ravel()[np.unique(pixels)].sum())
    return support
