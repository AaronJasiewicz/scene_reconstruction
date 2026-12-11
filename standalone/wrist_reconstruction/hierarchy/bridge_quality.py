"""Measure incremental material penetration and obstruction of each modeled opening."""
import numpy as np
from vtkmodules.vtkCommonCore import reference
from vtkmodules.vtkCommonDataModel import vtkGenericCell, vtkStaticCellLocator
from wrist_reconstruction.material.shell import as_poly, inside_grid
from wrist_reconstruction.settings import settings
from .geometry import inside_material
from .wrap_geometry import mesh_part


def overlaps_box(mesh, low, high):
    return bool(len(mesh.faces) and np.all(mesh.points.max(0)>=low) and np.all(mesh.points.min(0)<=high))


def opening_samples(points, faces, normal, step):
    """Equal projected area within each triangular cap face, at the wrap measurement resolution."""
    for face in faces:
        a,b,c = points[face]
        u,v = b-a,c-a
        area = abs(np.dot(np.cross(u,v),normal))/2
        if not area:
            continue
        uv = np.stack((u,v,v-u))
        lengths = np.linalg.norm(uv-(uv@normal)[:,None]*normal,axis=1)
        n = max(1,int(np.ceil(lengths.max()/step)))
        if n*n > settings().topology.max_grid_cells:
            raise ValueError("Aperture quadrature exceeds the measurement budget")
        i,j = np.tril_indices(n)
        x,y = j,n-1-i
        lower = a + ((x+1/3)/n)[:,None]*u + ((y+1/3)/n)[:,None]*v
        upper = x+y < n-1
        other = a + ((x[upper]+2/3)/n)[:,None]*u + ((y[upper]+2/3)/n)[:,None]*v
        yield np.vstack((lower,other)), area/(n*n)


def segment_hits(mesh, starts, ends):
    """Which finite access segments enter a closed surface, including enclosed segment starts."""
    hits=np.zeros(len(starts),bool)
    if not len(starts) or not len(mesh.faces):
        return hits
    lo,hi=mesh.points.min(0),mesh.points.max(0)
    active=np.flatnonzero(((np.maximum(starts,ends)>=lo)&(np.minimum(starts,ends)<=hi)).all(axis=1))
    if not len(active):
        return hits
    poly=as_poly(mesh)
    hits[active]=inside_material(starts[active],[poly])
    locator=vtkStaticCellLocator()
    locator.SetDataSet(poly)
    locator.BuildLocator()
    t,sub,face=reference(0.),reference(0),reference(0)
    point,uvw,cell=[0.]*3,[0.]*3,vtkGenericCell()
    for i in active[~hits[active]]:
        hits[i]=bool(locator.IntersectWithLine(starts[i],ends[i],0.,t,point,uvw,sub,face,cell))
    return hits


def opening_loss(ext, mouth, delta, old, candidate, context, pitch, step, own):
    normal=np.asarray(mouth.normal,dtype=float)
    normal=normal/np.linalg.norm(normal)
    faces=ext.faces[mouth.triangles]
    cap=ext.points[np.unique(faces)]
    far=max(0.,(delta.points@normal).max()-(cap@normal).min()+pitch) if own else pitch/2
    near=0. if own else -pitch/2
    # Include the one-cell interpolation neighborhood of the changed triangles.
    overlap_lo=delta.points.min(0)-pitch
    overlap_hi=delta.points.max(0)+pitch
    start_cap,end_cap=cap+near*normal,cap+far*normal
    if np.any(np.maximum(start_cap.max(0),end_cap.max(0))<overlap_lo) or np.any(np.minimum(start_cap.min(0),end_cap.min(0))>overlap_hi):
        return None
    aperture, newly_blocked = 0., 0.
    for samples,weight in opening_samples(ext.points,faces,normal,step):
        aperture+=len(samples)*weight
        starts,ends=samples+near*normal,samples+far*normal
        active=((np.maximum(starts,ends)>=overlap_lo)&(np.minimum(starts,ends)<=overlap_hi)).all(axis=1)
        starts,ends=starts[active],ends[active]
        in_new=segment_hits(candidate,starts,ends)
        if not in_new.any():
            continue
        starts,ends=starts[in_new],ends[in_new]
        open_before=~segment_hits(old,starts,ends)
        for mesh in context:
            ids=np.flatnonzero(open_before)
            if not len(ids):
                break
            open_before[ids] &= ~segment_hits(mesh,starts[ids],ends[ids])
        newly_blocked+=int(open_before.sum())*weight
    if aperture<=0:
        raise ValueError("A declared aperture has no measurable projected area")
    return dict(aperture_mm2=aperture*1e6,newly_blocked_mm2=newly_blocked*1e6,
                fraction=newly_blocked/aperture)


def measure(owner, incident, delta, old, candidate, selected, prepared, pitch, offset):
    """Measure the new material of the actual candidate in its bounded interpolation neighborhood."""
    step=min(pitch,offset)
    low,high=delta.points.min(0)-pitch,delta.points.max(0)+pitch
    while True:
        base=np.floor(low/step)
        shape=tuple((np.ceil(high/step)-base).astype(int))
        if np.prod(shape,dtype=object)>settings().topology.max_grid_cells:
            raise ValueError("Bridge volume quadrature exceeds the measurement budget")
        origin=(base+.5)*step
        def occupied(surface):
            return inside_grid(as_poly(surface),origin,shape,step) if overlaps_box(surface,low,high) else np.zeros(shape,bool)
        added=occupied(candidate)&~occupied(old)
        count=int(added.sum())
        if count:
            break
        step/=2
    overlap=np.zeros(shape,bool)
    interactions=[]
    openings=[]
    for name in sorted(prepared):
        fit=prepared[name]
        if fit is None:
            continue
        ext=selected[name]
        for index,mouth in enumerate(fit.apertures):
            context=[m.surface for n,m in prepared.items() if m is not None and n!=owner]
            info=opening_loss(ext,mouth,delta,old,candidate,context,pitch,step,name==owner)
            if info is not None:
                openings.append(dict(owner=name,index=index,**info))
        assembly=fit.diagnostics.get("assembly")
        solids=[]
        if name!=owner:
            solids.append(("material",name,fit.surface,None))
        elif assembly:
            for part in assembly["parts"]:
                material=mesh_part(fit.surface,part["material_faces"])
                if part["id"] not in incident:
                    solids.append(("part",part["id"],material,None))
                elif part["topology"]!="solid":
                    solids.append(("cavity",part["id"],mesh_part(ext,part["exterior_faces"]),material))
            for joint in assembly["joints"]:
                if "attachment" in joint:
                    solids.append(("attachment",joint["parent"]+"/"+joint["child"],mesh_part(fit.surface,joint["attachment"]["material_faces"]),None))
        for kind,feature,outer,exclude in solids:
            if not overlaps_box(outer,low,high):
                continue
            inside=added & occupied(outer)
            if exclude is not None:
                inside &= ~occupied(exclude)
            hits=int(inside.sum())
            if hits:
                interactions.append(dict(owner=name,feature=kind,id=feature,overlap_mm3=hits*step**3*1e9))
                overlap|=inside
    volume=count*step**3*1e9
    return dict(resolution_mm=step*1000,added_mm3=volume,overlap_mm3=int(overlap.sum())*step**3*1e9,
                penetration_fraction=int(overlap.sum())/count,
                opening_fraction=max((a["fraction"] for a in openings),default=0.),
                material=interactions,openings=openings)
