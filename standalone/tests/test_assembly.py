"""Reconstruct a calibrated two-link hinge and check the whole original wrist silhouettes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from wrist_reconstruction.assembly.contract import validate
from wrist_reconstruction.assembly.fitting import fit_part, joined, template
from wrist_reconstruction.assembly.workflow import assemble_material, describe_joints
from wrist_reconstruction.observation.occlusion import OcclusionTrialConstraint
from wrist_reconstruction.raster import projected_front_depth
from wrist_reconstruction.review_index import write_review_index
from wrist_reconstruction.rgbd import project
from wrist_reconstruction.surfaces import Surface


class AssemblyTest(unittest.TestCase):
    def test_articulated_capture(self):
        sides=["left_wrist","right_wrist"]
        views={}
        for i,s in enumerate(sides):
            T=np.eye(4);T[0,3]=.075*i
            views[s]={"T":T,"K":np.array([[400,0,120],[0,400,80],[0,0,1.]]),
                      "depth":np.zeros((160,240)),"masks":{}}
        unit=template("box",16)
        parts=[]; truth=[]
        for i,mid in enumerate(([-.03,0.,.5],[.03,0.,.5])):
            mesh=Surface(unit.points*[.03,.024,.01]+mid,unit.faces);truth.append(mesh)
            polygons={s:cv2.convexHull(np.rint(project(v,mesh.points)[0]).astype(np.int32))[:,0,:].tolist()
                      for s,v in views.items()}
            parts.append(dict(id=f"link{i}",shape="box",outlines=polygons,opening_indices=[]))
        for s,v in views.items():
            v["masks"]["fixture"]=np.isfinite(projected_front_depth(v,joined(truth)))
        axis=np.array([[0,0,.5],[0,.02,.5]])
        hinge=dict(parent="link0",child="link1",type="revolute",
                   axis_pixels={s:project(v,axis)[0].astype(int).tolist() for s,v in views.items()})
        assembly=dict(parts=parts,joints=[hinge])
        validate(assembly, {s:(240,160) for s in sides})
        poses={p["id"]:np.eye(4) for p in parts}
        poses["link0"][0,3]=-.03;poses["link1"][0,3]=.03
        joints=describe_joints(assembly,poses,views)
        self.assertEqual(joints[0]["axis_status"],"stereo_estimate")
        np.testing.assert_allclose(joints[0]["axis_parent"],[0,1,0],atol=1.e-6)
        np.testing.assert_allclose(joints[0]["origin_parent_m"],[.03,0,.5],atol=1.e-6)
        constraints={s:OcclusionTrialConstraint.prepare(v,"fixture",0,.001,"depth") for s,v in views.items()}
        fits=[fit_part("fixture",p,views,Surface.empty(),[],constraints) for p in parts]
        ext,material=assemble_material(parts,fits,views,{"type":"solid"},{},1,joints,None)
        self.assertEqual(material.diagnostics["assembly"]["shape"],"articulated")
        self.assertEqual(material.diagnostics["assembly"]["parts"][-1]["material_faces"][1],len(material.surface.faces))
        for s,v in views.items():
            mask=v["masks"]["fixture"]; seen=np.isfinite(projected_front_depth(v,ext))
            self.assertGreater((mask & seen).sum()/(mask | seen).sum(),.85)
        hinge["type"]="prismatic"
        self.assertEqual(describe_joints(assembly,poses,views)[0]["type"],"prismatic")
        hinge["axis_pixels"]["right_wrist"]=[]
        self.assertEqual(describe_joints(assembly,poses,views)[0]["axis_status"],"unlocalized")
        hinge["child"]="link0"
        with self.assertRaises(ValueError):
            validate(assembly,{s:(240,160) for s in sides})

    def test_open_bowl_has_a_material_rim_and_solid_handle(self):
        from wrist_reconstruction.settings import settings
        from wrist_reconstruction.material.shell import as_poly, manifold
        axis = np.diag([1.,-1.,-1.])
        pose = np.eye(4)
        pose[:3,:3] = axis
        pose[:3,3] = [0,0,.5]
        shape = template("bowl",16)
        radii = np.array([.04,.04,.018])
        bowl = Surface((shape.points*radii)@axis.T+pose[:3,3],shape.faces)
        grip_pose = np.eye(4)
        grip_pose[:3,3] = [.07,0,.51]
        grip = template("box",16)
        grip_axes = np.array([.032,.006,.003])
        grip = Surface(grip.points*grip_axes+grip_pose[:3,3],grip.faces)
        wrist = {"T":np.eye(4),"K":np.array([[400,0,120],[0,400,80],[0,0,1.]]),
                 "depth":np.zeros((160,240))}
        views={"left_wrist":wrist,"right_wrist":wrist}
        parts=[dict(id="handle",shape="box",opening_indices=[]),dict(id="scoop",shape="bowl",opening_indices=[0])]
        mouth=dict(region="rim",direction=[0.,0.,-1.],pixels={"left_wrist":[120,80]})
        policy={k:v for k,v in settings().topology.items() if v is not None}
        _, result = assemble_material(parts,[(grip,grip_pose,grip_axes),(bowl,pose,radii)],views,
                                     {"type":"hollow","openings":[mouth]},policy,1.,
                                     [dict(type="fixed",parent="handle",child="scoop")],None)
        self.assertEqual(result.diagnostics["through_openings"],1)
        self.assertTrue(manifold(as_poly(result.surface)))
        design=result.diagnostics["assembly"]["parts"]
        self.assertEqual([p["topology"] for p in design],["solid","open_hollow"])
        self.assertEqual(design[0]["material_faces"],[0,len(grip.faces)])
        self.assertGreater(projected_front_depth(wrist,result.surface)[80,120],.5)

        # Place an attached strip across the marker while leaving a visible mouth.
        blocked_pose = grip_pose.copy()
        blocked_pose[:3,3] = [0.,0.,.48]
        strip = Surface(grip.points-grip_pose[:3,3]+blocked_pose[:3,3],grip.faces)
        trial = (parts, [(strip,blocked_pose,grip_axes),(bowl,pose,radii)], views,
                 {"type":"hollow","openings":[mouth]}, policy, 1.,
                 [dict(type="fixed",parent="handle",child="scoop")], None)
        with self.assertRaisesRegex(ValueError, "obscures"):
            assemble_material(*trial)
        _, partial = assemble_material(*trial, retain_partial=True)
        self.assertEqual(partial.diagnostics["through_openings"],1)
        conflict = partial.diagnostics["opening_conflicts"][0]
        self.assertEqual(conflict["camera"],"left_wrist")
        self.assertGreater(conflict["gap_px"],policy["anchor_tolerance_px"])

    def test_declared_fixed_gap_grades_visible_contradiction_and_preserves_material(self):
        from wrist_reconstruction.assembly.attachments import attach
        unit=template("box",16)
        axes=np.array([.015,.009,.009])
        pieces=[];fits=[];parts=[]
        for i,x in enumerate((-.03,.03)):
            pose=np.eye(4);pose[:3,3]=[x,0,.5]
            m=Surface(unit.points*axes+pose[:3,3],unit.faces)
            pieces.append(m);fits.append((m,pose,axes));parts.append(dict(id=str(i),shape="box",opening_indices=[]))
        wrist={"T":np.eye(4),"K":np.array([[400,0,120],[0,400,80],[0,0,1.]]),"depth":np.zeros((160,240))}
        mask=np.isfinite(projected_front_depth(wrist,joined(pieces)))
        views={s:dict(wrist,masks={"part":mask.copy()}) for s in ("left_wrist","right_wrist")}
        edge=dict(type="fixed",parent="0",child="1")
        margin={s:{"margin_px":0.0} for s in views}
        losses = []
        for connected in (False,True):
            if connected:
                for v in views.values():v["masks"]["part"][70:91,95:146]=True
            fields={s:OcclusionTrialConstraint.prepare(v,"part",0,.001,"depth") for s,v in views.items()}
            proposals = []
            links,edges=attach(parts,pieces,fits,[edge],views,"part",fields,margin,routes=proposals)
            self.assertTrue(links)
            self.assertEqual(edges[0]["attachment_status"],"inferred_connection")
            costs=proposals[0]["routes"]["fitted"]
            losses.append(min(v["loss"] for v in costs))
        self.assertGreater(losses[0],losses[1])

    def test_review_paths_preserve_exterior_and_material(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ("scene.png","meshes.png","diagnostic_scene.png","exported_meshes.png"):
                (root/name).write_text(name)
            write_review_index(root,"partial")
            write_review_index(root,"partial")
            self.assertEqual((root/"04_exterior_scene.png").read_text(),"scene.png")
            self.assertEqual((root/"meshes.png").resolve().name,"10_exported_meshes.png")
            self.assertEqual((root/"scene.png").resolve().name,"09_exported_scene.png")
            self.assertNotIn("06_openings.png",(root/"00_REVIEW.md").read_text())
