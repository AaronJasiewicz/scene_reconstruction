import unittest
from types import SimpleNamespace
import numpy as np
from wrist_reconstruction.assembly.connectivity import close_resolved_gaps, material_groups, consistent_change
from wrist_reconstruction.assembly.fitting import template
from wrist_reconstruction.semantics.connectivity import validate_connectivity
from wrist_reconstruction.surfaces import Surface


class ConnectivityTests(unittest.TestCase):
    def test_decision_is_per_instance_and_agrees_with_joints(self):
        for label,joints in (("continuous",[]),("articulated",[{"type":"revolute"}])):
            validate_connectivity({"connectivity":label,"assembly":{"joints":joints}},required=True)
        for record in ({},{"connectivity":"articulated"},{"connectivity":"continuous","assembly":{"joints":[{"type":"prismatic"}]}}):
            with self.assertRaises(ValueError):
                validate_connectivity(record,required=True)
        validate_connectivity({},required=False)

    def test_counts_material_contact_across_independent_face_indices(self):
        a=template("box",8)
        move=lambda x: Surface(a.points+[x,0,0],a.faces)
        self.assertEqual(material_groups([a,move(1.75),move(4.5)]),2)

    def test_closing_needs_same_instance_evidence(self):
        shape=(13,13,13)
        volume=np.zeros(shape,bool)
        volume[2:6,3:10,3:10]=True
        volume[7:11,3:10,3:10]=True
        xyz=np.indices(shape).reshape(3,-1).T*.001+[0,0,1]
        grid=SimpleNamespace(xyz=xyz,shape=shape,pitch=.001,evidence=volume.ravel().copy())
        eye=SimpleNamespace(band=2.,view={"K":np.diag([1000.,1000.,1.]),"T":np.eye(4)})
        self.assertIsNone(close_resolved_gaps(grid,volume.ravel(),{"w":eye}))
        grid.evidence[:]=True
        closed,_=close_resolved_gaps(grid,volume.ravel(),{"w":eye})
        self.assertTrue(closed.reshape(shape)[6,6,6])
        self.assertTrue(closed[volume.ravel()].all())

    def test_only_a_fixed_link_can_use_an_unordered_occluder_with_other_view_support(self):
        from wrist_reconstruction.assembly.evidence import WristEvidence
        shape = (21, 21)
        mask = np.zeros(shape, bool)
        mask[9:12, 9:12] = True
        empty = np.zeros_like(mask)
        view = {"T": np.eye(4), "K": np.array([[30.,0,10.],[0,30.,10.],[0,0,1.]]),
                "depth": np.zeros(shape)}
        margin = {"margin_px": 0., "depth_margin_mm": 1.}
        eyes = {s: WristEvidence.from_view(dict(view, masks={"target": region, "other": foreign}), "target", margin)
                for s, region, foreign in (("l",mask,empty),("r",empty,mask))}
        # The right ray intersects a different instance with no usable depth. The
        # same 3D surface projects into the left target mask in this fixture.
        pixel = empty.copy()
        pixel[10,10] = True
        maps = {s: {"raw": empty, "conflict": empty, "unordered": empty} for s in eyes}
        before = ({}, {"l":pixel,"r":empty}, maps)
        after = ({}, {"l":pixel,"r":pixel}, {**maps,"r":{**maps["r"],"unordered":pixel}})
        unit = template("box",8)
        mesh = Surface(unit.points*.1+[0.,0.,1.],unit.faces)
        self.assertFalse(consistent_change(eyes,before,after))
        self.assertTrue(consistent_change(eyes,before,after,fixed_candidate=mesh))
        contradict = {**after[2], "r":{**after[2]["r"],"conflict":pixel}}
        self.assertFalse(consistent_change(eyes,before,(after[0],after[1],contradict),fixed_candidate=mesh))
        eyes["l"].distance[:] = 10
        self.assertFalse(consistent_change(eyes,before,after,fixed_candidate=mesh))
