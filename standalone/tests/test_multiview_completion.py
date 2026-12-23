"""Camera correspondence, independent material choices and verified handoff tests."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from wrist_reconstruction.assembly.evidence import prepare_evidence
from wrist_reconstruction.hierarchy.association import ObjectFit
from wrist_reconstruction.hierarchy.crops import match_regions, regions
from wrist_reconstruction.hierarchy.decisions import verify_scene
from wrist_reconstruction.hierarchy.geometry import Lattice
from wrist_reconstruction.hierarchy.joins import wrist_supported
from wrist_reconstruction.hierarchy.scene import choose, scene_search, volume_terms
from wrist_reconstruction.hierarchy.whole import Whole
from wrist_reconstruction.settings import settings


class MultiView(TestCase):
    def setUp(self):
        self.cam = {side:dict(depth=np.zeros((41,61)), T=np.eye(4),
                    K=np.array([[100.,0,30],[0,100.,20],[0,0,1]]), masks={})
                    for side in ("left_wrist","right_wrist","head")}
        self.margins = {side:dict(margin_px=1.,depth_margin_mm=2.) for side in self.cam}
        self.left = np.zeros((41,61),bool)
        self.left[10:30,10:26]=True
        self.right=np.fliplr(self.left)
        self.points=np.array([[-.15,0,1],[.15,0,1]])

    def test_one_region_in_either_direction_matches_two_without_double_assignment(self):
        for side in self.cam:
            pieces={s:[self.left,self.right] for s in self.cam}
            pieces[side]=[self.left|self.right]
            groups=match_regions(pieces,self.cam,self.points)
            self.assertEqual(len(groups),1)
            for bits in groups[0][1].values():
                np.testing.assert_array_equal(bits,self.left|self.right)

    def test_separate_cross_view_groups_stay_separate(self):
        pieces={s:[self.left,self.right] for s in self.cam}
        groups=match_regions(pieces,self.cam,self.points)
        self.assertEqual(len(groups),2)
        for (_,views),mask in zip(groups,[self.left,self.right]):
            self.assertEqual(list(views),list(self.cam))
            for bits in views.values():
                np.testing.assert_array_equal(bits,mask)

    def test_watershed_never_drops_detached_pixels(self):
        mask=self.left.copy()
        mask[9,45]=True
        np.testing.assert_array_equal(sum(regions(mask,3)),mask)

    def test_three_supporting_cameras_do_not_veto_one_another(self):
        for view in self.cam.values():
            view["masks"]["a"]=self.left
        eyes=prepare_evidence(self.cam,"a",self.margins)
        np.testing.assert_array_equal(wrist_supported(self.points,eyes,.001),[True,False])

    def test_supported_interior_and_empty_space_are_distinguished(self):
        core=np.arange(12)
        front=core[:4]
        self.assertEqual(volume_terms(core,core[4:],core,0.),(0.,0.))
        self.assertGreater(volume_terms(front,front[:0],core,0.)[1],0.)
        self.assertGreater(volume_terms(np.arange(14),np.arange(4,14),core,0.)[0],0.)

    def test_tie_order_and_connected_precedence(self):
        scores=dict(x=dict(connected=False,reward=0.),y=dict(connected=True,reward=-.1),
                    z=dict(connected=True,reward=-.1))
        self.assertEqual(choose(scores),"y")
        self.assertEqual(choose({}),"retained_visible")

    def test_independent_opposite_winners_and_tamper_detection(self):
        grid=object.__new__(Lattice)
        grid.pitch=.01
        grid.shape=(61,41,9)
        grid.base=np.array([-30,-20,96])
        def body(start):
            idx=np.mgrid[start:start+7,17:24,2:7].reshape(3,-1)
            return np.ravel_multi_index(idx,grid.shape)
        a,b=body(11),body(42)
        for view in self.cam.values():
            view["masks"]=dict(a=self.left,b=self.right)
        eyes={n:prepare_evidence(self.cam,n,self.margins) for n in ("a","b")}
        # In one owner the independent evidence restores a disconnected observation.
        # In the other the independent offer is fragmented and must lose.
        fits={n:ObjectFit(n,"identity",{},v,{}, {},0.) for n,v in
              (("a",a[[0,-1]]),("b",b))}
        whole={n:Whole((),None,v,v) for n,v in (("a",a),("b",b[[0,-1]]))}
        instances={n:dict(topology=dict(type="solid"),connectivity="continuous",
                          representation="compound") for n in fits}
        cfg=settings().hierarchy
        bank={}
        opts={k:np.empty(0,int) for k in ("raw","hull","routed","section","thin")}
        with patch("wrist_reconstruction.hierarchy.scene.hidden_options",return_value=(opts,[])):
            visible,filled,decision=scene_search(fits,[],instances,self.cam,eyes,grid,{},cfg,2,
                                                candidate_bank=bank,whole=whole)
        for n in fits:
            bank[n+"/visible"]=visible[n]
            bank[n+"/inferred"]=np.setdiff1d(filled[n],visible[n])
        self.assertEqual([decision["by_owner"][n]["selected"] for n in fits],["whole_mask","visible"])
        verify_scene(decision,cfg,bank,owners=set(fits))
        tampered=deepcopy(decision)
        tampered["by_owner"]["b"]["selected"]="whole_mask"
        with self.assertRaisesRegex(ValueError,"winner"):
            verify_scene(tampered,cfg,bank)
        bank["offer/a/whole_mask/front"]=np.array([1])
        with self.assertRaisesRegex(ValueError,"changed"):
            verify_scene(decision,cfg,bank)

    def test_only_protected_templates_do_not_require_a_residual_winner(self):
        cfg=settings().hierarchy
        observed,material,decision=scene_search({},[],{},self.cam,{},object(),{},cfg,1)
        self.assertEqual((observed,material),({},{}))
        verify_scene(decision,cfg,{},owners=set())

    def test_actual_material_pairs_use_geometry_instead_of_a_shared_view(self):
        from wrist_reconstruction.hierarchy.verification import material_intersections
        from wrist_reconstruction.assembly.fitting import template
        from wrist_reconstruction.surfaces import Surface
        box=template("box",8)
        a=Surface(box.points*.01,box.faces)
        b=Surface(a.points+[0.,0.,.1],box.faces)
        c=Surface(a.points*.5,box.faces)
        checks=material_intersections(dict(a=a,b=b,c=c))
        self.assertEqual([v["result"] for v in checks],["separate","contact_or_overlap","separate"])

    def test_only_solid_connected_proposal_can_fill_enclosed_voids(self):
        from wrist_reconstruction.hierarchy.whole import solid_completion
        grid=object.__new__(Lattice)
        grid.pitch=.01
        grid.shape=(13,13,13)
        grid.base=np.array([-6,-6,94])
        cells=np.zeros(grid.shape,bool)
        cells[2:11,2:11,2:11]=True
        cells[6,6,6]=False
        cells[4,4,:]=False
        empty=np.empty(0,np.int64)
        fill=solid_completion("a",np.flatnonzero(cells),{},grid,empty,{},{})
        self.assertEqual(list(fill),[np.ravel_multi_index([6,6,6],grid.shape)])
        reserved=solid_completion("a",np.flatnonzero(cells),{},grid,fill,{},{})
        self.assertFalse(len(reserved))

    def test_body_alternative_preserves_full_evidence_and_resolves_ties_in_grid_order(self):
        from wrist_reconstruction.hierarchy.whole import dominant_body
        grid=object.__new__(Lattice)
        grid.shape=(8,8,8)
        islands=np.array([1,2,3,11,137,138,139,147],np.int64)
        original=islands.copy()
        np.testing.assert_array_equal(dominant_body(islands,grid),original[:4])
        np.testing.assert_array_equal(islands,original)
        np.testing.assert_array_equal(dominant_body(islands[:0],grid),islands[:0])

    def test_template_keeps_its_independent_envelope_without_becoming_a_solid(self):
        from wrist_reconstruction.hierarchy.whole import retain
        core=np.array([2,4,5])
        band=np.arange(7)
        bank={}
        meta=retain({"opening":Whole((),None,core,band,protected=True)},{"opening":self.cam},bank)
        self.assertEqual(meta["opening"]["cameras"],list(self.cam))
        self.assertEqual(meta["opening"]["strict_cells"],3)
        self.assertEqual(meta["opening"]["registered_cells"],7)
        cfg=settings().hierarchy
        _,_,decision=scene_search({},[],{},self.cam,{},object(),{},cfg,1)
        decision["whole_evidence"]=meta
        verify_scene(decision,cfg,bank)
        bank["whole/opening/strict"]=core+1
        with self.assertRaisesRegex(ValueError,"changed frozen envelope"):
            verify_scene(decision,cfg,bank)
