"""Regression cases for a local bridge, topology protection and reversible Stage 03 decisions."""
from copy import deepcopy
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from wrist_reconstruction.assembly.evidence import prepare_evidence
from wrist_reconstruction.assembly.fitting import template
from wrist_reconstruction.assembly.material import compound_material, shell_groups
from wrist_reconstruction.hierarchy.decisions import verify_bridges
from wrist_reconstruction.hierarchy.geometry import Lattice
from wrist_reconstruction.hierarchy.sightlines import prepare_sightlines
from wrist_reconstruction.hierarchy.wrap_bridges import opportunities, refine, assemble_link
from wrist_reconstruction.hierarchy.wrap_geometry import cells_in, unchanged_faces
from wrist_reconstruction.material.admission import MaterialFit
from wrist_reconstruction.observation.visibility import SIDES
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import Surface


class SceneWrapBridges(unittest.TestCase):
    def setUp(self):
        self.grid = lattice = object.__new__(Lattice)
        lattice.pitch, lattice.base, lattice.shape = .002, np.array([-12,-8,190]), (25,17,17)
        def block(xs):
            ijk=np.array(np.meshgrid(xs,np.arange(6,11),np.arange(6,11),indexing="ij")).reshape(3,-1)
            return np.ravel_multi_index(ijk,lattice.shape)
        self.left,self.right = block(np.arange(4,10)),block(np.arange(13,19))
        observed=np.union1d(self.left,self.right)
        self.full=lattice.mesh(block(np.arange(4,19)))
        self.layers={"piece/visible":observed,"piece/inferred":np.empty(0,np.int64)}
        exterior=lattice.mesh(observed)
        self.selected={"piece":exterior}
        self.specs={"piece":{"type":"solid"}}
        self.instances={"piece":{"topology":{"type":"solid"},"connectivity":"continuous","representation":"compound"}}
        self.material={"piece":compound_material(exterior,self.specs["piece"],{}, {})[0]}
        self.report={"objects":{"piece":{"composition":{"connected_regions":2}}}}
        k=np.array([[350,0,40],[0,350,28],[0,0,1.]],float)
        self.views={}
        for i,s in enumerate(SIDES):
            T=np.eye(4); T[0,3]=i*.004
            mask=np.zeros((56,80),bool);mask[19:36,20:57]=True
            self.views[s]={"K":k,"T":T,"depth":np.zeros(mask.shape),"masks":{"piece":mask},
                           "image":np.zeros((*mask.shape,3),np.uint8)}
        margins={s:{"margin_px":1.,"depth_margin_mm":1.} for s in SIDES}
        self.work=SimpleNamespace(lattice=lattice,views=self.views,parts=[],selected={"piece":None},
          eyes={"piece":prepare_evidence(self.views,"piece",margins)},sightlines=prepare_sightlines(self.views,margins))
        self.config=settings().hierarchy.wrap_bridge

    def apply(self):
        return refine(self.work,self.instances,self.specs,self.material,self.selected,self.report,self.layers,
                      self.config,{})

    def verify_acceptance(self):
        receipt,_,_=self.apply()
        row=receipt["owners"]["piece"][0]
        self.assertEqual(row["outcome"],"accepted",row)
        self.assertEqual((row["groups_before"],row["groups_after"]),(2,1))
        self.assertEqual(shell_groups(self.material["piece"].surface),1)
        np.testing.assert_array_equal(self.layers["piece/visible"],np.union1d(self.left,self.right))
        verify_bridges(receipt,self.layers,self.instances,self.instances,self.grid.pitch,self.config)
        tampered=deepcopy(receipt)
        tampered["owners"]["piece"][0]["candidate_ref"]="absent"
        with self.assertRaisesRegex(ValueError,"geometry"):
            verify_bridges(tampered,self.layers,self.instances)
        return row

    def test_accepts_local_join_and_rejects_tampered_geometry_ref(self):
        with patch("wrist_reconstruction.hierarchy.wrap_bridges.wrap_in_worker",return_value=(self.full,None)):
            row=self.verify_acceptance()
        self.assertLess(row["added_cells"],row["wrap_cells"])

    @unittest.skipUnless(find_spec("CGAL"),"optional CGAL binding")
    def test_native_worker_can_win_in_the_normal_refinement(self):
        self.verify_acceptance()

    def test_soft_silhouette_residual_alone_does_not_veto_a_better_bridge(self):
        from wrist_reconstruction.hierarchy.wrap_bridges import compare_wrists
        def residual(*args):
            rows, fronts = compare_wrists(*args)
            rows[SIDES[0]]["new_exterior_px"] += 1
            return rows, fronts
        with patch("wrist_reconstruction.hierarchy.wrap_bridges.wrap_in_worker",return_value=(self.full,None)), \
             patch("wrist_reconstruction.hierarchy.wrap_bridges.compare_wrists",side_effect=residual):
            row = self.verify_acceptance()
        self.assertGreater(row["comparison"]["bridge"]["reward"],row["comparison"]["incumbent"]["reward"])

    def test_required_continuity_precedes_lower_hidden_volume_or_equal_reward(self):
        from wrist_reconstruction.settings import load_settings, use_settings
        for term in ("hidden_volume","penetration"):
            self.setUp()
            weights = {k:float(k==term) for k in settings().hierarchy.scene_reward}
            profile = load_settings(overrides={"hierarchy":{"scene_reward":weights}})
            with self.subTest(term=term), use_settings(profile), \
                 patch("wrist_reconstruction.hierarchy.wrap_bridges.wrap_in_worker",return_value=(self.full,None)):
                receipt,_,_ = self.apply()
                row = receipt["owners"]["piece"][0]
                self.assertEqual(row["reason"],"connectivity_improved")
                scores=row["comparison"]
                self.assertEqual(scores["incumbent"]["reward"]==scores["bridge"]["reward"],term=="penetration")
                verify_bridges(receipt,self.layers,self.instances,weights=weights)
                self.assertEqual(shell_groups(self.material["piece"].surface),1)

    def test_bridge_quality_weights_grade_every_continuous_candidate(self):
        from wrist_reconstruction.hierarchy import bridge_quality
        from wrist_reconstruction.settings import load_settings, use_settings
        for burden in ("opening_obstruction","penetration"):
            for cost_weight in (0.,4.):
                self.setUp()
                weights={k:float(k=="attachment") for k in settings().hierarchy.scene_reward}
                weights["penetration"]=cost_weight if burden=="penetration" else 0.
                opening_weight=cost_weight if burden=="opening_obstruction" else 0.
                profile=load_settings(overrides={"hierarchy":{"scene_reward":weights,"wrap_bridge":{"opening_weight":opening_weight}}})
                self.config=profile.hierarchy.wrap_bridge
                def quantified(*args):
                    measurement=bridge_quality.measure(*args)
                    if burden=="penetration":
                        overlap=measurement["added_mm3"]*.5
                        measurement.update(overlap_mm3=overlap,penetration_fraction=.5,
                                           material=[dict(owner="piece",feature="part",id="other",overlap_mm3=overlap)])
                    else:
                        measurement.update(opening_fraction=.5,openings=[dict(owner="piece",index=0,aperture_mm2=20.,
                                                                              newly_blocked_mm2=10.,fraction=.5)])
                    return measurement
                with self.subTest(burden=burden,cost_weight=cost_weight), use_settings(profile), \
                     patch("wrist_reconstruction.hierarchy.wrap_bridges.wrap_in_worker",return_value=(self.full,None)), \
                     patch("wrist_reconstruction.hierarchy.wrap_bridges.measure",side_effect=quantified):
                    receipt,_,_=self.apply()
                    row=receipt["owners"]["piece"][0]
                    self.assertEqual(row["outcome"],"accepted")
                    self.assertEqual(row["comparison"]["bridge"]["reward"]<row["comparison"]["incumbent"]["reward"],cost_weight>0)
                    self.assertEqual(row["comparison"]["bridge"]["terms"][burden],.5)
                    verify_bridges(receipt,self.layers,self.instances)
                    altered=deepcopy(receipt)
                    altered["owners"]["piece"][0]["quality"]["opening_fraction"]=.25
                    with self.assertRaisesRegex(ValueError,"opening"):
                        verify_bridges(altered,self.layers,self.instances)

    def test_nonlocal_geometry_change_is_detected_at_export_precision(self):
        src=self.selected["piece"]
        copy=Surface(src.points.copy(),src.faces)
        copy.points[0]+=self.grid.pitch
        far=np.array([np.ravel_multi_index((24,16,16),self.grid.shape)])
        self.assertGreater(unchanged_faces(src,copy,far,self.grid)[1],0)

    def test_foreign_geometry_preserves_original_mesh(self):
        # A foreign plate separates the two islands and occupies every candidate route.
        domain=cells_in(self.full,self.grid)
        barrier=domain[(self.grid.indices(domain)[:,0]==11)]
        self.layers["obstacle/visible"]=barrier
        original=self.selected["piece"]
        with patch("wrist_reconstruction.hierarchy.wrap_bridges.wrap_in_worker",return_value=(self.full,None)):
            receipt,_,_=self.apply()
        self.assertEqual(receipt["owners"]["piece"][0]["reason"],"bridge_intersects_protected_geometry")
        self.assertIs(self.selected["piece"],original)
        self.assertFalse(self.layers["piece/inferred"].size)

    def test_direct_route_is_scored_through_a_modeled_neighbor(self):
        domain=cells_in(self.full,self.grid)
        barrier=domain[self.grid.indices(domain)[:,0]==11]
        obstacle=self.grid.mesh(barrier)
        self.selected["neighbor"]=obstacle
        self.material["neighbor"]=MaterialFit(obstacle,[],{})
        self.work.eyes["neighbor"]={}
        self.instances["neighbor"]={"topology":{"type":"solid"},"connectivity":"continuous","representation":"single"}
        self.layers["neighbor/visible"]=np.empty(0,np.int64)
        self.layers["neighbor/inferred"]=np.empty(0,np.int64)
        with patch("wrist_reconstruction.hierarchy.wrap_bridges.wrap_in_worker",return_value=(self.full,None)):
            receipt,_,_=self.apply()
        row=receipt["owners"]["piece"][0]
        self.assertEqual(row["route"],"direct",row)
        self.assertEqual(row["other_routes"]["clearance_first"]["reason"],"bridge_intersects_protected_geometry")
        quality=row["quality"]
        self.assertGreater(quality["penetration_fraction"],0.)
        self.assertLess(quality["penetration_fraction"],1.)
        self.assertEqual(quality["material"][0]["owner"],"neighbor")
        self.assertEqual(row["outcome"],"accepted")
        self.assertGreater(row["comparison"]["bridge"]["terms"]["penetration"],0.)
        self.assertEqual(shell_groups(self.selected["piece"]),1)
        self.assertIn("neighbor",self.material)
        verify_bridges(receipt,self.layers,self.instances)

    def test_wrist_penalty_keeps_connected_material_and_backend_failure_preserves_incumbent(self):
        original=self.material["piece"]
        bad={s:dict(new_conflict_px=int(i==1),lost_witness_px=0,new_exterior_px=0,lost_mask_px=0)
             for i,s in enumerate(SIDES)}
        from wrist_reconstruction.hierarchy.wrap_bridges import compare_wrists
        def conflict(*args):
            return bad,compare_wrists(*args)[1]
        with patch("wrist_reconstruction.hierarchy.wrap_bridges.wrap_in_worker",return_value=(self.full,None)), \
             patch("wrist_reconstruction.hierarchy.wrap_bridges.compare_wrists",side_effect=conflict):
            receipt,_,_=self.apply()
        row=receipt["owners"]["piece"][0]
        self.assertEqual(row["outcome"],"accepted")
        self.assertEqual(row["wrists"][SIDES[1]]["new_conflict_px"],1)
        self.setUp()
        original=self.material["piece"]
        with patch("wrist_reconstruction.hierarchy.wrap_bridges.wrap_in_worker",return_value=(Surface.empty(),"timeout")):
            receipt,_,_=self.apply()
        self.assertEqual(receipt["owners"]["piece"][0]["outcome"],"failed")
        self.assertIs(self.material["piece"],original)
        self.assertFalse(self.layers["piece/inferred"].size)

    def test_one_fixed_edge_in_an_articulated_owner_can_be_repaired(self):
        from wrist_reconstruction.assembly.fitting import joined
        ids=["first","second","swing"]
        extra=np.array(np.unravel_index(self.right,self.grid.shape))
        extra[0]+=5
        third=np.ravel_multi_index(extra,self.grid.shape)
        observed=[self.left,self.right,third]
        pieces=[self.grid.mesh(k) for k in observed]
        offset=0
        parts=[]
        for key,piece,ids3 in zip(ids,pieces,observed):
            stop=offset+len(piece.faces)
            parts.append(dict(id=key,topology="solid",material_faces=[offset,stop],exterior_faces=[offset,stop]))
            self.layers["parts/"+key]=ids3
            offset=stop
        edges=[dict(type="fixed",parent=ids[0],child=ids[1],attachment_status="unresolved"),
               dict(type="revolute",parent=ids[1],child=ids[2],attachment_status="joint_pose_only")]
        self.instances["piece"].update(connectivity="articulated",representation="compound_articulated",assembly={"joints":edges})
        self.work.parts=[SimpleNamespace(local_id=k,key=k) for k in ids]
        self.work.selected["piece"]=SimpleNamespace(choices=dict.fromkeys(ids,True))
        self.selected["piece"]=joined(pieces)
        self.material["piece"]=MaterialFit(self.selected["piece"],[],{"assembly":{"parts":parts,"joints":edges}})
        self.layers["piece/visible"]=np.unique(np.concatenate(observed))
        with patch("wrist_reconstruction.hierarchy.wrap_bridges.wrap_in_worker",return_value=(self.full,None)):
            receipt,_,_=self.apply()
        row,=receipt["owners"]["piece"]
        self.assertEqual(row["outcome"],"accepted",row)
        self.assertEqual(row["site"],ids[:2])
        self.assertEqual(self.material["piece"].diagnostics["assembly"]["joints"][1],edges[1])
        verify_bridges(receipt,self.layers,self.instances,self.instances,self.grid.pitch,self.config)

    def test_fixed_link_only_and_protected_opening(self):
        extent=template("box",12)
        mouth_faces=np.flatnonzero(np.all(np.isclose(extent.points[extent.faces][:,:,2],extent.points[:,2].max()),axis=1))
        mouth=SimpleNamespace(triangles=mouth_faces,normal=np.array([0.,0.,1.]))
        mouth_mesh=MaterialFit(extent,[mouth],{})
        high=Surface(extent.points*.1+[0.,0.,extent.points[:,2].max()+.3],extent.faces)
        from wrist_reconstruction.hierarchy.bridge_quality import opening_loss
        empty=Surface.empty()
        raised=opening_loss(extent,mouth,high,empty,high,[],.04,.02,True)
        self.assertGreater(raised["fraction"],0.)
        self.assertLess(raised["fraction"],1.)
        self.assertIsNone(opening_loss(extent,mouth,high,empty,high,[],.04,.02,False))
        movable=MaterialFit(extent,[],{"assembly":{"joints":[{"type":"revolute","attachment_status":"joint_pose_only"}]}})
        self.assertEqual(opportunities("piece",self.instances["piece"],self.work,movable,self.layers)[0],[])
        edge={"type":"fixed","parent":"a","child":"b","attachment_status":"unresolved"}
        material=MaterialFit(self.selected["piece"],[],{"assembly":{"joints":[edge],"parts":[]}})
        pieces=[self.grid.mesh(self.left),self.grid.mesh(self.right)]
        _,updated=assemble_link(0,pieces,self.full,self.selected["piece"],material)
        self.assertEqual(updated.diagnostics["assembly"]["joints"][0]["attachment"]["source"],"stage03_alpha_wrap")
        self.assertEqual(edge["attachment_status"],"unresolved")
        np.testing.assert_array_equal(material.surface.points,updated.surface.points[:len(material.surface.points)])
        material.diagnostics["assembly"]["joints"][0]["type"]="prismatic"
        with self.assertRaisesRegex(ValueError,"fixed"):
            assemble_link(0,pieces,self.full,self.selected["piece"],material)

    def test_connected_body_receives_a_scored_wrap_and_can_keep_the_original(self):
        from wrist_reconstruction.settings import load_settings, use_settings
        solid = self.grid.mesh(self.left)
        self.layers["piece/visible"]=self.left
        self.selected["piece"]=solid
        self.material["piece"]=compound_material(solid,self.specs["piece"],{}, {})[0]
        weights={k:float(k=="hidden_volume") for k in settings().hierarchy.scene_reward}
        profile=load_settings(overrides={"hierarchy":{"scene_reward":weights}})
        with use_settings(profile),patch("wrist_reconstruction.hierarchy.wrap_bridges.wrap_in_worker",
                                         return_value=(self.full,None)) as worker:
            receipt,_,_=self.apply()
            worker.assert_called_once()
            self.assertAlmostEqual(worker.call_args.args[2],6*self.grid.pitch)
            record=receipt["surfaces"]["piece"]
            self.assertEqual(record["selected"],"incumbent")
            self.assertEqual(set(record["candidates"]),{"incumbent","wrap"})
            self.assertIs(self.selected["piece"],solid)
            verify_bridges(receipt,self.layers,self.instances,self.instances,self.grid.pitch,self.config)
            broken=deepcopy(receipt)
            broken["surfaces"]["piece"]["selected"]="wrap"
            with self.assertRaisesRegex(ValueError,"choice"):
                verify_bridges(broken,self.layers,self.instances,self.instances,self.grid.pitch,self.config)

    def test_connected_open_body_is_never_whole_wrapped(self):
        self.instances["piece"]["topology"]["type"]="open_hollow"
        with patch("wrist_reconstruction.hierarchy.wrap_bridges.wrap_in_worker") as worker:
            self.apply()
            worker.assert_not_called()

    def test_fitted_single_solid_gets_a_real_comparison(self):
        solid=self.grid.mesh(self.left)
        self.instances["piece"]["representation"]="single"
        self.layers["piece/visible"]=self.left
        self.selected["piece"]=solid
        self.material["piece"]=compound_material(solid,self.specs["piece"],{}, {})[0]
        incumbent=self.material["piece"].surface
        with patch("wrist_reconstruction.hierarchy.wrap_bridges.wrap_in_worker",
                   return_value=(self.full,None)) as worker:
            receipt,_,_=self.apply()
        self.assertIs(worker.call_args.args[1],incumbent)
        self.assertEqual(set(receipt["surfaces"]["piece"]["candidates"]),{"incumbent","wrap"})
        verify_bridges(receipt,self.layers,self.instances,self.instances,self.grid.pitch,self.config)

    def test_whole_surface_can_win_and_protected_entrances_remain_open(self):
        from wrist_reconstruction.hierarchy.surface_wrap import winner
        trial=dict(groups=1,shared_cells=0,quality=dict(overlap_mm3=0.,opening_fraction=0.),
                   candidates=dict(incumbent=dict(reward=-.5),wrap=dict(reward=-.2)))
        self.assertEqual(winner(trial),"wrap")
        trial["quality"]["opening_fraction"]=.1
        self.assertEqual(winner(trial),"incumbent")
        trial["quality"]["opening_fraction"]=0.
        trial["candidates"]["wrap"]["reward"]=-.5
        self.assertEqual(winner(trial),"incumbent")
