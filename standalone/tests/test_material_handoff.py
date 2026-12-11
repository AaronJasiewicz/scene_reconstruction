"""Regression cases for identity, local repair, depth-only wrists and metric delivery."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from wrist_reconstruction.hierarchy.association import retry_parts
from wrist_reconstruction.hierarchy.contract import attributes, prepare
from wrist_reconstruction.hierarchy.geometry import Lattice
from wrist_reconstruction.hierarchy.joins import supported_joins
from wrist_reconstruction.hierarchy.parts import Candidate
from wrist_reconstruction.hierarchy.recovery import recover_single
from wrist_reconstruction.hierarchy.scene import sites
from wrist_reconstruction.hierarchy.sightlines import Sightline, conflicts
from wrist_reconstruction.observation.visibility import SIDES
from wrist_reconstruction.semantics.annotations import response_schema
from wrist_reconstruction.semantics.cache import frozen_request
from wrist_reconstruction.assembly.evidence import prepare_evidence


def view():
    return dict(masks={},depth=np.ones((31,31)),K=np.array([[100,0,15],[0,100,15],[0,0,1.]]),T=np.eye(4))


def owner():
    observation=dict(box=[4,4,22,22],positive=[[12,12]],negative=[],visibility="visible")
    return dict(topology={"type":"solid"},views={s:observation.copy() for s in SIDES},depth="raw",
                families=["cylinder","tapered_cylinder"],representation="single",reason="Straight visible contour",
                connectivity="continuous",relevance=["target"])


class MaterialHandoffTests(unittest.TestCase):
    def setUp(self):
        self.margin=dict(margin_px=1.,depth_margin_mm=5.)
        self.sizes={s:(31,31) for s in SIDES}
        self.bands={s:1. for s in SIDES}

    def test_incompatible_representation_and_unanchored_pool_rejected_at_input(self):
        row=owner()
        with self.assertRaisesRegex(ValueError,"representation"):
            prepare({"item":{**row,"representation":"compound"}},self.sizes,self.bands)
        outlines={s:[[5,5],[11,7],[7,14]] for s in SIDES}
        pooled=dict(row,representation="compound",visible_regions=[dict(id="r",anchor=None,outlines=outlines)])
        with self.assertRaisesRegex(ValueError,"physical owner"):
            prepare({"group":pooled},self.sizes,self.bands)
        pooled["visible_regions"][0]["anchor"]="piece"
        items,_=prepare({"group":pooled},self.sizes,self.bands)
        self.assertEqual(list(items),["piece"])
        self.assertEqual(attributes(items["piece"]),dict(representation="compound",design="solid",connectivity="continuous",openings=0))
        pooled["representation"]="single"
        items,_=prepare({"group":pooled},self.sizes,self.bands)
        self.assertEqual(attributes(items["piece"])["representation"],"single")
        self.assertNotIn("assembly",items["piece"])

    def test_invalid_cached_hierarchy_replaced_once_and_bad_reply_never_cached(self):
        import os
        with TemporaryDirectory() as d, patch.dict(os.environ,{"XDG_CACHE_HOME":d}):
            root=Path(d)
            for s in SIDES:
                (root/s).mkdir()
                (root/s/"rgb.png").write_bytes(b"frozen")
            visual=owner()
            visual.update(assembly=None,mask_group=None,visible_regions=[],paired_ends=None,id="item")
            options=dict(guidance="",capture={},scene={"transforms":{}},schema=response_schema(hierarchy=True),
                         validate=lambda rec:prepare(rec,self.sizes,self.bands))
            with patch("wrist_reconstruction.semantics.cache.inspect.getsource",return_value="test reader"), \
                 patch("wrist_reconstruction.semantics.cache.request_objects",return_value={"objects":[visual]}) as request:
                def run(): return frozen_request(root,self.sizes,"test","model",1,**options)
                self.assertEqual(run()[1],"visual_request")
                target=next(root.glob("wrist_reconstruction/two_view_decisions/*.json"))
                cached=json.loads(target.read_text())
                cached["item"]["representation"]="compound"
                target.write_text(json.dumps(cached))
                self.assertEqual(run()[1],"visual_request")
                self.assertEqual(run()[1],"cached_visual_request")
                self.assertEqual(request.call_count,2)
                target.write_text(json.dumps(cached))
                request.return_value={"objects":[dict(visual,representation="compound")]}
                with self.assertRaisesRegex(ValueError,"representation"):
                    run()
                self.assertFalse(target.exists())
                self.assertEqual(request.call_count,3)

    def test_depth_only_free_foreign_hidden_dropout_and_offscreen(self):
        side=SIDES[1]
        wrist=view()
        wrist["masks"]["other"]=np.ones((31,31),bool)
        def votes():
            line=Sightline(wrist,self.margin)
            xyz=np.array([[0,0,.7],[0,0,1.],[0,0,1.3],[3,0,.7]])
            return conflicts({side:line},{}, "item",xyz,0.).tolist()
        self.assertEqual(votes(),[True,True,False,False])
        wrist["depth"][14:17,14:17]=0.
        self.assertEqual(votes(),[False]*4)
        wrist["depth"][15,15]=1.
        self.assertEqual(votes(),[False]*4)

    def test_negative_only_alternate_nominates_only_affected_crop(self):
        s=SIDES[0]
        wrist=view()
        native=np.zeros((31,31),bool);native[8:21,8:21]=True
        wrist["masks"]["item"]=native
        e=prepare_evidence({s:wrist},"item",{s:self.margin})[s]
        wrong=native.copy();wrong[13:17,24:27]=True
        front=np.where(wrong,.7,np.inf)
        a=SimpleNamespace(key="a",masks={s:wrong},alternate={s:native})
        b=SimpleNamespace(key="b",masks={s:native},alternate={s:native})
        fit=SimpleNamespace(owner="item",fronts={s:front},choices={"a":object(),"b":object()})
        b.masks[SIDES[1]]=native
        b.alternate[SIDES[1]]=native
        a.masks[SIDES[1]]=native
        a.alternate[SIDES[1]]=native
        changed={}
        self.assertEqual(retry_parts([a,b],{"item":fit},{"item":{s:e}},changed_wrists=changed),[a])
        self.assertEqual(changed,{"a":[s]})

    def test_no_bridge_across_a_measured_gap_and_no_lost_cell_indices(self):
        lattice=object.__new__(Lattice);lattice.shape=(7,3,3);lattice.base=np.zeros(3,int);lattice.pitch=.01
        ids=lambda xs: np.ravel_multi_index((xs,np.ones(len(xs),int),np.ones(len(xs),int)),lattice.shape)
        tips=ids([1,5]);corridor=ids([2,3,4])
        np.testing.assert_array_equal(supported_joins(tips,corridor,lattice),corridor)
        self.assertFalse(supported_joins(tips,ids([2,4]),lattice).size)
        with self.assertRaisesRegex(ValueError,"lattice"):
            lattice.keys(np.array([[.01,.01,.01],[2.,0.,0.]]),require_all=True)

    def test_distinct_parts_with_repeated_local_names_are_considered_for_connectivity(self):
        grid=object.__new__(Lattice);grid.pitch=.001;grid.shape=(10,5,5);grid.base=np.zeros(3,int)
        parts={f"p{i}":SimpleNamespace(local_id="tip") for i in [1,2]}
        choices={key:Candidate("silhouette",np.array([i]),np.array([i]),{},0.) for key,i in zip(parts,[30,60])}
        self.assertEqual(len(sites(SimpleNamespace(choices=choices),parts,{"connectivity":"continuous"},grid)),1)

    def test_a_missing_target_mask_keeps_the_other_wrist_score(self):
        from wrist_reconstruction.assembly.fitting import template
        from wrist_reconstruction.coverage.workers import score_objects
        from wrist_reconstruction.raster import projected_front_depth
        from wrist_reconstruction.surfaces import Surface
        a,b=view(),view()
        box=template("box",8)
        surface=Surface(box.points*.04+[0,0,1.],box.faces)
        a["masks"]["item"]=np.isfinite(projected_front_depth(a,surface))
        decisions,_=score_objects(dict(zip(SIDES,[a,b])),{"worker":{"item":surface}},["item"])
        score=decisions["item"]["scores"]["worker"]
        self.assertEqual(list(score),[SIDES[0]])
        self.assertEqual(score[SIDES[0]]["iou"],1.)

    def test_unused_alternative_cannot_coarsen_existing_work(self):
        v=view()
        intervals=[(np.array([-.02,-.01,.5]),np.array([.02,.01,.51]))]
        alternative=[(np.array([-.12,-.01,.5]),np.array([.2,.01,.55]))]
        old=Lattice(intervals,{"wrist":v},8)
        extended=Lattice(intervals,{"wrist":v},8,reserve=alternative)
        self.assertEqual(old.pitch,extended.pitch)
        pts=np.array([[-.1,0.,.5],[.12,0.,.5]])
        self.assertEqual(len(extended.keys(pts,require_all=True)),2)

    def test_no_metric_seed_cannot_be_substituted_for_a_single_shape(self):
        proposal,note=recover_single("item",owner(),{"type":"solid"},SimpleNamespace(choices={}),
                                     SimpleNamespace(lattice=None),{})
        self.assertIsNone(proposal)
        self.assertEqual(note["result"],"no_metric_seed")
