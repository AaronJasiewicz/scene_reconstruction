"""Cross-stage and failed-evidence regressions for the standalone hierarchical route."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
from wrist_reconstruction.hierarchy import validate_policy
from wrist_reconstruction.hierarchy.audit import check_claims
from wrist_reconstruction.hierarchy.handoff import choice, emit, location, read
from wrist_reconstruction.hierarchy.identity import expand
from wrist_reconstruction.hierarchy.parts import interval, search_parts
from wrist_reconstruction.hierarchy.scene import arbitrate_hidden
from wrist_reconstruction.hierarchy.association import exclusive_partition, ownership
from wrist_reconstruction.hierarchy.transaction import staging
from wrist_reconstruction.settings import settings


SIDES=("left_wrist","right_wrist")


class HierarchicalHandoffs(unittest.TestCase):
    def test_single_explicit_primitive_must_describe_the_whole_object(self):
        from wrist_reconstruction.hierarchy.contract import attributes
        row = dict(representation="single", connectivity="continuous", topology={"type":"solid"},
                   views={}, families=[], assembly={"parts":[{"id":"body","shape":"box"}], "joints":[]})
        self.assertEqual(attributes(row)["representation"],"single")
        row["assembly"]["parts"].append({"id":"handle","shape":"ellipsoid"})
        with self.assertRaisesRegex(ValueError,"representation"):
            attributes(row)

    def test_one_observed_cluster_can_represent_independent_objects(self):
        def patch(key,name,x):
            outline=[[x,8],[x+5,8],[x+5,17],[x,17]]
            return dict(id=key,anchor=name,outlines={s:outline for s in SIDES})
        spec=dict(topology={"type":"solid"},connectivity="continuous",views={s:{} for s in SIDES},
                  visible_regions=[patch("a","first",4),patch("b","second",13),patch("c",None,8)])
        items,_=expand({"foreground":spec},{s:(48,40) for s in SIDES},{s:2. for s in SIDES})
        self.assertEqual(set(items),{"first","second"})
        assigned=[p["id"] for row in items.values() for p in row["region_parts"]]
        self.assertCountEqual(assigned,["a","b","c"])

    def test_distinct_anchors_can_be_monocular(self):
        spec=dict(topology={"type":"solid"},views={},visible_regions=[
            {"id":"p","anchor":"owner","outlines":{"left_wrist":[[3,3],[8,3],[5,7]],"right_wrist":[]}}])
        rows,_=expand({"group":spec},{s:(32,32) for s in SIDES},{s:1 for s in SIDES})
        self.assertEqual(rows["owner"]["views"]["right_wrist"],"occluded")
        self.assertTrue(rows["owner"]["views"]["left_wrist"]["positive"])

    def test_all_physical_anchors_survive_alternative_associations(self):
        a,b,c=[SimpleNamespace(key=k,owner=n,local_id=k) for k,n in (("x","one"),("y","one"),("z","two"))]
        specs={"one":{"topology":{"type":"solid"},"region_parts":[{"id":"x","anchor":"one"},{"id":"y","anchor":"one"}]},
               "two":{"topology":{"type":"solid"},"region_parts":[{"id":"z","anchor":"two"}]}}
        # Even a metric worker with no other geometric evidence keeps both explicit anchors.
        result=ownership([a,b,c],list(specs),{"one":a,"two":c},{},specs,"metric")
        self.assertEqual([p.key for p in result["one"]],["x","y"])
        self.assertEqual([p.key for p in result["two"]],["z"])

    def test_one_baseline_and_one_local_retry_are_the_available_rounds(self):
        cfg=settings().hierarchy
        validate_policy(cfg)
        invalid=SimpleNamespace(**{**cfg.as_dict(),"max_rounds":3})
        with self.assertRaisesRegex(ValueError,"refinement"):
            validate_policy(invalid)

    def test_no_metric_evidence_returns_an_accounted_part(self):
        p=SimpleNamespace(key="p1",owner="owner",masks={})
        grid,pools,records=search_parts([p],{}, {}, {}, {}, settings().hierarchy,1)
        self.assertIsNone(grid)
        self.assertEqual(pools,{"p1":[]})
        self.assertIn("unlocalized",records["p1"])
        self.assertIn("reason",choice(None))

    def test_local_retry_can_establish_first_metric_frame(self):
        from contextlib import ExitStack
        from unittest.mock import patch
        from wrist_reconstruction.hierarchy import workflow
        from wrist_reconstruction.hierarchy.crops import Part
        p=Part("p001","owner","body","group",{})
        fit=SimpleNamespace(score=0.,choices={p.key:None})
        frame=object()
        calls=[(None,{p.key:[]},{p.key:{"unlocalized":"no depth"}}),
               (frame,{p.key:[]},{p.key:{"workers":{},"retained":[]}})]
        with TemporaryDirectory() as d, ExitStack() as stack:
            def stub(name,**kwargs):
                return stack.enter_context(patch.object(workflow,name,**kwargs))
            stub("masked_views",return_value=({},{}))
            stub("load_surfaces",return_value=({},None,None))
            stub("build_parts",return_value=([p],{}))
            stub("prepare_evidence",return_value={})
            numerical=stub("search_parts",side_effect=calls)
            stub("associate",return_value=({"owner":fit},{}))
            stub("retry_parts",return_value=[p])
            stub("crops_sheet");stub("object_sheet")
            stack.enter_context(patch.object(workflow.handoff,"pass_parts",return_value="parts"))
            stack.enter_context(patch.object(workflow.handoff,"pass_objects",return_value="objects"))
            args=SimpleNamespace(case=Path(d),checkpoint=None,device="cpu",workers=1)
            final=workflow.run_visible(args,Path(d),{"owner":{}},{},{"visibility_margins":{}},"platform")
            self.assertIs(final.lattice,frame)
            self.assertEqual(numerical.call_count,2)

    def test_global_partition_retains_disputed_part_once(self):
        def fit(n,method,parts,score):
            return SimpleNamespace(owner=n,method=method,choices=dict.fromkeys(parts),score=score)
        opt={"a":{"identity":fit("a","identity",["x","z"],2),"mask":fit("a","mask",["x"],1)},
             "b":{"identity":fit("b","identity",["y"],1),"mask":fit("b","mask",["y","z"],5)}}
        fit=exclusive_partition(["a","b"],opt,["x","y","z"],1)
        self.assertEqual([*fit["b"].choices],["y","z"])
        self.assertEqual(set(fit["a"].choices),{"x"})

    def test_claims_reject_null_dangling_duplicate_and_omission(self):
        inventory={"a":("g","a"),"b":("g","b")}
        own=lambda a,b:{"a":{"parts":a},"b":{"parts":b}}
        parts={"p":"g"}; candidates={"p":{"r1/raw_band"}}
        check_claims(own({"p":"r1/raw_band"},{}),inventory,parts,candidates)
        for bad in [own({},{}),own({"p":"r2/raw_band"},{}),own({"p":"r1/raw_band"},{"p":"r1/raw_band"}),
                    own({"p":{"reason":"unavailable"}},{})]:
            with self.assertRaises(ValueError):
                check_claims(bad,inventory,parts,candidates)
        with TemporaryDirectory() as d:
            root=Path(d);(root/"hierarchy").mkdir()
            with self.assertRaises(ValueError):
                emit(root,"bad.json","objects",round=1,parent="hierarchy/01_parts_r1.json",next="scene",
                     retry=[],accepted_groups=[],trials={},ownership=own({"p":None},{}))

    def test_contested_hidden_cells_are_unassigned_on_equal_evidence(self):
        lattice=SimpleNamespace(pitch=1.,xyz=lambda ids:np.column_stack((ids,np.zeros((len(ids),2)))))
        owners={"a":np.array([2]),"b":np.array([2])}
        allocated,count=arbitrate_hidden(owners,{"a":np.array([1]),"b":np.array([3])},{"a":{},"b":{}},lattice)
        self.assertEqual(count,1)
        self.assertEqual(sum(map(len,allocated.values())),0)

    def test_failed_attempt_preserves_last_good_record(self):
        with TemporaryDirectory() as d:
            folder=Path(d);out=folder/"run"
            with self.assertRaisesRegex(ValueError,"invalid material") as issue:
                with staging(out,True) as temp:
                    path=Path(temp)/"run"/"hierarchy";path.mkdir(parents=True)
                    (path/"03_scene.json").write_text("{}")
                    raise ValueError("invalid material")
            failure=json.loads((issue.exception.handoff_failure/"failure.json").read_text())
            self.assertEqual(failure["last_completed"],"03_scene.json")
            self.assertFalse(out.exists())

    def test_outside_or_missing_reference_fails_before_read(self):
        with TemporaryDirectory() as d:
            for ref in ("../outside.json","/etc/hosts","absent.json"):
                with self.assertRaises(ValueError):
                    location(Path(d),ref)
