"""Contract regressions for continuous owners, explicit inference and stable reward ties."""
from copy import deepcopy
from unittest import TestCase
from numpy.testing import assert_array_equal
import numpy as np
from wrist_reconstruction.hierarchy.geometry import Lattice
from wrist_reconstruction.hierarchy.joins import supported_joins
from wrist_reconstruction.hierarchy.owner_completion import verify_completion


class OwnerContinuity(TestCase):
    def setUp(self):
        self.grid = object.__new__(Lattice)
        self.grid.pitch,self.grid.base,self.grid.shape = .01,np.zeros(3,int),(5,5,5)
        def cells(xyz):
            return np.ravel_multi_index(np.asarray(xyz).T,self.grid.shape)
        self.base = cells([(1,2,2),(3,2,2)])
        self.gap = cells([(2,2,2)])
        self.empty=np.empty(0,np.int64)
        self.name="instrument"
        prefix="completion/instrument/"
        self.bank = {prefix+"base":self.base,"instrument/visible":self.base,
                     "instrument/inferred":self.gap}
        options={}
        for label,hyp,groups,evidence in (("incumbent",self.empty,2,0.),
                                           ("shortest",self.gap,1,1.),("wrist_guided",self.gap,1,1.)):
            count=len(hyp)/(len(self.base)+len(hyp))
            self.bank[prefix+label]=hyp
            options[label]=dict(cells_ref=prefix+label,groups=groups,evidence_loss=evidence,
                                added_fraction=count,reward=-(evidence+count))
        self.records={self.name:dict(selected="shortest",candidates=options)}

    def verify(self, records):
        verify_completion(records,self.bank,{self.name},1.,grid=self.grid,
                          instances={self.name:{"connectivity":"continuous"}})

    def test_connected_candidate_wins_then_stable_tie_order(self):
        self.verify(self.records)
        for label in ("incumbent","wrist_guided"):
            altered=deepcopy(self.records)
            altered[self.name]["selected"]=label
            with self.assertRaisesRegex(ValueError,"continuity or reward"):
                self.verify(altered)

    def test_rejects_lost_inferred_cells_or_false_group_count_on_replay(self):
        records=deepcopy(self.records)
        records[self.name]["candidates"]["incumbent"]["groups"]=1
        with self.assertRaisesRegex(ValueError,"differs from the mesh"):
            self.verify(records)
        self.bank["instrument/inferred"]=self.empty
        with self.assertRaisesRegex(ValueError,"lost at handoff"):
            self.verify(self.records)

    def test_finite_conflict_changes_path_without_discarding_an_owner(self):
        allowed=np.concatenate([self.gap,np.ravel_multi_index(([1,2,3],[3,3,3],[2,2,2]),self.grid.shape)])
        allowed=np.sort(allowed)
        cost=np.where(np.isin(allowed,self.gap),100.,1.)
        assert_array_equal(supported_joins(self.base,allowed,self.grid),self.gap)
        chosen=supported_joins(self.base,allowed,self.grid,costs=cost)
        assert_array_equal(chosen,np.setdiff1d(allowed,self.gap))
        assert_array_equal(supported_joins(self.base,self.gap,self.grid,costs=[100.]),self.gap)
