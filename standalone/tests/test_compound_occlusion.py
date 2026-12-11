"""Numerical ray ordering, conditional joins and rigid-material invariants."""
import unittest
import numpy as np
from wrist_reconstruction.assembly.contract import validate
from wrist_reconstruction.assembly.evidence import prepare_evidence, preserves_support, vertex_evidence
from wrist_reconstruction.assembly.material import compound_material
from wrist_reconstruction.assembly.fitting import template, joined
from wrist_reconstruction.surfaces import Surface


class CompoundEvidenceTests(unittest.TestCase):
    def setUp(self):
        target = np.zeros((31,31),bool)
        target[12:19,3:9] = True
        other = np.zeros_like(target)
        other[10:22,16:25] = True
        raw = np.ones(target.shape)
        raw[other] = .7
        self.view = {"masks":{"a":target,"b":other},"depth":raw,
                     "K":np.array([[100,0,15],[0,100,15],[0,0,1.]]),"T":np.eye(4)}
        self.s = "left_wrist"
        self.margin = {self.s:{"margin_px":1.,"depth_margin_mm":5.}}

    def eye(self):
        return prepare_evidence({self.s:self.view},"a",self.margin)[self.s]

    def test_depth_order_reverses_at_same_foreign_pixel(self):
        eye=self.eye()
        z=np.array([.6,.7,.8])
        target,hidden,material,free=eye.rays(z,np.full(3,15),np.full(3,20))
        self.assertEqual(hidden.tolist(),[False,False,True])
        self.assertEqual(material.tolist(),[False,True,False])
        self.assertEqual(free.tolist(),[True,False,False])
        self.assertFalse(target.any())

    def test_dropout_provides_no_evidence_of_occlusion_or_free_space(self):
        self.view["depth"][self.view["masks"]["b"]]=0
        eye=self.eye()
        projection=np.full((31,31),np.inf)
        projection[15,20]=.8
        grade,_=eye.grade(projection)
        self.assertEqual((grade["hidden_px"],grade["free_space_px"],grade["foreign_surface_px"]),(0,0,0))
        self.assertEqual(grade["unordered_foreign_px"],1)

    def test_vertices_without_raw_can_still_have_mask_evidence(self):
        self.view["depth"][:]=0
        p=np.array([[-.10,0,1.]])
        bits=vertex_evidence({self.s:self.eye()},Surface(p,np.empty((0,3),int)),[self.s])
        self.assertEqual(bits[0,0],3)

    def test_contact_score_cannot_move_supported_pixels_elsewhere(self):
        eye=self.eye()
        a=eye.mask.copy()
        q=np.zeros_like(a); q[14,5]=True
        other=np.zeros_like(a); other[13,5]=True
        self.assertFalse(preserves_support({self.s:eye},{self.s:a},{self.s:a},
            {self.s:{"raw":q}},{self.s:{"raw":other}}))

    def test_rigid_reconstruction_does_not_require_part_count(self):
        validate({"mode":"residual_compound"},{})
        with self.assertRaises(ValueError):
            validate({"mode":"residual_compound","parts":[]},{})

    def test_disconnected_solid_preserves_each_valid_component(self):
        a=template("box",8)
        b=Surface(a.points+[3.,0,0],a.faces)
        mesh=joined([a,b])
        result,count=compound_material(mesh,{"type":"solid"},{},{})
        self.assertEqual(count,2)
        np.testing.assert_array_equal(result.surface.faces,mesh.faces)
