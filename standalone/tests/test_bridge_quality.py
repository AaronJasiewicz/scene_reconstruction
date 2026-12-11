"""Metric checks on analytic solids and openings at two observation scales."""
from types import SimpleNamespace
import unittest
import numpy as np
from wrist_reconstruction.assembly.fitting import template
from wrist_reconstruction.hierarchy.bridge_quality import measure, opening_loss
from wrist_reconstruction.material.admission import MaterialFit
from wrist_reconstruction.surfaces import Surface


def cuboid(low, high):
    box=template("box",8)
    unit=(box.points-box.points.min(axis=0))/np.ptp(box.points,axis=0)
    return Surface(np.asarray(low)+unit*(np.asarray(high)-low),box.faces)


class BridgeQuality(unittest.TestCase):
    def test_intersection_is_new_volume_and_touch_has_zero_volume(self):
        for scale in (.01,.02):
            new=cuboid(np.array([0,0,0])*scale,np.array([2,1,1])*scale)
            old=cuboid(np.zeros(3),np.array([1,1,1])*scale)
            for x,expected in ((1.5,.5),(2.,0.),(.2,.2)):
                other=cuboid(np.array([x,0,0])*scale,np.array([x+1,1,1])*scale)
                mats={"one":MaterialFit(old,[],{}),"two":MaterialFit(other,[],{})}
                stats=measure("one",set(),new,old,new,{"one":old,"two":other},mats,scale/5,scale/10)
                with self.subTest(scale=scale,x=x):
                    self.assertAlmostEqual(stats["added_mm3"],scale**3*1e9,places=7)
                    self.assertAlmostEqual(stats["penetration_fraction"],expected,places=7)
                    self.assertEqual(bool(stats["material"]),expected>0)
                    self.assertEqual(stats["opening_fraction"],0.)

    def test_clearance_route_sees_foreign_material_between_lattice_centers(self):
        from wrist_reconstruction.hierarchy.geometry import Lattice
        from wrist_reconstruction.hierarchy.wrap_geometry import cells_in, foreign_interpolation_cells
        for pitch in (.002, .005):
            grid=object.__new__(Lattice)
            grid.pitch,grid.base,grid.shape=pitch,np.array([-3,-3,-3]),(7,7,7)
            sheet=cuboid(np.array([.15,-.6,-.6])*pitch,np.array([.35,.6,.6])*pitch)
            self.assertEqual(len(cells_in(sheet,grid)),0)
            region=(np.zeros(3,dtype=int),np.array(grid.shape)-1)
            blocked=foreign_interpolation_cells(sheet,grid,region,pitch/2)
            xyz=grid.indices(blocked)+grid.base
            self.assertEqual(set(xyz[:,0]),{0,1})
            self.assertEqual(len(xyz),18)

    def test_projected_opening_area_counts_only_new_obstruction(self):
        scale=.01
        cap=cuboid([-scale,-scale,-scale],[scale,scale,0.])
        top=np.flatnonzero(np.all(np.isclose(cap.points[cap.faces][:,:,2],0.),axis=1))
        mouth=SimpleNamespace(triangles=top,normal=[0.,0.,1.])
        half=cuboid([0.,-scale,-scale/10],[scale,scale,scale/10])
        full=cuboid([-scale,-scale,-scale/10],[scale,scale,scale/10])
        empty=Surface.empty()
        for old,added,context,expected in ((empty,half,[],.5),(empty,full,[],1.),(half,full,[],.5),
                                            (empty,full,[half],.5),(empty,half,[half],0.)):
            measurement=opening_loss(cap,mouth,added,old,added,context,scale/4,scale/16,False)
            with self.subTest(expected=expected):
                self.assertAlmostEqual(measurement["aperture_mm2"],400.)
                self.assertAlmostEqual(measurement["fraction"],expected,delta=.015)
                self.assertAlmostEqual(measurement["newly_blocked_mm2"],measurement["fraction"]*400.)
