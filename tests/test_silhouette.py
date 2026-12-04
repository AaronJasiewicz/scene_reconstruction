"""Pin visibility and topology at the boundary between occluded, unobservable and contradicted."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scene_reconstruction.filter_cloud import retain_vertices
from scene_reconstruction.silhouette import (
    CONFLICT, IN_MASK, MARGIN, NEARER, OCCLUDER, SIDES, UNOBSERVED, UNRESOLVED,
    WristVisibility, measured_margins,
)
from scene_reconstruction.strict_refit import inside_both_masks, inside_faces
from scene_reconstruction.surfaces import Surface


class VisibilityTest(unittest.TestCase):
    def setUp(self):
        mask = np.zeros((20, 20), bool)
        mask[4:8, 4:8] = True
        mask[5, 5] = False
        self.view = {"depth": np.full(mask.shape, 2.), "T": np.eye(4), "K": np.eye(3),
                     "masks": {"target": mask}, "capture_key": ("camera", "1", "cal")}

    def test_visibility_is_a_one_sided_free_space_test(self):
        view = self.view
        view["masks"]["other"] = np.zeros((20, 20), bool)
        view["masks"]["other"][12, 12] = True
        view["depth"][10, 10] = .5
        view["depth"][15, 8] = 0
        view["depth"][15, 15] = 1.
        points = np.array([[4, 4, 1], [5, 5, 1], [3, 5, 1], [2, 5, 1], [10, 10, 1],
                           [12, 12, 1], [11, 12, 1], [8, 15, 1], [9, 15, 1], [15, 15, 1],
                           [0, 10, 1], [50, 10, 1], [0, 0, -1.], [np.nan, 0, 1.]])
        check = WristVisibility.prepare(view, 1, .1)
        ev = check.classify(points, "target")
        np.testing.assert_array_equal(ev.code, [IN_MASK, MARGIN, MARGIN, CONFLICT, NEARER,
                                                OCCLUDER, OCCLUDER, UNRESOLVED, UNRESOLVED, UNRESOLVED,
                                                UNRESOLVED, UNOBSERVED, UNOBSERVED, UNOBSERVED])
        self.assertEqual(ev.exterior_px[3], 2)
        self.assertEqual(ev.footprint_gap_mm[3], 1000)
        self.assertTrue(np.isnan(ev.footprint_gap_mm[8]))
        self.assertTrue((check.classify(points, "absent").code == UNOBSERVED).all())

    def test_masked_and_unsegmented_occluders_protect_their_neighbourhoods(self):
        view = self.view
        occ = np.zeros((20, 20), bool)
        occ[12, 12] = True
        view["occlusions"] = {"target": occ}
        view["depth"][14, 15] = .3
        view["depth"][17, 6] = np.nan
        points = np.array([[12, 13, 1], [15, 15, 1], [5, 17, 1], [3, 17, 1], [4, 17, 1]])
        ev = WristVisibility.prepare(view, 1, .1).classify(points, "target")
        np.testing.assert_array_equal(ev.code, [OCCLUDER, UNRESOLVED, UNRESOLVED, CONFLICT, CONFLICT])
        wider = WristVisibility.prepare(view, 2, .1).classify(points, "target")
        self.assertTrue(np.all((wider.code != CONFLICT) | (ev.code == CONFLICT)))
        self.assertNotEqual(wider.code[-1], CONFLICT)

    def test_measured_controls_are_directional_and_tied_to_the_capture(self):
        views = {side: dict(self.view, depth=np.full((20, 20), z), masks={}) for side, z in zip(SIDES, [1., 1.25])}
        controls = {"task_id": "scene", "context_id": "capture"}
        for side, dx in zip(SIDES, [1.5, 3.1]):
            controls.update({f"{side}/observed_xy": [[4., 4.]], f"{side}/projected_xy": [[4.+dx, 4.]],
                             f"{side}/capture_key": views[side]["capture_key"],
                             f"{side}/surface_polygon_xy": [[3, 3], [15, 3], [15, 15], [3, 15]]})
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "controls.npz"
            np.savez_compressed(path, **controls)
            report = measured_margins(views, path, "scene", "capture")
            self.assertEqual([report[s]["margin_px"] for s in SIDES], [2, 4])
            self.assertEqual([report[s]["depth_margin_mm"] for s in SIDES], [250, 250])
            views[SIDES[0]]["capture_key"] = ("camera", "2", "cal")
            with self.assertRaisesRegex(ValueError, "frozen"):
                measured_margins(views, path, "scene", "capture")

    def test_filter_keeps_exact_positions_pixels_face_evidence_and_orphan_points(self):
        mesh = Surface(np.arange(15).reshape(5, 3), np.array([[0, 1, 2], [2, 3, 4]], np.int32),
                       np.arange(10).reshape(5, 2), np.zeros(5, np.int8), np.array([False, True]))
        keep = np.array([True, False, True, True, True])
        out = retain_vertices(mesh, keep)
        np.testing.assert_array_equal(out.points, mesh.points[keep])
        np.testing.assert_array_equal(out.pixel_xy, mesh.pixel_xy[keep])
        np.testing.assert_array_equal(out.wrist, mesh.wrist[keep])
        np.testing.assert_array_equal(out.faces, [[1, 2, 3]])
        np.testing.assert_array_equal(out.checked, [True])

    def test_strict_points_must_land_inside_the_named_mask_of_each_wrist(self):
        left = dict(self.view)
        transform = np.eye(4)
        transform[0, 3] = 1
        right = dict(self.view, T=transform)
        views = dict(zip(SIDES, (left, right)))
        xyz = np.array([[5, 4, 1], [4, 4, 1], [6, 5, 1], [5, 5, 1],
                        [22, 4, 1], [0, 0, -1], [np.nan, 0, 1]])
        np.testing.assert_array_equal(inside_both_masks(xyz, views, "target"),
                                      [True, False, False, False, False, False, False])
        right["masks"] = {}
        with self.assertRaisesRegex(ValueError, "right_wrist mask"):
            inside_both_masks(xyz, views, "target")

    def test_strict_refit_rejects_faces_spanning_a_mask_hole_with_all_vertices_inside(self):
        full = np.ones((20, 20), bool)
        hole = full.copy()
        hole[4, 4] = False
        views = {side: dict(self.view, masks={"target": mask})
                 for side, mask in zip(SIDES, (full, hole))}
        xyz = np.array([[2, 2, 1], [8, 2, 1], [2, 8, 1], [9, 9, 1], [12, 9, 1], [9, 12, 1.]])
        mesh = Surface(xyz, np.array([[0, 1, 2], [3, 4, 5]], np.int32))
        self.assertTrue(inside_both_masks(xyz, views, "target").all())
        np.testing.assert_array_equal(inside_faces(mesh, views, "target"), [False, True])
        self.assertEqual(len(inside_faces(Surface.empty(), views, "target")), 0)

    def test_either_mask_retains_one_view_and_excludes_neither(self):
        from scene_reconstruction.mask_projections import project_mask
        left = np.zeros((20, 20), bool)
        right = left.copy()
        left[[4, 5], [4, 5]] = True
        right[[4, 6], [4, 6]] = True
        xyz = np.array([[4, 4, 1.], [5, 5, 1.], [6, 6, 1.], [7, 7, 1.], [4, 4, -1.]])
        # Both masks also contain a different entity at (7,7).
        other = ~left & ~right
        hits = [project_mask(dict(self.view, masks={"target": m, "other": other}), xyz, "target").supported(len(xyz))
                for m in (left, right)]
        np.testing.assert_array_equal(hits[0] | hits[1], [True, True, True, False, False])
        np.testing.assert_array_equal(hits[0] & hits[1], [True, False, False, False, False])

    def test_four_panels_use_source_wrist_and_mask_before_display_depth_order(self):
        from scene_reconstruction.mask_projections import point_labels, project_mask, source_counts
        mask = np.zeros((20, 20), bool)
        mask[6, 6] = True
        items = {"front": Surface(np.array([[3, 3, 1.], [6, 6, 1.]]), np.empty((0, 3), int),
                                  wrist=np.array([0, 1])),
                 "back": Surface(np.array([[6, 6, 2.]]), np.empty((0, 3), int), wrist=np.array([0]))}
        view = dict(self.view, masks={"front": mask, "back": ~mask})
        projections = {n: project_mask(view, m.points, n) for n, m in items.items()}
        before = point_labels(mask.shape, projections, items, 0, False)
        after = point_labels(mask.shape, projections, items, 0, True)
        other = point_labels(mask.shape, projections, items, 1, True)
        self.assertEqual((before[3, 3], after[3, 3], other[6, 6]), (1, 2, 1))
        self.assertEqual(np.count_nonzero(other), 1)
        self.assertEqual(source_counts(items["front"], projections["front"], True)[SIDES[0]],
                         {"source": 1, "in_frame": 1, "in_mask": 0})

    def test_opposite_wrist_keeps_hidden_and_offscreen_points_and_reports_missing_depth(self):
        from scene_reconstruction.mask_projections import project_mask
        from scene_reconstruction.opposite_refit import (
            FREE, HIT, MASK_ONLY, NEAR_INSTANCE, NEAR_RAW, POSSIBLE, UNOBSERVABLE, Sightline,
        )
        target = np.zeros((20, 20), bool)
        target[3, 1] = True
        raw = np.full(target.shape, 2.)
        raw[3, 2] = .5
        raw[3, 3:6] = 0
        other = np.zeros_like(target)
        other[3, 3:5] = True
        depth = np.full(raw.shape, np.inf)
        depth[3, 3] = .5
        marked = np.zeros_like(target)
        marked[3, 7] = True
        ray = Sightline(target, raw, other, depth, marked, .006)
        xyz = np.array([[x, 3, 1.] for x in (1, 2, 3, 4, 5, 6, 7, 22)])
        view = dict(self.view, depth=raw, masks={"target": target})
        projection = project_mask(view, xyz, "target")
        np.testing.assert_array_equal(ray.classify(projection, len(xyz)),
                                      [HIT, NEAR_RAW, NEAR_INSTANCE, POSSIBLE, MASK_ONLY, FREE, POSSIBLE, UNOBSERVABLE])
        ray.target = None
        self.assertTrue((ray.classify(projection, len(xyz)) == UNOBSERVABLE).all())

    def test_footprint_spanning_a_hole_needs_a_foreground_surface_on_the_missed_ray(self):
        from scene_reconstruction.opposite_refit import Sightline
        points = np.array([[2, 2, 1.], [8, 2, 1.], [2, 8, 1.],
                           [-3, 0, 1.], [2, 1, 1.], [1, 2, 1.]])
        mesh = Surface(points, np.array([[0,1,2], [3,4,5]], np.int32))
        full = np.ones((20, 20), bool)
        hole = full.copy()
        hole[4, 4] = False
        views = {s: dict(self.view, masks={"target": m}) for s, m in zip(SIDES, [full, hole])}
        raw = np.full(full.shape, 2.)
        rays = {s: Sightline(v["masks"]["target"], raw, ~full, np.full(full.shape, np.inf), ~full, .006)
                for s, v in views.items()}
        np.testing.assert_array_equal(inside_faces(mesh, views, "target", sightlines=rays), [False, True])
        raw[4, 4] = .5
        np.testing.assert_array_equal(inside_faces(mesh, views, "target", sightlines=rays), [True, True])

    def test_disconnected_hidden_patch_needs_an_image_or_mesh_attachment(self):
        from scene_reconstruction.opposite_refit import attached_to_observation
        target = np.zeros((20, 20), bool)
        target[2:4, 2:4] = True
        target[12, 12] = True
        views = {s: dict(self.view, image=np.zeros((20, 20, 3), np.uint8), masks={"target": target})
                 for s in SIDES}
        xyz = np.array([[2, 2, 1.], [3, 2, 1.], [2, 3, 1.], [4, 2, 1.], [8, 8, 1.],
                        [12, 12, 1.], [-2, 2, 1.]])
        mesh = Surface(xyz, np.array([[0, 1, 2]], np.int32), wrist=np.zeros(7, np.int8))
        # A separate cross-confirmed component, an adjacent hidden pixel and an off-screen sample all survive.
        np.testing.assert_array_equal(attached_to_observation(mesh, views, "target"),
                                      [True, True, True, True, False, True, True])
        views[SIDES[1]]["masks"] = {"target": np.zeros_like(target)}
        self.assertTrue(attached_to_observation(mesh, views, "target").all())


class FitSilhouetteConstraint(unittest.TestCase):
    def view(self):
        target = np.zeros((40, 40), bool)
        target[:, :16] = True
        other = np.zeros_like(target)
        other[15:30, 22:36] = True
        return {"K": np.diag([100., 100., 1.]), "T": np.eye(4),
                "masks": {"target": target, "foreground": other}, "depth": np.ones(target.shape)}

    def test_exact_hinge_and_bilinear_sampling(self):
        from scene_reconstruction.silhouette_constraint import SilhouetteConstraint
        rule = SilhouetteConstraint.from_view(self.view(), "target", 4)
        distances = np.array([1., 3., 4., 7., 7.25, 15.])
        uv = np.column_stack((15+distances, np.full(len(distances),20.)))
        np.testing.assert_allclose(rule.residual(uv, np.ones(len(uv))), [0,0,0,3,3.25,11])

    def test_depth_order_required_in_fit_and_clip(self):
        from scene_reconstruction.silhouette_constraint import SilhouetteConstraint
        view = self.view()
        view["depth"][20, 29] = 0
        rule = SilhouetteConstraint.from_view(view, "target", 4, .006)
        uv = np.array([[28.,20.], [28.,20.], [28.,20.], [29.,20.], [35.,10.]])
        z = np.array([1.007, 1.005, .95, 1.1, 1.1])
        hidden = [True, False, False, False, False]
        np.testing.assert_array_equal(rule.residual(uv,z) == 0, hidden)
        xyz = np.column_stack((uv*z[:,None]/100, z))
        np.testing.assert_array_equal(rule.allowed_field(view,xyz) > 0, hidden)

    def test_e4_exterior_union_keeps_original_target_and_abstains_off_camera(self):
        from scene_reconstruction.silhouette_constraint import OcclusionTrialConstraint
        view = self.view()
        uv = np.array([[28.,20.], [18.,20.], [-1.,20.], [40.,20.], [np.nan,np.nan]])
        z = np.array([.8, .8, .8, .8, -1])
        mask = OcclusionTrialConstraint.prepare(view, "target", 0, .006, "mask")
        self.assertLess(mask.target[20,28], 0)
        np.testing.assert_array_equal(mask.residual(uv,z) == 0, [True, False, True, True, True])
        visible = OcclusionTrialConstraint.prepare(view, "target", 0, .006, "depth")
        self.assertGreater(visible.residual(uv[:1],z[:1])[0], 0)
        self.assertTrue(np.isposinf(visible.allowed_field(view,np.array([[.7,0,1],[0,0,-1]]))).all())

    def test_e4_reliable_nearest_ray_and_smooth_transition(self):
        from scene_reconstruction.silhouette_constraint import OcclusionTrialConstraint
        view = self.view()
        view["depth"][20,29] = 0
        view["depth"][20,30] = .5  # isolated return in otherwise continuous foreground
        uv = np.array([[28.49,20.], [28.51,20.], [30.,20.]])
        z = np.full(3,1.02)
        hard = OcclusionTrialConstraint.prepare(view,"target",0,.006,"depth")
        np.testing.assert_array_equal(hard.residual(uv,z) == 0,[True,False,False])
        smooth = OcclusionTrialConstraint.prepare(view,"target",0,.006,"smooth")
        uv = np.tile([28.,20.],(3,1))
        z = np.array([1.,1.009,1.013])
        raw = -smooth.target[20,28]
        np.testing.assert_allclose(smooth.residual(uv,z),[raw,.5*raw,0],atol=1e-9)
        xyz = np.column_stack((uv*z[:,None]/100,z))
        np.testing.assert_array_equal(smooth.allowed_field(view,xyz)>0,[False,False,True])
