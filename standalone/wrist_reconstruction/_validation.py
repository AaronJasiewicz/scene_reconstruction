"""Check physical ranges and relationships between E8.1 experiment settings."""



def validate_observation(cfg):
    """Require compatible vote counts, metric scales, policies and two-wrist uncertainties."""
    if cfg.depth_policy not in ("semantic", "raw", "masked_priorda"):
        raise ValueError("observation.depth_policy must be semantic, raw or masked_priorda")
    if any(not isinstance(name, str) or not name.strip() or policy not in ("raw", "masked_priorda")
           for name, policy in cfg.depth_overrides.items()):
        raise ValueError("observation.depth_overrides must map instance names to raw or masked_priorda")
    for width, votes in ((cfg.local_support_window_px, cfg.local_support_min_votes),
                         (cfg.occluder_support_window_px, cfg.occluder_support_min_votes)):
        if width < 1 or width % 2 != 1 or not 1 <= votes <= width**2:
            raise ValueError("Depth voting requires a positive odd width and 1..width² votes")
    if min(cfg.material_depth_agreement_mm, cfg.local_raw_agreement_mm, cfg.completion_raw_agreement_mm, cfg.raw_provenance_tolerance_mm,
           cfg.cross_wrist_agreement_mm, cfg.occluder_support_agreement_mm, cfg.diagnostic_occlusion_gap_mm) < 0:
        raise ValueError("Observation depth tolerances must be nonnegative")
    if min(cfg.pcl_max_edge_mm, cfg.measured_max_edge_mm, cfg.cell_size_mm) <= 0:
        raise ValueError("Mesh edge limits and cell size must be positive")
    if cfg.pcl_cut not in ("adaptive", "left", "right") or cfg.pcl_pixel_size < 1:
        raise ValueError("PCL needs adaptive/left/right triangles and a positive pixel size")
    if cfg.pcl_angle_tolerance_deg != -1 and not 0 < cfg.pcl_angle_tolerance_deg <= 90:
        raise ValueError("PCL angle tolerance must be −1 (disabled) or in (0,90] degrees")
    if not 0 <= cfg.priorda_seed < 2**64 or cfg.split_seed < 0 or cfg.holdout_every < 2:
        raise ValueError("Provide valid nonnegative RNG seeds and hold out at most every second cell")
    if not all(0 <= v <= 100 for v in (cfg.registration_error_percentile, cfg.axial_error_percentile)):
        raise ValueError("Visibility error percentiles must be in [0,100]")
    margins = [v for name, side in cfg.visibility_margins.items()
               if name != "head" or any(x is not None for x in side.values()) for v in side.values()]
    if any(v is not None for v in margins) and any(v is None or v < 0 for v in margins):
        raise ValueError("Provide both nonnegative visibility margins per camera, or use capture controls")


def validate_fit(cfg):
    """Reject settings that would produce empty samples, invalid bounds or undefined metrics."""
    positive = (
        "min_train_cells", "min_heldout_cells", "seed_min_span_mm", "seed_min_extent_mm",
        "seed_axis_probe_mm", "seed_initial_radius_extent_ratio", "seed_max_depth_samples",
        "seed_min_dimension_mm", "seed_max_dimension_extent_ratio", "seed_loss_scale_mm",
        "seed_max_evaluations", "seed_invalid_projection_residual_mm", "min_parameter_scale_mm",
        "min_radius_mm", "max_radius_scale_ratio", "max_training_samples", "max_contour_samples",
        "depth_loss_scale_mm", "invalid_projection_cost", "solver_max_iterations", "solver_ftol",
        "solver_difference_step", "mesh_spacing_mm", "mesh_max_cells",
    )
    nonnegative = (
        "silhouette_band_px", "occluder_gap_mm", "depth_weight", "silhouette_coverage_weight",
        "silhouette_exterior_weight", "seed_deviation_weight", "straight_axis_weight",
        "straight_taper_weight", "tube_turn_weight", "tube_radius_slope_weight",
        "start_clearance_px", "max_probe_exterior_px", "max_surface_exterior_px",
        "max_outside_pixels", "max_off_camera_vertices", "mesh_padding_cells", "iou_decimals",
        "heldout_decimals_mm", "family_min_depth_gain_mm", "center_shift_scale_ratio",
    )
    for key in positive:
        if getattr(cfg, key) <= 0:
            raise ValueError(f"fit.{key} must be positive")
    for key in nonnegative:
        if getattr(cfg, key) < 0:
            raise ValueError(f"fit.{key} must be nonnegative")
    if not (cfg.seed_try_vertical_axis or cfg.seed_try_depth_pca_axes):
        raise ValueError("Select at least one fit.seed axis source (vertical or depth PCA)")
    if cfg.depth_normalization not in ("weight_sum", "sample_count"):
        raise ValueError("fit.depth_normalization requires weight_sum or sample_count")
    if not 0 <= cfg.uncorroborated_depth_weight <= 1 or cfg.completion_prior_weight < 0:
        raise ValueError("Invalid local depth confidence or completion prior weight")
    if cfg.corroborated_surface_bound_mm is not None and cfg.corroborated_surface_bound_mm <= 0:
        raise ValueError("A calibrated surface bound must be positive in millimetres")
    p = cfg.seed_axial_percentiles
    if len(p) != 2 or not (0 <= p[0] < p[1] <= 100):
        raise ValueError("fit.seed_axial_percentiles must be two increasing percentiles in [0, 100]")
    if cfg.seed_loss not in ("linear", "soft_l1", "huber", "cauchy", "arctan"):
        raise ValueError("fit.seed_loss must name a supported SciPy least_squares loss")
    if cfg.min_radius_mm >= cfg.min_parameter_scale_mm * cfg.max_radius_scale_ratio:
        raise ValueError("fit.min_radius_mm must fit inside the smallest permitted radial search bound")
    if cfg.seed_min_dimension_mm >= cfg.seed_min_extent_mm * cfg.seed_max_dimension_extent_ratio:
        raise ValueError("fit.seed_min_dimension_mm must fit inside the smallest seed search bound")
    if not cfg.start_scales or any(not 0 < n <= 1 for n in cfg.start_scales):
        raise ValueError("fit.start_scales must be a nonempty list of shrink factors in (0, 1]")
    if not cfg.start_axial_fractions or any(not 0 <= n <= 1 for n in cfg.start_axial_fractions):
        raise ValueError("fit.start_axial_fractions must be a nonempty list of axial positions in [0, 1]")
    if len(cfg.constraint_sections) != len(cfg.constraint_reserves_px) or not cfg.constraint_sections:
        raise ValueError("fit.constraint_sections and fit.constraint_reserves_px need one entry per attempt")
    if min(cfg.constraint_sections) < 2 or min(cfg.constraint_reserves_px) < 0:
        raise ValueError("Each fit constraint attempt needs at least two sections and a nonnegative reserve")
    if min(cfg.objective_stations, cfg.mesh_stations, cfg.start_probe_sections) < 2:
        raise ValueError("fit axial sampling requires at least two sections")
    if cfg.surface_probes_per_station < 3:
        raise ValueError("fit.surface_probes_per_station must sample at least three directions")
    if not 0 <= cfg.family_min_iou_gain <= 1:
        raise ValueError("fit.family_min_iou_gain must be in [0, 1]")


def validate_axes(curved, axis):
    """Validate an expanded settings profile before numerical reconstruction."""
    for group, section, names in (
        (curved, 'curved', ('skeleton_rng_seed', 'reprojection_floor_px', 'reprojection_band_multiplier',
                           'skip_cost_floor', 'local_depth_search_radius_fraction', 'local_depth_search_floor_px',
                           'depth_cost_cap', 'width_mismatch_weight', 'depth_mismatch_weight',
                           'radius_blend_agreement_mm')),
        (axis, 'axis', ('occluder_clearance_px', 'image_border_px', 'normal_smoothing_sigma_px',
                       'line_loss_scale', 'minimum_gain_mm')),
    ):
        for name in names:
            if getattr(group, name) < 0:
                raise ValueError(f"{section}.{name} must be nonnegative")
    for group, section, names in (
        (curved, 'curved', ('depth_cost_radius_floor_mm', 'width_ratio_floor_mm', 'seed_radius_floor_mm',
                           'minimum_local_depth_samples')),
        (axis, 'axis', ('scan_step_px', 'minimum_scan_hits', 'line_radius_tolerance_px',
                       'line_angle_tolerance_rad', 'taper_loss_scale_mm')),
    ):
        for name in names:
            if getattr(group, name) <= 0:
                raise ValueError(f"{section}.{name} must be positive")

    if curved.minimum_skeleton_pixels < 2:
        raise ValueError("curved.minimum_skeleton_pixels must allow two distinct endpoints")
    if not 0 <= axis.minimum_ray_sin_squared < 1:
        raise ValueError("axis.minimum_ray_sin_squared must lie in [0, 1)")
    if not 2 <= curved.spline_controls <= curved.path_samples:
        raise ValueError("curved.spline_controls must be between 2 and curved.path_samples")
    if not 1 <= curved.spline_degree < curved.spline_controls:
        raise ValueError("curved.spline_degree must be positive and below curved.spline_controls")
    if not 0 <= curved.raw_radius_fraction <= 1 or not 0 <= curved.minimum_path_coverage <= 1:
        raise ValueError("curved.raw_radius_fraction and curved.minimum_path_coverage must lie in [0, 1]")
    if not 0 <= curved.minimum_parallax_deg <= 90 or not 0 <= axis.minimum_plane_angle_deg <= 90:
        raise ValueError("Minimum stereo parallax and plane angle must lie in [0, 90] degrees")

    if not 0 <= axis.minimum_normal_alignment <= 1:
        raise ValueError("axis.minimum_normal_alignment must lie in [0, 1]")
    if not 0 <= axis.cut_start_fraction < axis.cut_end_fraction <= 1:
        raise ValueError("axis cut fractions must form an increasing interval within [0, 1]")
    if not 0 <= axis.minimum_paired_span <= axis.cut_end_fraction - axis.cut_start_fraction:
        raise ValueError("axis.minimum_paired_span must fit within the paired cut interval")
    if not 2 <= axis.minimum_paired_cuts <= axis.wall_cuts:
        raise ValueError("axis.minimum_paired_cuts must be between 2 and axis.wall_cuts")
    if axis.profile_sections < 2 or axis.minimum_common_rays < 2:
        raise ValueError("axis.profile_sections and axis.minimum_common_rays must each be at least 2")
    if not 0 < axis.ray_axial_half_fraction <= 0.5:
        raise ValueError("axis.ray_axial_half_fraction must lie in (0, 0.5]")
    if not 0 <= axis.minimum_taper_span < 2 * axis.ray_axial_half_fraction:
        raise ValueError("axis.minimum_taper_span must fit within the open common-ray interval")
    if axis.line_loss not in {"l1", "l2", "l12", "fair", "welsch", "huber"}:
        raise ValueError("Unknown axis.line_loss for OpenCV fitLine")
    if axis.taper_loss not in {"linear", "soft_l1", "huber", "cauchy", "arctan"}:
        raise ValueError("Unknown axis.taper_loss for SciPy least_squares")
