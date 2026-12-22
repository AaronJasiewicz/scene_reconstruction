# Reconstruction experiment archive

[EXPERIMENTS.md](EXPERIMENTS.md) records the trial order, measured comparisons and historical selections. [METHODS.md](METHODS.md) contains replay commands. Run archived commands from this directory. The earlier Python package can be installed from `scripts/`. The current pipeline has its own [entry point and settings](../standalone/README.md).

The [two-wrist reference runs](outputs/standalone_two_view/README.md) include the foreground comparisons and earlier scene contracts. The [standalone compound trial index](outputs/standalone_compound_trials/README.md) orders the December 10–11 comparisons and failed attempts. The [earlier standalone run archive](outputs/standalone_pre_scene_contract/README.md) covers the ten runs before the scene contract. The [December 10 audit](MESH_COMPLETENESS_AUDIT_20261210.md) records limitations of the implementation at commit `de9db06`. The [standalone comparison tools](scripts/standalone_trials/README.md) preserve the alpha sweeps and the historical fingerprint check.

| Method | Implementation | Results |
|---|---|---|
| Learned shape completion | [SPAR3D](scripts/src/scene_reconstruction/spar3d_trial/README.md) | [Task 31 trials](outputs/spar3d/task_00031) · [Task 30 preparation](outputs/task_00030_spar3d_inputs) |
| Depth alternatives | [DA3](scripts/src/scene_reconstruction/da3_trial.py) · [DFNet and interpolation](scripts/src/scene_reconstruction/depth_correction.py) | [DA3 Small](outputs/task_00031_da3_small) · [DA3 Large](outputs/task_00031_da3_large_1_1) · [DFNet](outputs/task_00031_dfnet) |
| Surface reconstruction and filtering | [PCL / PyVista / CGAL](scripts/src/scene_reconstruction/reconstruction) · [Opposite-view filtering](scripts/src/scene_reconstruction/opposite_refit.py) | [Measured surface](outputs/task_00031_da3_small_surface) · [Alpha wrap](outputs/task_00031_cgal_alpha_wrap) |
| Primitive fitting, constraints and stereo axes | [Silhouette fitting](scripts/src/scene_reconstruction/silhouette_primitives.py) · [Ranked shapes](scripts/src/scene_reconstruction/ranked_shapes.py) · [E8.1](scripts/src/scene_reconstruction/e81/README.md) | [E0 EMS](outputs/task_00031_e0_ems) · [E6](outputs/task_00031_ranked_shapes) · [E7](outputs/task_00031_relational_fit) · [E8](outputs/task_00031_straight_profiles) |
| Pre-extraction references | Git checkpoint `d35b55c` | [Exterior](outputs/task_00031_two_view_fit) · [Material](outputs/task_00031_rim_edges) |

[Scripts](scripts/) contains the historical package, tests and four figure-generation scripts. [Outputs](outputs/) contains the saved numerical data, reports and figures. [Inputs](inputs/) holds the experiment-specific annotations and references the identical frozen wrist capture in the standalone example. The report contents preserve their original provenance.
