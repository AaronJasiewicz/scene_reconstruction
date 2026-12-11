# Historical standalone comparison tools

| Tool | Replay purpose |
|---|---|
| [Alpha-wrap trials](alpha_wrap/README.md) | Compare full-object wraps, fitting depth and local bridge alternatives on saved runs. Run these modules from this directory with the standalone package installed. |
| [CPU fingerprint check](replay/verify_replay.py) | Compare a historical Task 31 output with the [archived expected hashes](replay/task_00031/reference.json). Run `python replay/verify_replay.py PATH_TO_HISTORICAL_OUTPUT` from this directory. |

The current CLI uses the [standalone CGAL implementation](../../../standalone/wrist_reconstruction/alpha_wrap.py). The [trial index](../../outputs/standalone_compound_trials/README.md) links the corresponding saved results.
