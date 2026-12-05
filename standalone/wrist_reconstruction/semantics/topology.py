"""Reconstruct material topology from a fitted exterior and semantic opening hypotheses."""



def topology_decisions(records):
    """Separate semantic topology from the E8.1 exterior inputs, preserving saved raw decisions."""
    if not isinstance(records, dict) or any(not isinstance(row, dict) for row in records.values()):
        raise ValueError("Expected named semantic instance records")
    return ({key: {k:v for k,v in row.items() if k != "topology"} for key,row in records.items()},
            {key:row["topology"] for key,row in records.items() if "topology" in row})
