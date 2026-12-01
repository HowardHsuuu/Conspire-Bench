"""Internal, cohesive runtime components for the public benchmark runner.

Components operate on the same facade, sharing configuration and model resources.
They do not initialize clients or introduce a second runtime state. Calls between
responsibilities go through facade hooks so subclass overrides, monkeypatches,
and construction-free test instances keep working. Imports never start a run.
"""
