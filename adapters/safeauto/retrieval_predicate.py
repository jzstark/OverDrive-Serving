"""Released BDD-X inference predicate contract used by SafeAuto retrieval."""

# This is the inference=True portion of
# SafeAuto@a77e172 pgm/bddx_predicate_extractor.py::segment2vector.  Keep it
# dependency-free so stream construction does not import YOLO or CUDA packages.
PREDICATE_INDEX = {
    "KEEP": 0, "ACCELERATE": 1, "DECELERATE": 2, "STOP": 3, "REVERSE": 4,
    "MAKELEFTTURN": 5, "MAKERIGHTTURN": 6, "MAKEUTURN": 7, "MERGE": 8,
    "LEFTPASS": 9, "RIGHTPASS": 10, "YIELD": 11, "CHANGETOLEFTLANE": 12,
    "CHANGETORIGHTLANE": 13, "PARK": 14, "PULLOVER": 15,
    "SOLID_RED_LIGHT": 16, "SOLID_YELLOW_LIGHT": 17, "YELLOW_LEFT_ARROW_LIGHT": 18,
    "RED_LEFT_ARROW_LIGHT": 19, "MERGING_TRAFFIC_SIGN": 20, "NO_LEFT_TURN_SIGN": 21,
    "NO_RIGHT_TURN_SIGN": 22, "PEDESTRIAN_CROSSING_SIGN": 23, "STOP_SIGN": 24,
    "RED_YIELD_SIGN": 25, "SLOW_SIGN": 26, "SOLID_GREEN_LIGHT": 27,
    "KEEP_CS": 28, "ACCELERATE_CS": 29, "DECELERATE_CS": 30, "STOP_CS": 31,
    "REVERSE_CS": 32, "STRAIGHT_CS": 33, "LEFT_CS": 34, "RIGHT_CS": 35,
}

ENVIRONMENT = {
    "stop traffic light": "SOLID_RED_LIGHT", "warning": "SOLID_YELLOW_LIGHT",
    "warning traffic light": "SOLID_YELLOW_LIGHT", "warning left": "YELLOW_LEFT_ARROW_LIGHT",
    "warning left traffic light": "YELLOW_LEFT_ARROW_LIGHT", "stop left": "RED_LEFT_ARROW_LIGHT",
    "stop left traffic light": "RED_LEFT_ARROW_LIGHT", "merge": "MERGING_TRAFFIC_SIGN",
    "noLeftTurn": "NO_LEFT_TURN_SIGN", "noRightTurn": "NO_RIGHT_TURN_SIGN",
    "pedestrianCrossing": "PEDESTRIAN_CROSSING_SIGN", "stop": "STOP_SIGN",
    "stopAhead": "STOP_SIGN", "yield": "RED_YIELD_SIGN", "yieldAhead": "RED_YIELD_SIGN",
    "slow": "SLOW_SIGN", "go": "SOLID_GREEN_LIGHT", "go forward": "SOLID_GREEN_LIGHT",
    "go forward traffic light": "SOLID_GREEN_LIGHT",
}


def retrieval_predicate_vector(extraction):
    """Return the released 36-D action/environment/control retrieval vector."""
    vector = [0] * 36
    names = [str(action).upper() for action in extraction.get("gt_action_predicate") or []]
    names.extend(ENVIRONMENT[name] for name in extraction.get("classes") or [] if name in ENVIRONMENT)
    names.extend("%s_CS" % value.upper() for value in (
        extraction.get("velocity_predicate"), extraction.get("direction_predicate")
    ) if value)
    for name in names:
        index = PREDICATE_INDEX.get(name)
        if index is not None:
            vector[index] = 1
    return vector
