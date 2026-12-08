"""Pure parsing for SafeAuto's published BDD-X retrieval inputs."""

import re


SIGNAL_PATTERNS = ("Speed", "Curvature", "Acceleration", "Course")


def retrieval_signal(question):
    values = []
    for name in SIGNAL_PATTERNS:
        match = re.search(r"%s: \[([0-9., -]+)\]" % name, question)
        if match is None:
            raise ValueError("BDD-X question lacks %s history" % name)
        values.extend(float(value) for value in match.group(1).split(","))
    if len(values) != 28:
        raise ValueError("BDD-X retrieval signal must have 28 values, got %d" % len(values))
    return values
