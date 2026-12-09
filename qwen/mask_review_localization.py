import json
import re

from score_mask_review import parse_answer


ERROR_TYPES = {
    "A": (),
    "B": ("false_alarm",),
    "C": ("miss",),
    "D": ("false_alarm", "miss"),
}

LOCATION_INSTRUCTIONS = {
    "bbox": (
        "Represent each location as a tight bounding box [x_min, y_min, x_max, y_max]. "
        "Use integer coordinates on the original image normalized from 0 to 1000 on each axis. "
        "The top left is (0, 0) and the bottom right is (1000, 1000)."
    ),
    "grid": (
        "Split the original image into three equal rows and three equal columns. "
        "Use the following cell numbers:\n1 2 3\n4 5 6\n7 8 9\n"
        "Represent each location as the integer cell containing the center of the affected region."
    ),
}


def localization_prompt(prompt, mode):
    return (
        prompt.removesuffix("Reply with exactly one letter: A, B, C, or D.").rstrip()
        + '\n\nReply with one JSON object. Put the selected option letter in the first field, "choice". '
        'If your choice includes a false alarm, put the location of a falsely marked region in "false_alarm". '
        'If your choice includes a miss, put the location of a missed defect in "miss". '
        'For each error type present, select the clearest region of that type. '
        'Include a location field only for an error type you selected. If you chose the answer with neither error, '
        'include only "choice".\n\n'
        + LOCATION_INSTRUCTIONS[mode]
    )


def valid_location(value, mode):
    if mode == "grid":
        return type(value) is int and 1 <= value <= 9
    if not isinstance(value, list) or len(value) != 4 or any(type(coord) is not int for coord in value):
        return False
    x_min, y_min, x_max, y_max = value
    return 0 <= x_min < x_max <= 1000 and 0 <= y_min < y_max <= 1000


def decode_localization(raw_answer, choices, mode):
    text = raw_answer.strip()
    if fenced := re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL):
        text = fenced[1]
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        return choices.get(parse_answer(text), "INVALID"), {}, False
    if not isinstance(result, dict):
        return "INVALID", {}, False

    answer = choices.get(parse_answer(result.get("choice")), "INVALID")
    expected = ERROR_TYPES.get(answer, ())
    locations = {kind: result[kind] for kind in expected if valid_location(result.get(kind), mode)}
    valid = answer != "INVALID" and result.keys() == {"choice", *expected} and len(locations) == len(expected)
    return answer, locations, valid


def location_summary(rows, mode):
    return {
        "mode": mode,
        "invalid_responses": sum(not row["localization_valid"] for row in rows),
        **{
            kind: {
                "predicted": sum(kind in ERROR_TYPES.get(row["ans"], ()) for row in rows),
                "with_valid_location": sum(kind in row.get("localization", {}) for row in rows),
            }
            for kind in ("false_alarm", "miss")
        },
    }
