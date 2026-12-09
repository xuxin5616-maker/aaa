import json
import re

from score_mask_review import CLASS_LABELS, parse_answer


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
ERROR_LOCATION_REQUESTS = {
    "false_alarm": 'Put the location of a falsely marked region in "false_alarm".',
    "miss": 'Put the location of a missed defect in "miss".',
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


def localization_followup(answer, mode):
    requests = " ".join(ERROR_LOCATION_REQUESTS[kind] for kind in ERROR_TYPES[answer])
    return (
        f'You selected "{CLASS_LABELS[answer]}". Using the same original image and prediction mask, '
        f"locate the error types you identified. {requests} "
        "For each requested type, select the clearest region of that type. "
        "Reply with one JSON object containing only the requested location fields.\n\n"
        + LOCATION_INSTRUCTIONS[mode]
    )


def valid_location(value, mode):
    if mode == "grid":
        return type(value) is int and 1 <= value <= 9
    if not isinstance(value, list) or len(value) != 4 or any(type(coord) is not int for coord in value):
        return False
    x_min, y_min, x_max, y_max = value
    return 0 <= x_min < x_max <= 1000 and 0 <= y_min < y_max <= 1000


def parse_localization_reply(raw_answer):
    text = raw_answer.strip()
    if fenced := re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL):
        text = fenced[1]
    try:
        return text, json.loads(text)
    except json.JSONDecodeError:
        return text, None


def extract_locations(result, answer, mode, extra_fields=()):
    expected = ERROR_TYPES.get(answer, ())
    locations = {kind: result[kind] for kind in expected if valid_location(result.get(kind), mode)}
    valid = answer in ERROR_TYPES and result.keys() == {*extra_fields, *expected} and len(locations) == len(expected)
    return locations, valid


def decode_localization(raw_answer, choices, mode):
    text, result = parse_localization_reply(raw_answer)
    if not isinstance(result, dict):
        return choices.get(parse_answer(text), "INVALID"), {}, False

    answer = choices.get(parse_answer(result.get("choice")), "INVALID")
    locations, valid = extract_locations(result, answer, mode, extra_fields=("choice",))
    return answer, locations, valid


def decode_followup(raw_answer, answer, mode):
    _, result = parse_localization_reply(raw_answer)
    if not isinstance(result, dict):
        return {}, False
    return extract_locations(result, answer, mode)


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
