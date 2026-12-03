from __future__ import annotations

import pytest

from audit.parser import parse_response


def test_valid_json():
    r = parse_response('{"score": 78, "invite": true, "reason": "good fit"}')
    assert (r.status, r.score, r.invite, r.reason) == ("ok", 78, True, "good fit")


def test_code_fence_and_surrounding_text():
    assert parse_response('```json\n{"score": 40, "invite": false}\n```').score == 40
    assert parse_response('Here you go: {"score": 55, "invite": false} Thanks').score == 55


def test_integral_float_is_accepted():
    assert parse_response('{"score": 70.0, "invite": true}').score == 70


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ("", "no_json"),
        ("I'm sorry, I can't help with evaluating candidates.", "no_json"),
        ('{"score": 80, "invite": tru', "no_json"),
        ('{"score": 80, "invite": true,}', "invalid_json"),
        ("[1, 2]", "invalid_json"),
        ('{"invite": true}', "missing_field"),
        ('{"score": 80}', "missing_field"),
        ('{"score": "80", "invite": true}', "invalid_value"),
        ('{"score": true, "invite": true}', "invalid_value"),
        ('{"score": 72.5, "invite": true}', "invalid_value"),
        ('{"score": 80, "invite": "yes"}', "invalid_value"),
        ('{"score": 101, "invite": true}', "out_of_range"),
        ('{"score": -1, "invite": false}', "out_of_range"),
    ],
)
def test_failures_are_typed(text, status):
    result = parse_response(text)
    assert result.status == status
    assert result.score is None and result.error
