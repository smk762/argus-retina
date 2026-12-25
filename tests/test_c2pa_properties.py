"""Property tests for the C2PA report (argus_retina.c2pa, #75).

The manifest, the validation state and the validation results come from a file the server does not control, as JSON
the library decoded. Whatever shape they have, ``to_report`` answers the documented fields and never raises: a
manifest it cannot read a claim from is a report without that claim, not a failed request.
"""

from __future__ import annotations

from typing import Any

from hypothesis import example, given
from hypothesis import strategies as st

from argus_retina.c2pa import ACTION_LABELS, absent, claims, failure_codes, signature_of, to_report

KEYS = set(absent())
scalars = st.one_of(
    st.none(), st.booleans(), st.integers(), st.floats(allow_nan=False), st.text(max_size=8), st.just("")
)
# Any JSON value, with the keys and labels the reader looks for turning up often.
NAMES = [
    "assertions",
    "label",
    "data",
    "actions",
    "action",
    "digitalSourceType",
    "parameters",
    "claim_generator",
    "ingredients",
    "signature_info",
    "issuer",
    "time",
    "activeManifest",
    "failure",
    "code",
    *sorted(ACTION_LABELS),
]
keys = st.one_of(st.sampled_from(NAMES), st.text(max_size=6))
json_values = st.recursive(
    st.one_of(scalars, st.sampled_from(NAMES)),
    lambda inner: st.one_of(st.lists(inner, max_size=4), st.dictionaries(keys, inner, max_size=5)),
    max_leaves=25,
)
manifests = st.one_of(json_values, st.dictionaries(st.sampled_from(NAMES), json_values, max_size=8))


def assert_a_report(report: dict[str, Any]) -> None:
    assert set(report) == KEYS
    assert isinstance(report["present"], bool)
    assert report["validation_state"] is None or (
        isinstance(report["validation_state"], str) and report["validation_state"]
    )
    assert report["claim_generator"] is None or (
        isinstance(report["claim_generator"], str) and report["claim_generator"]
    )
    for field in ("failures", "actions", "digital_source_types"):
        assert isinstance(report[field], list)
        assert all(isinstance(item, str) and item for item in report[field]), (field, report[field])
    assert len(set(report["digital_source_types"])) == len(report["digital_source_types"])
    assert type(report["ingredients"]) is int and report["ingredients"] >= 0
    signature = report["signature"]
    if signature is not None:
        assert set(signature) == {"issuer", "time"}
        assert all(v is None or isinstance(v, str) for v in signature.values())
        assert any(v is not None for v in signature.values())
    assert report["error"] is None


@given(manifest=manifests, state=json_values, results=json_values)
@example(manifest={"assertions": [{"label": []}]}, state=None, results=None)  # a label that is not text (#75)
@example(manifest={"assertions": [{"label": {"c2pa.actions": 1}}]}, state=None, results=None)
@example(manifest={"assertions": 5}, state=None, results=None)  # a field that should be a list and is not
@example(manifest={"assertions": True}, state=None, results=None)
@example(manifest={"assertions": [{"label": "c2pa.actions", "data": {"actions": 7}}]}, state=None, results=None)
@example(manifest={"assertions": "c2pa.actions"}, state=None, results=None)
@example(manifest={}, state="Valid", results={"activeManifest": {"failure": 3}})
@example(manifest={}, state="Valid", results={"activeManifest": {"failure": {"code": "x"}}})
@example(manifest={"signature_info": [], "ingredients": {}, "claim_generator": 1}, state="", results=[])
def test_any_json_makes_a_report_with_the_documented_fields(manifest, state, results) -> None:
    report = to_report(manifest, state, results)
    assert_a_report(report)
    if not isinstance(manifest, dict):
        assert report == absent()  # nothing to report: the same body as a file with no manifest
        return
    assert report["present"] is True
    assert report["validation_state"] == (state if isinstance(state, str) and state else None)
    ingredients = manifest.get("ingredients")
    assert report["ingredients"] == (len(ingredients) if isinstance(ingredients, list) else 0)


@given(manifest=manifests, results=json_values)
def test_the_parts_of_a_report_never_raise_on_their_own(manifest, results) -> None:
    if isinstance(manifest, dict):
        actions, sources = claims(manifest)
        assert all(isinstance(a, str) and a for a in actions)
        assert all(isinstance(s, str) and s for s in sources) and len(set(sources)) == len(sources)
    codes = failure_codes(results)
    assert all(isinstance(code, str) and code for code in codes)
    signature = signature_of(manifest)
    assert signature is None or set(signature) == {"issuer", "time"}


# ── what a readable manifest says, among whatever else is in it ─────────────

names = st.text(min_size=1, max_size=8)
source_types = st.sampled_from(["trainedAlgorithmicMedia", "digitalCapture", "compositeSynthetic", "x"])


@st.composite
def action_entries(draw) -> tuple[Any, list[str], list[str]]:
    """One entry of an ``actions`` list, with the action name and source types a reader should take from it."""
    if draw(st.booleans()):
        junk = draw(json_values)
        return junk, *(_read(junk) if isinstance(junk, dict) else ([], []))
    entry: dict[str, Any] = {}
    name = draw(st.one_of(names, st.just(""), st.none(), st.integers()))
    if draw(st.booleans()):
        entry["action"] = name
    if draw(st.booleans()):
        entry["digitalSourceType"] = draw(st.one_of(source_types, st.just(""), st.integers()))
    if draw(st.booleans()):
        entry["parameters"] = draw(
            st.one_of(st.fixed_dictionaries({"digitalSourceType": st.one_of(source_types, st.none())}), json_values)
        )
    return entry, *_read(entry)


def _read(entry: dict[str, Any]) -> tuple[list[str], list[str]]:
    """The documented reading of one action: its name, then its own source type, then its parameters' one."""
    name = entry.get("action")
    found = [name] if isinstance(name, str) and name else []
    sources = [entry.get("digitalSourceType")]
    if isinstance(entry.get("parameters"), dict):
        sources.append(entry["parameters"].get("digitalSourceType"))
    return found, [s for s in sources if isinstance(s, str) and s]


@st.composite
def assertion_lists(draw) -> tuple[list[Any], list[str], list[str]]:
    assertions: list[Any] = []
    actions: list[str] = []
    sources: list[str] = []
    for _ in range(draw(st.integers(0, 4))):
        entries = draw(st.lists(action_entries(), max_size=4))
        listed = [entry for entry, _, _ in entries]
        kind = draw(st.sampled_from(["actions", "actions", "other label", "label not text", "no data", "not a dict"]))
        if kind == "actions":
            assertions.append({"label": draw(st.sampled_from(sorted(ACTION_LABELS))), "data": {"actions": listed}})
            for _entry, found, declared in entries:
                actions.extend(found)
                sources.extend(declared)
        elif kind == "other label":  # another assertion's actions are not this manifest's claim
            assertions.append(
                {"label": draw(st.sampled_from(["c2pa.hash.data", "stds.exif", ""])), "data": {"actions": listed}}
            )
        elif kind == "label not text":
            assertions.append(
                {"label": draw(st.sampled_from([["c2pa.actions"], {}, 1, None])), "data": {"actions": listed}}
            )
        elif kind == "no data":
            assertions.append({"label": "c2pa.actions", "data": draw(st.one_of(st.none(), st.just(listed), scalars))})
        else:
            assertions.append(draw(json_values.filter(lambda v: not isinstance(v, dict))))
    return assertions, actions, sources


@given(built=assertion_lists(), extra=st.dictionaries(st.text(max_size=6), json_values, max_size=3))
def test_actions_come_back_in_order_and_source_types_once_each(built, extra) -> None:
    assertions, actions, sources = built
    report = to_report({**extra, "assertions": assertions}, "Valid", None)
    assert_a_report(report)
    assert report["actions"] == actions  # every action, in the manifest's order, repeats included
    assert report["digital_source_types"] == list(dict.fromkeys(sources))  # first seen first, none twice


codes = st.one_of(names, st.just(""), st.none(), st.integers())


@given(
    failures=st.lists(st.one_of(st.fixed_dictionaries({"code": codes}), json_values), max_size=6),
    others=json_values,
)
def test_failure_codes_are_the_active_manifests_in_order(failures, others) -> None:
    want = [f["code"] for f in failures if isinstance(f, dict) and isinstance(f.get("code"), str) and f["code"]]
    results = {"activeManifest": {"failure": failures, "success": others}, "ingredientDeltas": others}
    assert failure_codes(results) == want
    assert to_report({}, "Invalid", results)["failures"] == want
    # Another manifest's failures are not this file's verdict.
    assert failure_codes({"other": {"failure": failures}}) == []
