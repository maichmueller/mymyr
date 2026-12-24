"""Encoders stored in the options form 1 (records, pickles and definition texts whose options name ``target_sources``)
load with the fingerprint, the names and the arrays they were stored with (encoding_stored_forms.py describes the cases
and writes them)."""

import pytest

import encoding_fixtures as fixtures
import encoding_stored_forms as forms


@pytest.fixture(scope="module")
def stored():
    return fixtures.load(forms.PATH)


@pytest.mark.parametrize("name", forms.case_names())
def test_a_stored_encoder_keeps_its_identity_and_its_arrays(stored, name):
    assert forms.check_case(name, stored[name]) == []


def test_every_stored_form_has_a_case(stored):
    assert sorted(stored) == sorted(forms.case_names())


def test_a_changed_batch_is_reported(stored):
    name = "flat/targets/goal"
    case = stored[name]
    batch = dict(case["outputs"]["batch"], target_entity="<i4[0] 0")
    lines = forms.check_case(name, {"inputs": case["inputs"], "outputs": dict(case["outputs"], batch=batch)})
    assert len(lines) == 1 and f"{name}: pickle: batch: target_entity: expected" in lines[0]
