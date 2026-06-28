import pytest
from pydantic import ValidationError

from ml.schema import FEATURE_ORDER, PatientInput


def make_input(**kwargs):
    defaults = {
        "age": 25, "gender": 1,
        "fever": 0, "cold": 0, "rigor": 0, "fatigue": 0, "headache": 0,
        "bitter_tongue": 0, "vomiting": 0, "diarrhoea": 0, "convulsion": 0,
        "anaemia": 0, "jaundice": 0, "cocacola_urine": 0,
        "hypoglycaemia": 0, "prostration": 0, "hyperpyrexia": 0,
    }
    defaults.update(kwargs)
    return PatientInput(**defaults)


def test_valid_input():
    inp = make_input(age=30, gender=0, fever=1)
    assert inp.age == 30
    assert inp.fever == 1


def test_age_too_high():
    with pytest.raises(ValidationError):
        make_input(age=200)


def test_age_negative():
    with pytest.raises(ValidationError):
        make_input(age=-1)


def test_invalid_binary():
    with pytest.raises(ValidationError):
        make_input(fever=2)


def test_feature_order_length():
    assert len(FEATURE_ORDER) == 17


def test_to_vector_order():
    inp = make_input(age=10, gender=1, fever=1, anaemia=1)
    v = inp.to_vector()[0]
    assert v[0] == 10   # age
    assert v[1] == 1    # gender
    assert v[2] == 1    # fever
    assert v[11] == 1   # anaemia


def test_symptom_count():
    inp = make_input(fever=1, headache=1, anaemia=1)
    assert inp.symptom_count() == 3
