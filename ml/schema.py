from pydantic import BaseModel, field_validator
from typing import Literal

FEATURE_ORDER = [
    "age", "gender", "fever", "cold", "rigor", "fatigue", "headache",
    "bitter_tongue", "vomiting", "diarrhoea", "convulsion", "anaemia",
    "jaundice", "cocacola_urine", "hypoglycaemia", "prostration", "hyperpyrexia",
]

# Maps raw CSV column names → canonical names used in FEATURE_ORDER
COLUMN_RENAME = {
    "sex": "gender",
    "headace": "headache",
    "vomitting": "vomiting",
    "diarrhea": "diarrhoea",
    "Convulsion": "convulsion",
    "Anemia": "anaemia",
    "jundice": "jaundice",
    "hypoglycemia": "hypoglycaemia",
    "prostraction": "prostration",
    "severe_maleria": "severity",
}

SYMPTOM_FEATURES = [f for f in FEATURE_ORDER if f not in ("age", "gender")]

SYMPTOM_LABELS = {
    "fever": "Fever",
    "cold": "Cold",
    "rigor": "Rigor",
    "fatigue": "Fatigue",
    "headache": "Headache",
    "bitter_tongue": "Bitter Tongue",
    "vomiting": "Vomiting",
    "diarrhoea": "Diarrhoea",
    "convulsion": "Convulsion",
    "anaemia": "Anaemia",
    "jaundice": "Jaundice",
    "cocacola_urine": "Coca-Cola Coloured Urine",
    "hypoglycaemia": "Hypoglycaemia",
    "prostration": "Prostration",
    "hyperpyrexia": "Hyperpyrexia",
}


class PatientInput(BaseModel):
    age: int
    gender: int
    fever: int = 0
    cold: int = 0
    rigor: int = 0
    fatigue: int = 0
    headache: int = 0
    bitter_tongue: int = 0
    vomiting: int = 0
    diarrhoea: int = 0
    convulsion: int = 0
    anaemia: int = 0
    jaundice: int = 0
    cocacola_urine: int = 0
    hypoglycaemia: int = 0
    prostration: int = 0
    hyperpyrexia: int = 0

    @field_validator("age")
    @classmethod
    def age_range(cls, v):
        if not (0 <= v <= 120):
            raise ValueError("Age must be between 0 and 120.")
        return v

    @field_validator(
        "gender", "fever", "cold", "rigor", "fatigue", "headache",
        "bitter_tongue", "vomiting", "diarrhoea", "convulsion", "anaemia",
        "jaundice", "cocacola_urine", "hypoglycaemia", "prostration", "hyperpyrexia",
    )
    @classmethod
    def binary_field(cls, v):
        if v not in (0, 1):
            raise ValueError("Binary fields must be 0 or 1.")
        return v

    def to_vector(self):
        d = self.model_dump()
        return [[d[f] for f in FEATURE_ORDER]]

    def symptom_count(self):
        return sum(getattr(self, s) for s in SYMPTOM_FEATURES)
