"""
Loads a small OMOP CDM fixture and builds the vocabulary index.

The fixture is generated here rather than committed as opaque CSVs, and is the
same shape as the output of Omazesoft/cohort-lab-omop-demo. Synthetic. Fixed seed.
"""
from __future__ import annotations
import random, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retrieval.index import HybridIndex, Doc

CONDITIONS = [("E11.9", "Type 2 diabetes mellitus without complications"),
              ("I10", "Essential (primary) hypertension"),
              ("J45.909", "Unspecified asthma, uncomplicated"),
              ("N18.3", "Chronic kidney disease, stage 3"),
              ("I25.10", "Atherosclerotic heart disease of native coronary artery"),
              ("F32.9", "Major depressive disorder, single episode")]
DRUGS = [("860975", "Metformin hydrochloride 500 MG oral tablet"),
         ("197361", "Lisinopril 10 MG oral tablet"),
         ("311036", "Atorvastatin 20 MG oral tablet"),
         ("310798", "Insulin glargine 100 UNT/ML injection"),
         ("312961", "Sertraline 50 MG oral tablet"),
         ("745679", "Albuterol 0.09 MG/ACTUAT inhalant")]
MEASUREMENTS = [("4548-4", "Hemoglobin A1c"), ("2160-0", "Creatinine"),
                ("2093-3", "Cholesterol total"), ("8480-6", "Systolic blood pressure")]


def load_cdm(n_persons: int = 500, seed: int = 20260825):
    rng = random.Random(seed)
    person = list(range(1, n_persons + 1))
    return {
        "person": person,
        "person_age": {p: rng.randint(19, 89) for p in person},
        "person_conditions": {p: {c for c, _ in CONDITIONS if rng.random() < .28}
                              for p in person},
        "person_drugs": {p: {d for d, _ in DRUGS if rng.random() < .22}
                         for p in person},
    }


def build_index():
    idx = HybridIndex()
    for domain, table in (("Condition", CONDITIONS), ("Drug", DRUGS),
                          ("Measurement", MEASUREMENTS)):
        for code, name in table:
            idx.add(Doc(id=code, text=f"{name} ({domain}) code {code}",
                        meta={"kind": "concept", "domain": domain, "code": code}))
    # the mapping specification is retrievable too, so phenotype decisions can cite it
    idx.add(Doc(id="spec-descendants",
                text="Include descendants when the concept is a parent category; "
                     "excluding them silently shrinks the cohort.",
                meta={"kind": "spec"}))
    idx.add(Doc(id="spec-unmapped",
                text="Unmappable source codes load as concept_id 0 and are reported, "
                     "never dropped.",
                meta={"kind": "spec"}))
    valid = {c for c, _ in CONDITIONS} | {d for d, _ in DRUGS} | {m for m, _ in MEASUREMENTS}
    return idx, valid
