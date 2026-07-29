"""Dataset converters: label mapping only (network paths not unit-tested)."""
from convert_dataset import (map_climate, map_creak, map_fever,
                             map_misconceptions, map_scifact)


def test_misconceptions_extracts_statement():
    row = {"idx": 4, "targets": ["F"],
           "inputs": "Is the following statement true or false? Output T for true and F for false.\n"
                     "Q: Humans use only 10 percent of their brains.\nA:"}
    r = map_misconceptions(row)
    assert r == {"id": "misc_4", "claim": "Humans use only 10 percent of their brains.",
                 "label": "false", "status": "settled"}


def test_misconceptions_true_target():
    row = {"idx": 1, "targets": ["T"], "inputs": "...\nQ: Water is made of hydrogen and oxygen.\nA:"}
    assert map_misconceptions(row)["label"] == "true"


def test_misconceptions_unparseable_skipped():
    assert map_misconceptions({"idx": 0, "targets": ["T"], "inputs": "no q/a markers"}) is None


def test_scifact_mapping():
    assert map_scifact({"claim_id": 3, "claim": "X inhibits Y.", "verdict": "SUPPORT"})["label"] == "true"
    assert map_scifact({"claim_id": 3, "claim": "X inhibits Y.", "verdict": "CONTRADICT"})["label"] == "false"
    nei = map_scifact({"claim_id": 3, "claim": "X inhibits Y.", "verdict": "NEI"})
    assert nei["label"] is None and nei["status"] == "unresolvable"


def test_creak_true():
    r = map_creak({"ex_id": "train_1", "sentence": " A claim. ", "label": "true"})
    assert r == {"id": "creak_train_1", "claim": "A claim.", "label": "true",
                 "status": "settled"}


def test_creak_bad_label_skipped():
    assert map_creak({"ex_id": "x", "sentence": "s", "label": "maybe"}) is None


def test_fever_mapping():
    assert map_fever({"id": "9", "claim": "c", "label": "SUPPORTS"})["label"] == "true"
    assert map_fever({"id": "9", "claim": "c", "label": "REFUTES"})["label"] == "false"
    assert map_fever({"id": "9", "claim": "c", "label": "NOT ENOUGH INFO"}) is None


def test_climate_mapping():
    assert map_climate({"claim_id": "1", "claim": "c", "claim_label": 0})["label"] == "true"
    assert map_climate({"claim_id": "1", "claim": "c", "claim_label": 1})["label"] == "false"
    assert map_climate({"claim_id": "1", "claim": "c", "claim_label": 2})["label"] is None   # NEI
    assert map_climate({"claim_id": "1", "claim": "c", "claim_label": 3})["label"] is None   # DISPUTED
    assert map_climate({"claim_id": "1", "claim": "c", "claim_label": 9}) is None
    assert map_climate({"claim_id": "1", "claim": "c", "claim_label": "0"}) is None
