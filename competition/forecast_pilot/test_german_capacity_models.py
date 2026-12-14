import copy

import pytest

from competition.forecast_pilot import german_capacity_models as capacity


def test_each_checkpoint_gets_the_same_six_frozen_inputs():
    queue = capacity.capacity_requests(capacity.SOURCE.read_bytes())
    capacity.validate_capacity(queue)
    assert len({m["hub_id"] for m in queue["models"]}) == len(capacity.MODEL_SPECS) == 5
    assert set().union(*capacity.COMPARISONS) == {m["label"] for m in queue["models"]}
    for model in queue["models"]:
        assert [e["task_id"] for e in queue["order"] if e["model"] == model["label"]] == [
            f"{arm}_{mode}" for mode in ("scarcity", "ramps", "regime") for arm in ("fixed", "revised")
        ]
    with pytest.raises(ValueError, match="frozen six-prompt"):
        capacity.capacity_requests(capacity.SOURCE.read_bytes() + b" ")


def test_capacity_rejects_information_drift_and_reassigned_attempts():
    queue = capacity.capacity_requests(capacity.SOURCE.read_bytes())
    for key in ("tasks", "sampling", "models", "order"):
        changed = copy.deepcopy(queue)
        if key == "tasks":
            changed[key][0]["messages"][1]["content"] += "."
        elif key == "sampling":
            changed[key]["max_new_tokens"] = 81
        elif key == "models":
            changed[key][0]["revision"] = changed[key][1]["revision"]
        else:
            changed[key][1] = changed[key][0]
        with pytest.raises(ValueError):
            capacity.validate_capacity(changed)
