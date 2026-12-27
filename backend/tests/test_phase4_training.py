"""Phase 4: the training hides nothing, downloads no code and stops when it starts to memorise. No GPU is needed here."""

import json

import pytest

from finetuning.grader import CONFIG, best_epoch, dev_examples, overfits, trainer_settings, training_environment
from finetuning.grading import grade_evidence


def test_the_trainer_shows_every_step_and_hides_no_broken_loss(tmp_path):
    settings = trainer_settings(CONFIG, tmp_path, seed=1)
    assert settings["logging_steps"] == 1
    assert settings["logging_nan_inf_filter"] is False, "the library replaces broken losses by default"
    assert settings["report_to"] == "none", "nothing is sent to an outside service"
    assert settings["max_length"] == CONFIG["max_length"] >= 2048, "the default of 1024 would cut the passages"
    assert settings["model_init_kwargs"]["dtype"] == "bfloat16", "the default needs 400 MB more and does not fit"
    assert settings["model_init_kwargs"]["revision"] == CONFIG["revision"] and len(CONFIG["revision"]) == 40
    assert settings["seed"] == settings["data_seed"] == 1


def test_no_code_and_no_usage_data_goes_over_the_network(tmp_path):
    environment = training_environment(tmp_path)
    assert environment["USE_HUB_KERNELS"] == "NO", "the library downloads and runs code from the Hub by default"
    assert environment["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert all(str(tmp_path) in environment[name] for name in ("HF_HOME", "TMP", "TEMP")), "nothing goes to the system drive"


def epoch(number, loss, f1):
    return {"epoch": number, "loss_eval": loss, "macro_f1": f1}


def test_the_best_epoch_comes_from_the_validation_data():
    history = [epoch(0, 1.0, 0.3), epoch(1, 0.5, 0.7), epoch(2, 0.6, 0.65)]
    assert best_epoch(history)["epoch"] == 1
    assert best_epoch([epoch(1, 0.5, 0.7), epoch(2, 0.4, 0.7)])["epoch"] == 2, "the lower loss decides a tie"


def test_training_stops_when_the_validation_loss_rises():
    assert not overfits([epoch(0, 1.0, 0.3), epoch(1, 0.5, 0.7)])
    assert overfits([epoch(0, 1.0, 0.3), epoch(1, 0.5, 0.7), epoch(2, 0.6, 0.8)])
    assert not overfits([epoch(0, 1.0, 0.3)])


def test_the_dev_examples_come_from_the_saved_baseline():
    rows = dev_examples()
    assert len(rows) == 65 and len({row["id"] for row in rows}) == 65
    assert {row["label"] for row in rows} == {"sufficient", "partial", "insufficient"}
    for row in rows:
        assert len(row["passages"]) <= 5 and row["label"] == grade_evidence(row["quotes"], row["passages"])
        assert row["rule"] in ("sufficient", "partial", "insufficient")
        assert set(row["passages_in_use"]) <= set(row["passages"])
        if row["type"] == "unanswerable":
            assert row["label"] == "insufficient"
    json.dumps(rows)


def test_an_example_that_is_too_long_stops_the_training():
    """Cut passages would make the label wrong without any error."""
    from finetuning.grader import check_lengths

    check_lengths([10, 2048], 2048)
    with pytest.raises(SystemExit, match="2 examples"):
        check_lengths([10, 2049, 3000], 2048)


def test_the_second_view_holds_only_the_passages_that_reach_the_prompt():
    """The pipeline drops passages below its threshold. The label then says if the remaining ones hold the answer."""
    from finetuning.grader import passages_in_use

    row = {"id": "a", "passages": ["one", "two"], "label": "sufficient", "passages_in_use": ["two"], "label_in_use": "partial"}
    [seen] = passages_in_use([row])
    assert (seen["passages"], seen["label"], seen["id"]) == (["two"], "partial", "a")
    assert row["passages"] == ["one", "two"], "the first view stays as it is"


def test_the_scores_of_the_labels_are_not_rounded():
    """In 16 bits, the scores of a model have steps of 0.125. Two labels often tied, and the first one in the list won."""
    torch = pytest.importorskip("torch")
    from finetuning.grader import exact_scores

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = torch.nn.Linear(2, 3, bias=False, dtype=torch.bfloat16)
            self.lm_head.weight.data = torch.tensor([[20.0, 0.0], [20.0, 0.03], [20.0, 0.01]], dtype=torch.bfloat16)

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, hidden):
            return self.lm_head(hidden)

    model, hidden = Tiny(), torch.ones(1, 1, 2, dtype=torch.bfloat16)
    assert model(hidden).unique().numel() == 1, "all three labels have the same rounded score"
    with torch.no_grad(), exact_scores(model):
        found = model(hidden)[0, 0]
    assert found.dtype == torch.float32 and found.argmax() == 1
    assert found.argsort(descending=True).tolist() == [1, 2, 0]
    assert model(hidden).dtype == torch.bfloat16, "the training itself stays as it is"
