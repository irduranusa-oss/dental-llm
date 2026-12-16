import pytest

from server.provider_independence import independence_status, refuse_training, research_plan, validate_sft_row


def test_independence_forbids_private_openai_side_channels():
    status = independence_status()
    assert status["openai_embeddings_for_private_memory"] == "forbidden"
    assert status["openai_finetune_for_private_memory"] == "forbidden"
    assert status["research"]["extra_openai_research_endpoint"] == "forbidden"
    assert status["vllm_connected"] is False
    assert status["gpu_authorized"] is False


def test_training_refuses_without_authorization(monkeypatch):
    monkeypatch.delenv("TLANTEPAHTIC_TRAINING_AUTHORIZED", raising=False)
    monkeypatch.delenv("TLANTEPAHTIC_GPU_AUTHORIZED", raising=False)
    with pytest.raises(PermissionError, match="supervised_training_not_authorized"):
        refuse_training()
    monkeypatch.setenv("TLANTEPAHTIC_TRAINING_AUTHORIZED", "1")
    with pytest.raises(PermissionError, match="gpu_not_authorized"):
        refuse_training()


def test_sft_schema_rejects_private_rows():
    with pytest.raises(ValueError, match="private_sft"):
        validate_sft_row({
            "system": "s", "user": "u", "assistant": "a", "split": "train",
            "synthetic": True, "private": True,
        })
    row = validate_sft_row({
        "system": "s", "user": "u", "assistant": "a", "split": "eval",
        "synthetic": True, "private": False,
    })
    assert row["split"] == "eval"
    plan = research_plan(["how does the four-memory contract fail closed?"])
    assert plan["external_providers"] == []
    assert plan["private_packets_leave_process"] is False
