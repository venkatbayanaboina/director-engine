"""P7 license gates (base-model allowlist, teacher guard) and the model registry."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import pytest  # noqa: E402
from training import registry as reg  # noqa: E402
from training.models import ModelNotAllowed, blocked_reason, check_base_model  # noqa: E402
from training.teacher import TeacherClient, TeacherRefused, check_teacher, teacher_from_env  # noqa: E402


@pytest.mark.parametrize(
    "model", ["Qwen/Qwen3-8B", "Qwen/Qwen3.5-9B", "Qwen/Qwen2.5-Coder-7B-Instruct", "google/gemma-4-12b-it"]
)
def test_approved_bases(model: str) -> None:
    assert check_base_model(model) == "Apache-2.0"


@pytest.mark.parametrize(
    "model",
    [
        "Qwen/Qwen2.5-3B-Instruct",
        "Qwen/Qwen2.5-72B-Instruct",
        "meta-llama/Llama-3.1-8B-Instruct",
        "gpt-4o-mini",
        "claude-sonnet",
        "some-org/random-7b",
    ],
)
def test_blocked_or_unknown_bases(model: str) -> None:
    with pytest.raises(ModelNotAllowed):
        check_base_model(model)


def test_blocked_reason_and_task_scoping() -> None:
    assert blocked_reason("meta-llama/Llama-3.1-8B") is not None
    assert blocked_reason("Qwen/Qwen3-8B") is None
    assert check_base_model("Wan-AI/Wan2.1-VACE-14B-diffusers", "adherence_lora") == "Apache-2.0"
    with pytest.raises(ModelNotAllowed):
        check_base_model("Qwen/Qwen3-8B", "adherence_lora")


def test_teacher_guard() -> None:
    assert check_teacher("http://localhost:8001/v1", "Qwen/Qwen3-Coder-30B-A3B-Instruct") == "Apache-2.0"
    assert check_teacher("https://my-vllm.example.org/v1", "deepseek-ai/DeepSeek-V3.2") == "MIT"
    for url, model in [
        ("https://api.openai.com/v1", "Qwen/Qwen3-Coder-30B-A3B-Instruct"),
        ("https://api.anthropic.com/v1", "deepseek-ai/DeepSeek-V3.2"),
        ("https://generativelanguage.googleapis.com/v1beta/openai", "deepseek-ai/DeepSeek-V3.2"),
        ("http://localhost:8001/v1", "gpt-4o"),
        ("http://localhost:8001/v1", "Qwen/Qwen2.5-72B-Instruct"),
    ]:
        with pytest.raises(TeacherRefused):
            check_teacher(url, model)


def test_teacher_env_disabled_by_default() -> None:
    assert teacher_from_env({}) is None
    with pytest.raises(TeacherRefused):
        teacher_from_env({"DE_TEACHER_ENABLED": "1"})
    with pytest.raises(TeacherRefused):
        teacher_from_env(
            {
                "DE_TEACHER_ENABLED": "1",
                "DE_TEACHER_BASE_URL": "https://api.openai.com/v1",
                "DE_TEACHER_MODEL": "x",
            }
        )


def _client(served_model: str, paraphrases: list[str]) -> TeacherClient:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "teacher.local"
        body = {
            "model": served_model,
            "choices": [{"message": {"content": json.dumps({"paraphrases": paraphrases})}}],
        }
        return httpx.Response(200, json=body)

    return TeacherClient(
        base_url="http://teacher.local/v1",
        model="Qwen/Qwen3-Coder-30B-A3B-Instruct",
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )


def test_teacher_client_filters_and_rechecks_model() -> None:
    c = _client(
        "Qwen/Qwen3-Coder-30B-A3B-Instruct",
        ["a red car parked on a wet street at night", "a street at night", '{"objects": []} red car'],
    )
    assert "test-key" not in repr(c)
    assert c.paraphrase("red car on a street at night", 3, ["car", "street"]) == [
        "a red car parked on a wet street at night"
    ]
    swapped = _client("gpt-4o", ["a red car on a street"])
    with pytest.raises(TeacherRefused):
        swapped.paraphrase("red car on a street", 1, ["car"])


def test_registry_flow(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    man = {"data_hash": "sha256:abc", "system_profile": "compact", "system_prompt_hashes": {"p": "sha256:1"}}
    (data / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    assert reg.data_profile(data) == ("compact", {"p": "sha256:1"})
    assert reg.data_profile(tmp_path / "missing") == ("full", {})
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("a: 1\nb: [1, 2]  # comment\n", encoding="utf-8")
    cfg2 = tmp_path / "cfg2.yaml"
    cfg2.write_text("b:\n  - 1\n  - 2\na: 1\n", encoding="utf-8")
    assert reg.config_hash(cfg) == reg.config_hash(cfg2)
    assert reg.data_hash(data) == "sha256:abc"

    path = tmp_path / "registry.json"
    r = reg.load(path)
    e = reg.register(
        r,
        model_id="scene-director-v1",
        base="Qwen/Qwen3-8B",
        task="scene_director",
        adapter_path="modal://ckpt/v1",
        training_data_hash=reg.data_hash(data),
        config_hash_=reg.config_hash(cfg),
        created_at="2026-12-29T00:00:00+00:00",
    )
    assert e.status == "draft" and e.license == "Apache-2.0"
    with pytest.raises(reg.RegistryError):
        reg.register(
            r, model_id="scene-director-v1", base="Qwen/Qwen3-8B", task="scene_director",
            adapter_path="x", training_data_hash="h", config_hash_="c",
        )  # fmt: skip
    with pytest.raises(ModelNotAllowed):
        reg.register(
            r, model_id="llama-v1", base="meta-llama/Llama-3.1-8B", task="scene_director",
            adapter_path="x", training_data_hash="h", config_hash_="c",
        )  # fmt: skip
    with pytest.raises(reg.RegistryError, match="eval report"):
        reg.promote(r, "scene-director-v1", "candidate", root=tmp_path)
    report = tmp_path / "report.md"
    report.write_text("# eval\n", encoding="utf-8")
    reg.promote(
        r, "scene-director-v1", "production", eval_report_path=str(report), metrics={"json_validity": 99.0}
    )
    reg.register(
        r, model_id="scene-director-v2", base="Qwen/Qwen3.5-9B", task="scene_director",
        adapter_path="y", training_data_hash="h", config_hash_="c",
    )  # fmt: skip
    reg.promote(r, "scene-director-v2", "production", eval_report_path=str(report))
    reg.save(r, path)
    again = reg.load(path)
    states = {m.model_id: m.status for m in again.models}
    assert states == {"scene-director-v1": "candidate", "scene-director-v2": "production"}
    assert json.loads(path.read_text(encoding="utf-8"))["schema"] == reg.REGISTRY_SCHEMA


def test_registry_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = tmp_path / "d.jsonl"
    data.write_text("{}\n", encoding="utf-8")
    cfg = tmp_path / "c.json"
    cfg.write_text('{"x": 1}', encoding="utf-8")
    path = tmp_path / "r.json"
    args = ["--registry", str(path)]
    assert (
        reg.main(
            [
                *args,
                "register",
                "--model-id",
                "sd-test",
                "--base",
                "Qwen/Qwen3-8B",
                "--adapter",
                "a",
                "--data",
                str(data),
                "--config",
                str(cfg),
            ]
        )
        == 0
    )
    assert reg.main([*args, "list"]) == 0
    assert "sd-test" in capsys.readouterr().out
    assert reg.main([*args, "promote", "sd-test", "--to", "candidate"]) == 2
    assert reg.main([*args, "show", "sd-test"]) == 0


def test_repo_registry_file_is_valid() -> None:
    r = reg.load(reg.REGISTRY_PATH)
    assert isinstance(r.models, list)


def test_system_profiles() -> None:
    from training.profiles import prompt_versions, system_prompts

    full, compact = system_prompts("full"), system_prompts("compact")
    assert len(compact["plan"]) < len(full["plan"]) / 3 and len(compact["edit"]) < len(full["edit"]) / 1.5
    for text in compact.values():
        assert "{{" not in text and "dolly_in" in text
    assert "48" in compact["plan"] and "order" in compact["edit"]
    assert prompt_versions("compact")["plan"].endswith("+compact-1")
    with pytest.raises(ValueError):
        system_prompts("tiny")
