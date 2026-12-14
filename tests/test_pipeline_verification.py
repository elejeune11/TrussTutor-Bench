import sys

import pytest

import run_pipeline
import run_pipeline_formative


@pytest.mark.parametrize("pipeline, prompts_folder", [
    (run_pipeline, "prompts"),
    (run_pipeline_formative, "prompts_formative"),
])
def test_broken_task_stops_the_pipeline_before_any_api_call(pipeline, prompts_folder, tmp_path, monkeypatch):
    """A task that fails verification stops the run, even if payloads are already there."""
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "example_TRUSS_9999.py").write_text("broken = \n")
    (tmp_path / prompts_folder).mkdir()
    (tmp_path / prompts_folder / "TRUSS_9999_payload.json").write_text("{}")
    calls = []

    async def fake_run(*args, **kwargs):
        calls.append(args)
        return 0

    monkeypatch.setattr(pipeline, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "run_all_concurrently", fake_run)
    monkeypatch.setattr(sys, "argv", ["pipeline", "-m", "deepseek-flash", "--skip-prompt-generation"])

    pipeline.main()

    assert calls == []
