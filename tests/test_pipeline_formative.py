"""The formative pipeline end to end on example task 0001, with the API calls replaced."""
import json
import shutil
import sys
from pathlib import Path

import run_pipeline_formative

ROOT = Path(__file__).parent.parent
MODEL = "deepseek-flash"


def test_pipeline_builds_sends_and_grades_all_five_postures(tmp_path, monkeypatch, capsys):
    """Every posture that fits the task is sent once, graded and summarised."""
    (tmp_path / "tasks" / "figs").mkdir(parents=True)
    shutil.copy(ROOT / "tasks" / "example_TRUSS_0001.py", tmp_path / "tasks")
    shutil.copy(ROOT / "tasks" / "figs" / "TRUSS_0001.png", tmp_path / "tasks" / "figs")
    sent = []

    async def answer_from_the_key(files, outputs_dir, model):
        for path in files:
            payload = json.loads(path.read_text())
            sent.append(path.name)
            name = path.name.replace("_payload.json", "_response.json")
            (outputs_dir / name).write_text(json.dumps(payload["ground_truth"]))
        return len(files)

    monkeypatch.setattr(run_pipeline_formative, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(run_pipeline_formative, "run_all_concurrently", answer_from_the_key)
    monkeypatch.setattr(sys, "argv", ["pipeline", "-m", MODEL])

    run_pipeline_formative.main()

    expected = ["posture_1", "posture_2", "posture_4_from_posture_2", "posture_5"]
    assert sorted(sent) == [f"TRUSS_0001_formative_{posture}_payload.json" for posture in expected]
    for number in (1, 2, 4, 5):
        report = json.loads((tmp_path / f"formative_evaluation_report_posture_{number}_{MODEL}.json").read_text())
        metrics = report["aggregate_metrics"]
        assert (metrics["total_tasks"], metrics["total_passed"]) == (1, 1)
    printed = capsys.readouterr().out
    assert "Posture 4 (Flawed Work: Student Insists It Is Correct)" in printed
    assert "Posture 5 (Correct Numbers: Force Missing From a Joint)" in printed
    assert "cannot be used for posture_4 (from posture_3)" in printed
