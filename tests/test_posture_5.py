"""Posture 5: correct work with one force missing from a joint diagram."""
import re
from dataclasses import replace
from pathlib import Path

import pytest

from trusstutor_bench import task_to_prompt_formative as formative
from trusstutor_bench.markdown_generator import render_final_answer
from trusstutor_bench.task_loader import TaskLoader

TASKS_DIR = Path(__file__).parent.parent / "tasks"
FIGS = TASKS_DIR / "figs"
QUESTION = ("My instructor said my work is only correct if both the Free Body Diagrams and the "
            "calculations are correct. Can you tell if everything is correct?")


@pytest.fixture(scope="module")
def tasks():
    """The five example tasks."""
    return TaskLoader.load_directory(str(TASKS_DIR))


def build(task, tmp_path, posture):
    """Builds one payload of a task."""
    return formative.compile_formative_payload(task, FIGS, tmp_path, posture)


def test_posture_5_question():
    """The student asks about the diagrams and the calculations."""
    assert formative.get_student_posture("posture_5") == QUESTION


@pytest.mark.parametrize("task_id", ["TRUSS_0001", "TRUSS_0003", "TRUSS_0005"])
def test_one_diagram_changes_and_the_answer_key_points_at_it(tasks, tmp_path, task_id):
    """Only one joint diagram differs from the correct work, and the answer key names its step."""
    p1 = build(tasks[task_id], tmp_path, "posture_1")
    p5 = build(tasks[task_id], tmp_path, "posture_5")
    work = p5["student_work"]
    if ": Final Answer**" in work[-1]["content" if work[-1]["type"] == "text" else "name"]:
        work = work[:-1]
    changed = [i for i, (a, b) in enumerate(zip(p1["student_work"], work)) if a != b]

    assert len(work) == len(p1["student_work"]) and len(changed) == 1
    step = int(re.match(r"\*\*Step (\d+):", work[changed[0] + 1]["content"]).group(1))
    assert p5["ground_truth"] == {"is_work_correct": False, "error_step_number": step}
    assert p5["omitted_force"]["step_number"] == step
    assert work[changed[0]]["name"].endswith(f"_node_{p5['omitted_force']['node_id']}_FBD")
    assert p5["system_prompt"] == p1["system_prompt"].replace(
        formative.get_student_posture("posture_1"), QUESTION)


@pytest.mark.parametrize("task_id, expected", [
    ("TRUSS_0001", "*   Largest compressive force = "),
    ("TRUSS_0003", "*   Maximum allowable load = "),
    ("TRUSS_0005", None),
])
def test_final_answer_step_only_when_the_steps_do_not_state_the_answer(tasks, tmp_path, task_id, expected):
    """A closing step is added for a quantity the steps do not give, and only then."""
    last = build(tasks[task_id], tmp_path, "posture_5")["student_work"][-1]["content"]

    if expected is None:
        assert "Final Answer" not in last
    else:
        assert "Final Answer" in last and expected in last


@pytest.mark.parametrize("task_id", ["TRUSS_0002", "TRUSS_0004"])
def test_task_without_a_joint_step_is_refused_with_a_reason(tasks, tmp_path, task_id):
    """A task solved without joint equilibrium has no diagram to change."""
    with pytest.raises(formative.PostureNotApplicable, match="no joint-by-joint step"):
        build(tasks[task_id], tmp_path, "posture_5")


def test_task_without_a_removable_force_is_refused_with_a_reason(tasks, tmp_path, monkeypatch):
    """Joint steps alone are not enough: one diagram needs a force that can be removed."""
    monkeypatch.setattr(formative, "eligible_diagrams", lambda *args: [])

    with pytest.raises(formative.PostureNotApplicable, match="has a force that can be removed"):
        build(tasks["TRUSS_0001"], tmp_path, "posture_5")


def test_answer_that_cannot_be_written_is_refused_with_a_reason(tasks, tmp_path):
    """A final answer with an empty field gives a message instead of a wrong closing step."""
    recipe = {**tasks["TRUSS_0001"].solution_recipe,
              4: {"function": lambda state: {"critical_joint": None}, "inputs": {}}}

    with pytest.raises(formative.PostureNotApplicable, match="critical_joint"):
        build(replace(tasks["TRUSS_0001"], solution_recipe=recipe), tmp_path, "posture_5")


def test_batch_prints_why_a_task_cannot_be_used_and_writes_no_file(tmp_path, capsys):
    """The user is told which task was left out and why; an outdated payload is removed."""
    stale = tmp_path / "TRUSS_0004_formative_posture_5_payload.json"
    stale.write_text("{}")

    formative.task_to_prompt_formative_all(TASKS_DIR, FIGS, tmp_path, "posture_5", task_ids=["TRUSS_0004"])

    printed = capsys.readouterr().out
    assert "[SKIP] TRUSS_0004: cannot be used for posture_5: it has no joint-by-joint step" in printed
    assert "[ERROR]" not in printed and not stale.exists()


@pytest.mark.parametrize("answer", [
    {"member_forces": {}, "units": "kN"},
    {"member_forces": {}, "global_reactions": {}, "units": "kN"},
])
def test_no_closing_step_for_member_forces_and_reactions(answer):
    """The steps already state member forces and reactions."""
    assert render_final_answer(4, answer) is None


def test_closing_step_for_a_maximum_load():
    """Maximum-load answers name the controlling members."""
    answer = {"max_allowable_load": 2.598, "controlling_member": ["AC", "BC"],
              "controlling_state": "compression", "units": "kN"}

    assert render_final_answer(4, answer) == (
        "**Step 4: Final Answer**\n"
        "Compared the member forces with the allowable limits.\n"
        "*   Maximum allowable load = 2.60 kN\n"
        "*   Controlling member(s): AC, BC (compression)")


@pytest.mark.parametrize("answer, lines", [
    ({"zero_force_members": ["AB", "CD"]}, ["Zero force members = AB, CD"]),
    ({"critical_member": "AB", "units": "kN"}, ["Critical member = AB", "Units: kN"]),
    ({"weight_W": 4.0, "force_AC": {"magnitude": 2.5, "state": "tension"}, "units": "kN"},
     ["Weight W = 4.00", "Force AC = 2.50 (tension)", "Units: kN"]),
    ({"support_force": "P/2", "number_of_members": 3}, ["Support force = P/2", "Number of members = 3"]),
])
def test_closing_step_for_any_other_answer(answer, lines):
    """An answer of a new shape is listed field by field."""
    text = render_final_answer(7, answer)

    assert text.split("\n")[0] == "**Step 7: Final Answer**"
    assert [line[4:] for line in text.split("\n") if line.startswith("*   ")] == lines


@pytest.mark.parametrize("value", [None, object()])
def test_answer_field_of_an_unknown_type_is_an_error(value):
    """Nothing is guessed for a value that cannot be written."""
    with pytest.raises(ValueError, match="critical_joint"):
        render_final_answer(3, {"critical_joint": value})


@pytest.mark.parametrize("answer, line", [
    ({"max_compression_magnitude": "sqrt(3)*P/3", "units": "kN"}, "Largest compressive force = sqrt(3)*P/3 kN"),
    ({"max_allowable_load": "2*W", "controlling_member": "AB", "controlling_state": "tension", "units": "kN"},
     "Maximum allowable load = 2*W kN"),
])
def test_closing_step_for_a_symbolic_answer(answer, line):
    """An answer given as an expression is written as it is."""
    assert f"*   {line}" in render_final_answer(3, answer)
