"""Removing one force from a joint diagram: which forces qualify, how one is chosen and how it is drawn."""
import copy
import math
import random
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import pytest
from matplotlib.text import Annotation

from trusstutor_bench.draw_FBDs import aggregate_node_forces, generate_node_fbd
from trusstutor_bench.missing_force import (
    choose_missing_force,
    draw_node_fbd_without,
    eligible_diagrams,
    has_overlapping_arrows,
    removal_candidates,
)
from trusstutor_bench.task_loader import TaskLoader
from trusstutor_bench.task_to_prompt_formative import _deduplicate_trace
from trusstutor_bench.truss_state import TrussState

TASKS_DIR = Path(__file__).parent.parent / "tasks"


def polar(degrees):
    """A point at distance 1 from the origin, at the given angle."""
    return (math.cos(math.radians(degrees)), math.sin(math.radians(degrees)))


def make_star(far_nodes, loads=None, reactions=None, forces=None):
    """Joint J at the origin with one member to each node in far_nodes."""
    nodes = {"J": (0, 0), **far_nodes}
    elements = [{"id": f"J{n}", "nodes": ("J", n)} for n in far_nodes]
    state = TrussState(nodes, elements, {}, loads or {})
    state.global_reactions = reactions or {}
    state.known_forces = forces if forces is not None else {el["id"]: 10.0 for el in elements}
    return state


# --- candidates ---

def test_candidates_cover_load_reaction_and_member_sorted():
    """Loads, reactions and members can all be removed; the list is sorted."""
    state = make_star({"N": (0, 1), "E": (1, 0)}, loads={"J": (0, -5)},
                       reactions={"R_J_x": -3}, forces={"JN": -2, "JE": 7})

    assert removal_candidates(state, "J", {}, results={}) == [
        ("load", "J"), ("member", "JE"), ("member", "JN"), ("reaction", "R_J_x")]


def test_forces_that_print_as_zero_are_never_candidates():
    """A force drawn as 0.00 is never removed."""
    state = make_star({"E": (1, 0), "N": (0, 1), "W": (-1, 0)}, loads={"J": (0.003, 0.003)},
                       reactions={"R_J_x": 0, "R_J_y": -0.0049},
                       forces={"JE": 0.0049, "JN": -0.0049, "JW": -0.005})

    assert removal_candidates(state, "J", {}, results={}) == [("member", "JW")]


def test_zero_rule_applies_after_substitution():
    """Symbolic forces are judged by their numerical value."""
    state = make_star({"E": (1, 0)}, loads={"J": (0, "-P")}, forces={"JE": "P"})

    assert removal_candidates(state, "J", {"P": 0}, results={}) == []
    assert removal_candidates(state, "J", {"P": 4}, results={}) == [("load", "J"), ("member", "JE")]


def test_forces_listed_in_the_step_results_are_never_candidates():
    """A force solved in this step is never removed, or the text would contradict the diagram."""
    state = make_star({"E": (1, 0), "N": (0, 1)}, reactions={"R_J_x": -3, "R_J_y": 2})

    candidates = removal_candidates(state, "J", {}, results={"JE": "10", "R_J_x": "-3"})

    assert candidates == [("member", "JN"), ("reaction", "R_J_y")]


def test_unsolved_member_is_not_a_candidate():
    """A member without a value is never removed."""
    state = make_star({"E": (1, 0), "N": (0, 1)}, forces={"JE": 4})

    assert removal_candidates(state, "J", {}, results={}) == [("member", "JE")]


# --- overlap ---

@pytest.mark.parametrize("loads, reactions, member_angle, expected", [
    # A downward load is drawn ABOVE the joint
    ({"J": (0, -5)}, {}, 90, True),
    ({"J": (0, -5)}, {}, -90, False),
    # A rightward load is drawn on the LEFT
    ({"J": (5, 0)}, {}, 180, True),
    ({"J": (5, 0)}, {}, 0, False),
    # Reactions: positive is drawn below / left, negative above / right
    ({}, {"R_J_y": 3}, -90, True),
    ({}, {"R_J_y": 3}, 90, False),
    ({}, {"R_J_y": -3}, 90, True),
    ({}, {"R_J_x": -3}, 0, True),
    # A zero reaction is still drawn (as positive); a zero load is not drawn
    ({}, {"R_J_y": 0}, -90, True),
    ({"J": (0, 0)}, {}, 0, False),
    # 10 degree limit, on both sides
    ({"J": (0, -5)}, {}, 99, True),
    ({"J": (0, -5)}, {}, 101, False),
    ({"J": (0, -5)}, {}, 81, True),
    ({"J": (0, -5)}, {}, 79, False),
    # Wrap-around: side at 180 degrees, member at -175 degrees
    ({"J": (5, 0)}, {}, -175, True),
])
def test_overlap_of_load_or_reaction_with_a_member(loads, reactions, member_angle, expected):
    """A load or reaction within 10 degrees of a member counts as overlapping."""
    state = make_star({"M": polar(member_angle)}, loads=loads, reactions=reactions)

    assert has_overlapping_arrows(state, "J", {}) is expected


def test_overlap_between_load_and_reaction_on_the_same_side():
    """A load and a reaction drawn on the same side overlap."""
    same_side = make_star({"M": (0, 1)}, loads={"J": (5, 0)}, reactions={"R_J_x": 3})
    opposite = make_star({"M": (0, 1)}, loads={"J": (5, 0)}, reactions={"R_J_x": -3})

    assert has_overlapping_arrows(same_side, "J", {}) is True
    assert has_overlapping_arrows(opposite, "J", {}) is False


def test_members_on_top_of_each_other_do_not_count():
    """Only loads and reactions can hide another arrow."""
    state = make_star({"E": (1, 0), "F": (2, 0)})

    assert has_overlapping_arrows(state, "J", {}) is False


# --- eligible diagrams ---

def test_eligible_diagrams_keeps_usable_joint_steps_with_trace_numbering():
    """Only usable joint steps are kept, numbered as in the student's work."""
    nodes = {"A": (0, 0), "B": (1, 0), "C": (0, 1)}
    elements = [{"id": "AB", "nodes": ("A", "B")}, {"id": "AC", "nodes": ("A", "C")}]
    # The load at B is drawn on the left of B, on top of member AB
    state = TrussState(nodes, elements, {}, {"B": (5, 0)})
    state.known_forces = {"AB": 10, "AC": 0}
    trace = [
        {"step_type": "Global Statics", "target": "Entire Truss", "results": {}},
        {"step_type": "Method of Joints", "target": "A", "results": {"AC": "0"}},
        {"step_type": "Method of Joints", "target": "B", "results": {}},   # overlap
        {"step_type": "Method of Joints", "target": "C", "results": {}},   # only a zero force
    ]

    assert eligible_diagrams(state, trace, {}) == [(2, "A", [("member", "AB")])]


# --- seeded choice ---

DIAGRAMS = [
    (2, "A", [("member", "AB"), ("reaction", "R_A_y")]),
    (3, "B", [("load", "B"), ("member", "BC"), ("member", "BD")]),
    (5, "C", [("member", "CD")]),
]


def test_choice_is_seeded_by_task_id():
    """The same task id always gives the same diagram and force."""
    for task_id in ("TRUSS_0001", "TRUSS_0002", "my_new_task"):
        rng = random.Random(f"posture_5-{task_id}")
        step_number, node_id, candidates = rng.choice(DIAGRAMS)

        assert choose_missing_force(task_id, DIAGRAMS) == (step_number, node_id, rng.choice(candidates))


def test_choice_reaches_every_diagram_and_only_listed_forces():
    """Different task ids reach every diagram and force, and nothing else."""
    chosen = {choose_missing_force(f"TRUSS_{i:04d}", DIAGRAMS) for i in range(300)}

    assert chosen == {(step, node, force) for step, node, cands in DIAGRAMS for force in cands}


def test_choice_without_any_diagram_is_none():
    """No diagram gives no choice."""
    assert choose_missing_force("TRUSS_0001", []) is None


def test_real_example_never_offers_zero_or_listed_forces():
    """On example task 0001 every candidate is a visible force from another step."""
    task = TaskLoader.load_directory(str(TASKS_DIR))["TRUSS_0001"]
    subs = {"P": 50.0, **task.drawing_variables}
    recipe = task.solution_recipe
    state = recipe[1]["function"](sampled_vars=subs, **recipe[1]["inputs"])
    recipe[2]["function"](state, **recipe[2]["inputs"])
    recipe[3]["function"](state, **recipe[3]["inputs"])
    trace = _deduplicate_trace(state.trace)

    diagrams = eligible_diagrams(state, trace, subs)

    assert diagrams
    for step_number, node_id, candidates in diagrams:
        entry = trace[step_number - 1]
        assert (entry["step_type"], entry["target"]) == ("Method of Joints", node_id)
        forces = aggregate_node_forces(state, node_id, subs)
        values = {f["element_id"]: f["magnitude"] for f in forces["internal_forces"]}
        values.update({r["id"]: r["magnitude"] for r in forces["support_reactions"]})
        for kind, force_id in candidates:
            assert force_id not in entry["results"]
            if kind != "load":
                assert abs(values[force_id]) >= 0.005


# --- drawing ---

FORCES = [("load", "A"), ("reaction", "R_A_y"), ("member", "AB")]


def make_state():
    """Joint A with a load (up-left), two reactions and two members; all values distinct."""
    nodes = {"A": (0, 0), "B": (4, 0), "C": (2, 3)}
    elements = [{"id": "AB", "nodes": ("A", "B")}, {"id": "AC", "nodes": ("A", "C")}]
    state = TrussState(nodes, elements, {"A": ["x", "y"]}, {"A": (-3, 4)})
    state.global_reactions = {"R_A_x": -7, "R_A_y": 8}
    state.known_forces = {"AB": 11, "AC": -12}
    return state


def artists(draw):
    """Runs a drawing call; returns every line/arrow/label on the axes and the drawing scale."""
    found, scale = Counter(), {}

    def record(*args, **kwargs):
        fig, ax = plt.gcf(), plt.gca()
        for line in ax.lines:
            found[("line", tuple(line.get_xydata().round(6).ravel().tolist()))] += 1
        for text in ax.texts:
            if isinstance(text, Annotation):
                ends = (*text.xy, *text.xyann)
                found[("arrow", tuple(round(float(v), 6) for v in ends))] += 1
            else:
                position = tuple(round(float(v), 6) for v in text.get_position())
                found[("label", text.get_text(), position)] += 1
        ax.apply_aspect()
        origin, unit = ax.transData.transform([(0, 0), (1, 1)])
        scale.update(inches=tuple(fig.get_size_inches()), limits=(ax.get_xlim(), ax.get_ylim()),
                     pixels_per_unit=tuple((unit - origin).round(6)))

    with patch("matplotlib.pyplot.savefig", record):
        draw()
    return found, scale


@pytest.mark.parametrize("force, removed_kinds, removed_label", [
    (("load", "A"), ["arrow", "label"], "5"),
    (("reaction", "R_A_x"), ["arrow", "label"], "$R_{Ax}$ = 7.00"),
    (("reaction", "R_A_y"), ["arrow", "label"], "$R_{Ay}$ = 8.00"),
    (("member", "AC"), ["arrow", "label", "line"], "$F_{AC}$ = -12.00"),
])
def test_only_the_chosen_force_disappears(tmp_path, force, removed_kinds, removed_label):
    """Nothing else is added, moved or removed."""
    state = make_state()

    before, _ = artists(lambda: generate_node_fbd(state, "A", {}, filepath=tmp_path / "x.png"))
    after, _ = artists(lambda: draw_node_fbd_without(state, "A", {}, tmp_path / "x.png", force))

    assert after - before == Counter()                      # nothing new, nothing moved
    removed = before - after
    assert sorted(item[0] for item in removed.elements()) == removed_kinds
    assert [item[1] for item in removed if item[0] == "label"] == [removed_label]


@pytest.mark.parametrize("force", FORCES)
def test_original_state_is_unchanged(tmp_path, force):
    """Drawing without a force does not modify the solved truss."""
    state = make_state()
    names = ("nodes", "elements", "loads", "global_reactions", "known_forces")
    objects = {name: getattr(state, name) for name in names}
    values = copy.deepcopy(objects)

    draw_node_fbd_without(state, "A", {}, tmp_path / "x.png", force)

    for name in names:
        assert getattr(state, name) is objects[name], name
        assert getattr(state, name) == values[name], name


@pytest.mark.parametrize("force", FORCES)
def test_remaining_elements_are_not_moved_or_rescaled(tmp_path, force):
    """The saved image may be cropped tighter (member AB), but the drawing itself is the same."""
    state = make_state()

    before, scale_before = artists(
        lambda: generate_node_fbd(state, "A", {}, filepath=tmp_path / "x.png"))
    after, scale_after = artists(
        lambda: draw_node_fbd_without(state, "A", {}, tmp_path / "x.png", force))

    assert after and not after - before
    assert scale_after == scale_before


@pytest.mark.parametrize("force", [("load", "B"), ("reaction", "R_B_y"), ("member", "BC")])
def test_force_that_is_not_at_the_joint_is_refused(tmp_path, force):
    """Otherwise an unchanged (correct) picture would be labelled as wrong."""
    with pytest.raises(ValueError):
        draw_node_fbd_without(make_state(), "A", {}, tmp_path / "x.png", force)


def test_modified_diagram_keeps_the_label_override(tmp_path):
    """A symbolic label stays on the remaining forces."""
    labels = {("member", "AB"): "P/3", ("member", "AC"): "2*P"}

    found, _ = artists(lambda: draw_node_fbd_without(
        make_state(), "A", {}, tmp_path / "x.png", ("member", "AC"), labels=labels))

    texts = [item[1] for item in found if item[0] == "label"]
    assert "$F_{AB}$ = P/3" in texts and not any("2*P" in text for text in texts)
