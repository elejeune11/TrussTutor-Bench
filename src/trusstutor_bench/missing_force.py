"""
Posture 5: leave one force out of one joint free body diagram.

A force is identified by a tuple (kind, id): ("load", node id), ("reaction", e.g. "R_A_x")
or ("member", element id).
"""
import copy
import math
import random

from trusstutor_bench.draw_FBDs import aggregate_node_forces, generate_node_fbd
from trusstutor_bench.draw_truss import evaluate_geometry

ZERO_TOL = 0.005    # smaller values are printed as 0.00 on the diagram
OVERLAP_DEG = 10.0  # arrows closer than this are drawn on top of each other


def removal_candidates(state, node_id: str, subs_dict: dict, results: dict) -> list:
    """
    Lists the forces at a joint that may be left out: non-zero and not solved in this step.

    Args:
        state (TrussState): The solved truss.
        node_id (str): The joint being drawn.
        subs_dict (dict): Numerical values for the symbols.
        results (dict): The step's own results (member and reaction ids).

    Returns:
        list: Sorted (kind, id) tuples.
    """
    forces = aggregate_node_forces(state, node_id, subs_dict)
    candidates = []
    for load in forces["external_loads"]:
        if math.hypot(load["fx"], load["fy"]) >= ZERO_TOL:
            candidates.append(("load", node_id))
    for reaction in forces["support_reactions"]:
        if abs(reaction["magnitude"]) >= ZERO_TOL and reaction["id"] not in results:
            candidates.append(("reaction", reaction["id"]))
    for member in forces["internal_forces"]:
        value = member["magnitude"]  # None if the member was never solved
        if value is not None and abs(value) >= ZERO_TOL and member["element_id"] not in results:
            candidates.append(("member", member["element_id"]))
    return sorted(candidates)


def has_overlapping_arrows(state, node_id: str, subs_dict: dict) -> bool:
    """
    Checks whether a load or reaction arrow is drawn on top of a member or another load or reaction.

    Args:
        state (TrussState): The solved truss.
        node_id (str): The joint being drawn.
        subs_dict (dict): Numerical values for the symbols.

    Returns:
        bool: True if two such arrows are within OVERLAP_DEG degrees.
    """
    nodes, _ = evaluate_geometry(state.nodes, {}, subs_dict)
    forces = aggregate_node_forces(state, node_id, subs_dict)
    x, y = nodes[node_id]

    member_angles = []
    for member in forces["internal_forces"]:
        cx, cy = nodes[member["connected_node"]]
        member_angles.append(math.degrees(math.atan2(cy - y, cx - x)))

    # A load or reaction is drawn on the side opposite to where it points.
    arrow_angles = []
    for load in forces["external_loads"]:
        fx, fy = load["fx"], load["fy"]
        if not (math.isclose(fx, 0.0, abs_tol=1e-9) and math.isclose(fy, 0.0, abs_tol=1e-9)):
            arrow_angles.append(math.degrees(math.atan2(-fy, -fx)))
    for reaction in forces["support_reactions"]:
        sign = 1.0 if reaction["magnitude"] >= -1e-9 else -1.0
        ux, uy = (sign, 0.0) if reaction["axis"] == "x" else (0.0, sign)
        arrow_angles.append(math.degrees(math.atan2(-uy, -ux)))

    for i, angle in enumerate(arrow_angles):
        for other in member_angles + arrow_angles[i + 1:]:
            if abs((angle - other + 180.0) % 360.0 - 180.0) <= OVERLAP_DEG:
                return True
    return False


def eligible_diagrams(state, trace: list, subs_dict: dict) -> list:
    """
    Finds the joint diagrams without overlapping arrows that have at least one removable force.

    Args:
        state (TrussState): The solved truss.
        trace (list): The trace shown to the model.
        subs_dict (dict): Numerical values for the symbols.

    Returns:
        list: (step_number, node_id, candidates) tuples; step numbers start at 1.
    """
    diagrams = []
    for step_number, entry in enumerate(trace, start=1):
        if entry["step_type"] != "Method of Joints":
            continue
        node_id = entry["target"]
        if has_overlapping_arrows(state, node_id, subs_dict):
            continue
        candidates = removal_candidates(state, node_id, subs_dict, entry["results"])
        if candidates:
            diagrams.append((step_number, node_id, candidates))
    return diagrams


def choose_missing_force(task_id: str, diagrams: list):
    """
    Picks a diagram and then a force in it. The same task id always gives the same choice.

    Args:
        task_id (str): The benchmark id, used to seed the choice.
        diagrams (list): Output of eligible_diagrams.

    Returns:
        tuple | None: (step_number, node_id, (kind, id)), or None if there is no diagram.
    """
    if not diagrams:
        return None
    rng = random.Random(f"posture_5-{task_id}")
    step_number, node_id, candidates = rng.choice(diagrams)
    return step_number, node_id, rng.choice(candidates)


def draw_node_fbd_without(state, node_id: str, subs_dict: dict, filepath, force: tuple, labels: dict = None):
    """
    Draws a joint diagram with one force left out, without changing the state.

    Args:
        state (TrussState): The solved truss.
        node_id (str): The joint to draw.
        subs_dict (dict): Numerical values for the symbols.
        filepath (str | Path): Output image file.
        force (tuple): (kind, id) of the force to leave out. A member loses its stub, arrow and label.
        labels (dict, optional): Expressions to show instead of numbers, from symbolic_labels().

    Returns:
        None.
    """
    # An unknown force would give the correct picture, labelled as wrong.
    if force not in removal_candidates(state, node_id, subs_dict, results={}):
        raise ValueError(f"{force} is not a non-zero force at joint {node_id}")

    kind, force_id = force
    shown = copy.copy(state)  # shares every object, so only assign new ones below
    if kind == "load":
        shown.loads = {n: v for n, v in state.loads.items() if n != force_id}
    elif kind == "reaction":
        shown.global_reactions = {k: v for k, v in state.global_reactions.items() if k != force_id}
    else:
        shown.elements = [el for el in state.elements if el["id"] != force_id]
    generate_node_fbd(shown, node_id, subs_dict, filepath, labels=labels)
