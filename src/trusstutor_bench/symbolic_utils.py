import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations

# Single-letter names SymPy uses for its own objects. Parsing them as plain
# symbols avoids clashes with problem symbols such as "Q".
SYMPY_RESERVED_CLASH_NAMES = ("C", "O", "S", "I", "N", "E", "Q")

MAX_EXPRESSION_CHARS = 40  # longer expressions are left off the diagrams


def safe_sympify(val):
    """
    Parses a value into a SymPy expression, treating C, O, S, I, N, E and Q as plain symbols.

    Args:
        val: String or other value to parse.

    Returns:
        SymPy expression.
    """
    if isinstance(val, str):
        global_dict = {}
        exec("from sympy import *", global_dict)
        for name in SYMPY_RESERVED_CLASH_NAMES:
            global_dict.pop(name, None)
        return parse_expr(val, global_dict=global_dict, transformations=standard_transformations)
    return sp.sympify(val)


def _is_number(value) -> bool:
    """
    Checks whether a solver value can be printed as a number.

    Args:
        value: Expression or string from the solver.

    Returns:
        bool: True if it evaluates to a float.
    """
    try:
        float(safe_sympify(value).evalf())
        return True
    except (ValueError, TypeError):
        return False


def symbolic_labels(state, trace: list) -> dict:
    """
    Builds the diagram labels of a symbolic problem, so the diagrams show the same
    expressions as the step text.

    Args:
        state (TrussState): Solved state.
        trace (list): The trace shown to the model.

    Returns:
        dict: (kind, id) -> label, for the draw_FBDs functions. Empty for numeric problems.
    """
    printed = {}  # member or reaction id -> value in the step text
    for entry in trace:
        for key, value in entry.get("results", {}).items():
            printed.setdefault(key, value)

    if all(_is_number(value) for value in printed.values()):
        return {}

    labels = {}

    # Symbolic loads: the magnitude, with symbols taken as positive so sqrt(P**2) gives P.
    for node_id, load in state.loads.items():
        fx, fy = (safe_sympify(component) for component in load)
        symbols = fx.free_symbols | fy.free_symbols
        if symbols:
            positive = {symbol: sp.Symbol(symbol.name, positive=True) for symbol in symbols}
            magnitude = sp.sqrt(fx.subs(positive) ** 2 + fy.subs(positive) ** 2)
            labels[("load", node_id)] = str(sp.simplify(magnitude))

    forces = [("member", key, value) for key, value in state.known_forces.items()]
    forces += [("reaction", key, value) for key, value in state.global_reactions.items()]
    for kind, key, value in forces:
        if key not in printed:
            if not _is_number(value):
                labels[(kind, key)] = None  # symbolic but not in the text: name only
        elif not _is_number(printed[key]):
            expression = safe_sympify(printed[key])
            shown = str(sp.simplify(expression))
            if len(shown) > MAX_EXPRESSION_CHARS:
                labels[(kind, key)] = None
            elif kind == "member":
                labels[(kind, key)] = shown
            else:  # the reaction arrow carries the sign
                labels[(kind, key)] = (shown, str(sp.simplify(-expression)))
    return labels
