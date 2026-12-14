import sympy as sp

from trusstutor_bench.symbolic_utils import safe_sympify


def parse_trace_value(var_name: str, val, unit: str = "") -> str:
    """
    Turns a solver variable and value into a Markdown line with LaTeX,
    such as "$F_{AB}$ = 50.00 kN (Compression)".

    Args:
        var_name (str): Solver variable name (e.g., 'F_AB' or 'R_A_x').
        val: Float, integer or SymPy string from the solver trace.
        unit (str, optional): Unit appended to the value (e.g., 'kN').

    Returns:
        str: The formatted line.
    """
    if var_name.startswith("F_"):
        # 'F_AB' -> '$F_{AB}$'
        subscript = var_name.split("_", 1)[1]
        latex_var = f"$F_{{{subscript}}}$"
        is_internal_force = True
    elif var_name.startswith("R_"):
        # 'R_A_x' -> '$R_{Ax}$'
        parts = var_name.split("_")
        if len(parts) >= 3:
            latex_var = f"$R_{{{parts[1]}{parts[2]}}}$"
        else:
            latex_var = f"${var_name}$"
        is_internal_force = False
    else:
        # Any other name, e.g. "max_compression" -> "$max_{compression}$"
        if "_" in var_name:
            parts = var_name.split("_", 1)
            latex_var = f"${parts[0]}_{{{parts[1]}}}$"
        else:
            latex_var = f"${var_name}$"
        is_internal_force = False

    unit_str = f" {unit}" if unit else ""

    try:
        num_val = float(safe_sympify(val).evalf())
        abs_val = abs(num_val)

        # Treat floating point noise as zero.
        is_zero = abs_val < 1e-9

        if is_internal_force:
            if is_zero:
                val_str = f"0.00{unit_str} (Zero-Force Member)"
            elif num_val > 0:
                val_str = f"{num_val:.2f}{unit_str} (Tension)"
            else:
                val_str = f"{abs_val:.2f}{unit_str} (Compression)"
        else:
            # Reactions keep their sign, which depends on the coordinate system.
            if is_zero:
                num_val = 0.0
            val_str = f"{num_val:.2f}{unit_str}"

    except (ValueError, TypeError):
        # Purely symbolic values (e.g., "P/2") cannot be converted to a float.
        clean_symbolic = str(sp.simplify(safe_sympify(val)))
        val_str = f"{clean_symbolic}{unit_str} (Algebraic)"

    return f"{latex_var} = {val_str}"


def render_trace_step(step_index: int, trace_entry: dict, unit: str = "") -> str:
    """
    Formats one solver trace entry as a Markdown block: a bold header, the
    explanation and a bullet for each result.

    Args:
        step_index (int): Step number (1, 2, 3, ...).
        trace_entry (dict): Entry with step_type, target, explanation and results.
        unit (str, optional): Unit appended to the values.

    Returns:
        str: Multi-line Markdown text.
    """
    step_type = trace_entry.get("step_type", "Calculation")
    target = trace_entry.get("target", "Unknown")
    explanation = trace_entry.get("explanation", "")
    results = trace_entry.get("results", {})

    header = f"**Step {step_index}: {step_type} ({target})**"

    formatted_results = []
    for raw_key, raw_val in results.items():
        # Internal forces are logged by member ID only (e.g., "AB"), so "F_" is added.
        var_name = raw_key
        if not var_name.startswith("R_") and not var_name.startswith("F_"):
            var_name = f"F_{raw_key}"

        formatted_item = parse_trace_value(var_name, raw_val, unit)
        formatted_results.append(f"*   {formatted_item}")

    lines = [header]
    if explanation:
        lines.append(explanation)
    if formatted_results:
        lines.extend(formatted_results)

    return "\n".join(lines)


# Answer fields that the steps of the student's work already state.
STATED_BY_STEPS = {"units", "member_forces", "reactions", "global_reactions"}


def _answer_value_text(value) -> str:
    """
    Writes one value of a final answer. Raises ValueError for a type that cannot be written.

    Args:
        value: Number, string, list or dictionary from the task's answer.

    Returns:
        str: The value as text.
    """
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, str) and value:
        return value
    if isinstance(value, dict) and "magnitude" in value:
        text = _answer_value_text(value["magnitude"])
        return f"{text} ({value['state']})" if "state" in value else text
    if isinstance(value, dict):
        return "; ".join(f"{key}: {_answer_value_text(item)}" for key, item in value.items()) or "none"
    if isinstance(value, list):
        return ", ".join(_answer_value_text(item) for item in value) or "none"
    raise ValueError(f"cannot write a value of type {type(value).__name__}")


def _amount_text(value) -> str:
    """
    Writes a force or mass with two decimals; a symbolic expression is written as it is.

    Args:
        value: Number or expression string from the task's answer.

    Returns:
        str: The value as text.
    """
    return f"{value:.2f}" if isinstance(value, (int, float)) else _answer_value_text(value)


def render_final_answer(step_number: int, answer: dict):
    """
    Writes the closing step of the student's work, for answers the earlier steps do not state.
    Raises ValueError if a field cannot be written.

    Args:
        step_number (int): Number of the new step.
        answer (dict): The task's extracted answer.

    Returns:
        str | None: Markdown block, or None if the steps already state the whole answer.
    """
    asked = [key for key in answer if key not in STATED_BY_STEPS]
    if not asked:
        return None

    unit = answer.get("units", "")
    capacity = [key for key in asked if key.startswith("max_allowable_")]
    largest = {"max_compression_magnitude": "compressive", "max_tension_magnitude": "tensile"}

    if capacity and set(asked) == {capacity[0], "controlling_member", "controlling_state"}:
        how = "Compared the member forces with the allowable limits."
        value = answer[capacity[0]]
        members = answer["controlling_member"]
        members = members if isinstance(members, str) else ", ".join(members)
        state = answer["controlling_state"]
        quantity = "mass" if unit == "kg" else "load"
        lines = [f"Maximum allowable {quantity} = {_amount_text(value)} {unit}"]
        if isinstance(value, (int, float)) and abs(value) < 0.005:
            lines.append("The limits are already exceeded with no added load, "
                         f"for example in member {members} ({state})")
        else:
            lines.append(f"Controlling member(s): {members} ({state})")
    elif set(asked) <= set(largest):
        how = "Read the largest values from the member forces above."
        lines = [f"Largest {word} force = {_amount_text(answer[key])} {unit}"
                 for key, word in largest.items() if key in answer]
    else:
        how = "Collected the requested results."
        lines = []
        for key in asked:
            try:
                text = _answer_value_text(answer[key])
            except ValueError as error:
                raise ValueError(f"field '{key}': {error}") from error
            lines.append(f"{key[0].upper()}{key[1:].replace('_', ' ')} = {text}")
        if unit:
            lines.append(f"Units: {unit}")

    bullets = [f"*   {line}" for line in lines]
    return "\n".join([f"**Step {step_number}: Final Answer**", how] + bullets)
