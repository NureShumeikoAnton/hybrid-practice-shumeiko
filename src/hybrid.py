"""HYBRID (neuro-symbolic) pipeline:

    problem text --(LLM formalizer)--> IR --(validation)--> Z3 solver --(presentation)--> answer

See docs/ir.md for the IR format.
"""
import difflib
import json
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

import ir_solver
import llm
from answer import Answer


class HybridError(Exception):
    """The hybrid pipeline could not produce an answer (recorded by run.py as an error, not as status "none")."""


class IRModel(BaseModel):
    """JSON schema the formalizer must follow. Keep it in sync with docs/ir.md."""
    variables: dict[str, Any]
    all_different: list[list[str]] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    objective: Optional[dict[str, str]] = None


IR_SPEC = """IR format (JSON):
{
  "variables": {"<name>": [lo, hi]  or  {"values": [v1, v2, ...]}},     integer variables and their domains
  "all_different": [["<name>", ...], ...],                                 groups whose values must all differ
  "constraints": ["<expression>", ...],                                    every expression must be true
  "objective": {"maximize": "<expression>"}  or  {"minimize": "<expression>"}   ONLY for optimisation problems
}
Expressions may use: integer numbers, variable names, + - * // %, == != < <= > >=, and, or, not, abs(), parentheses.
Inside arithmetic a comparison counts as 1 (true) or 0 (false), e.g. "(A == 1) + (B == 1) == 1".
Variable names must be identifiers: letters, digits and underscores only, no spaces."""

SYSTEM = "You translate logic puzzles into a formal constraint representation. You answer only with JSON."

FORMALIZER_PROMPT = """Translate the puzzle below into the IR format. Do not solve the puzzle.

{ir_spec}

Phrase -> expression: "X before Y" -> X < Y; "X immediately after Y" -> X == Y + 1; "X immediately before Y" -> X + 1 == Y; "X next to Y" -> abs(X - Y) == 1; "X not first" -> X != 1.
all_different only for positions/slots. Never for 0/1 variables.
Knights and knaves: 1 = knight, 0 = knave; person says S -> person == (S).
{label_rules}
Puzzle:
{text}
{feedback}"""

LABEL_RULES = """labels puzzles: one variable per item, its value = number of its label: {labels}.
"X cannot be L" -> X != number of L.
"""


def is_grid(answer_format: str) -> bool:
    return bool(re.search(r"keys are .* Use exactly these values", answer_format))


def formalize(problem: dict, feedback: Optional[str] = None) -> dict:
    """Ask the model for an IR encoding of the problem. `feedback` = error messages from a previous attempt."""
    fb = f"\nYour previous encoding was rejected:\n{feedback}\nFix these problems.\n" if feedback else ""
    grid = is_grid(problem["answer_format"])
    conditions = re.findall(r"^\s*\d+\.\s+(.+)$", problem["text"], flags=re.M)
    if grid and conditions:
        return formalize_grid(problem, conditions, fb)
    mapping = label_mapping(problem["answer_format"])
    if mapping and len(mapping[1]) > 2:
        ir = formalize_labels(problem, *mapping, fb)
        if ir is not None:
            return ir
    label_rules = ""
    if mapping and len(mapping[1]) > 2:
        label_rules = LABEL_RULES.format(labels=", ".join(f"{l} = {i}" for i, l in enumerate(mapping[1], 1)))
    prompt = FORMALIZER_PROMPT.format(
        ir_spec=IR_SPEC, text=problem["text"], feedback=fb, label_rules=label_rules)
    parsed, raw = llm.ask_json(prompt, IRModel, system=SYSTEM)
    ir = parsed.model_dump(exclude_none=True)
    if grid:
        return grid_skeleton(ir, problem["answer_format"])
    return label_skeleton(ir, *mapping) if mapping else ir


class Relation(BaseModel):
    meaning: str = ""
    a: str
    b: str
    relation: Literal["before", "after", "immediately_before", "immediately_after", "adjacent",
                      "same", "different", "in_slot", "not_in_slot"]


class RelationsModel(BaseModel):
    relations: list[Relation] = Field(default_factory=list)


RELATION_EXPR = {"before": "{a} < {b}", "after": "{a} > {b}", "immediately_before": "{a} + 1 == {b}",
                 "immediately_after": "{a} == {b} + 1", "adjacent": "abs({a} - {b}) == 1",
                 "same": "{a} == {b}", "different": "{a} != {b}", "in_slot": "{a} == {b}", "not_in_slot": "{a} != {b}"}

CONDITION_PROMPT = """Classify ONE condition of a puzzle as relations. Do not solve the puzzle.
Each variable is a value from the puzzle; its value is the position (1..{n}) of the person or thing that has it.
Relations (a, b = variable names; for in_slot / not_in_slot b is a position number):
before: a is somewhere before / earlier than / to the left of b
after: a is somewhere after / later than / to the right of b
immediately_before: a is directly before b
immediately_after: a is directly after b
adjacent: a and b are next to each other, either side
same: the person who has a also has b
different: the person who has a does not have b
in_slot: a is in position b
not_in_slot: a is not in position b
"The person who has A" is just the variable A. Usually one relation.
Write meaning first: one short sentence describing the stated connection, including any negation.

{examples}

Condition: {condition}
Variables named in this condition: {named}
{feedback}"""


def relation_expr(r: Relation, labels: Optional[list] = None, variables: Optional[list] = None) -> str:
    a, b = one_name(r.a, variables), r.b
    if r.relation in ("in_slot", "not_in_slot"):
        named = [i for i, label in enumerate(labels or [], 1) if _norm(label) and _norm(label) in _norm(r.b)]
        number = re.search(r"\d+", r.b)
        b = str(named[0]) if named else number.group() if number else one_name(r.b, variables)
    else:
        b = one_name(r.b, variables)
    return RELATION_EXPR[r.relation].format(a=a, b=b)


def one_name(text: str, variables: Optional[list]) -> str:
    named = named_in(text, variables or [])
    return named[0] if len(named) == 1 else text


class LabelRelation(BaseModel):
    relation: Literal["smaller", "bigger", "same_label", "different_labels", "has_label", "not_label"]
    a: str
    b: str


class LabelRelationsModel(BaseModel):
    relations: list[LabelRelation] = Field(default_factory=list)


LABEL_RELATION = {"smaller": "before", "bigger": "after", "same_label": "same", "different_labels": "different",
                  "has_label": "in_slot", "not_label": "not_in_slot"}

LABEL_LINE_PROMPT = """Classify ONE line of a puzzle as relations. Do not solve the puzzle.
Each variable is an item; its value is the number of its label: {labels}.
Variables: {variables}
Relations (a, b = variable names; for has_label / not_label b is a label):
smaller: a's label number is smaller than b's
bigger: a's label number is bigger than b's
same_label: a and b must get the same label
different_labels: a and b must get different labels
has_label: a gets label b
not_label: a does not get label b
One relation per pair of items the line talks about.

Puzzle rules: {intro}
Line: {line}
Variables named in this line: {named}
{feedback}"""


def formalize_labels(problem: dict, keys: list, labels: list, feedback: str) -> Optional[dict]:
    intro, _, rest = problem["text"].partition("\n\n")
    lines = [line.strip(" -") for line in rest.splitlines()]
    units = [(line, named_in(line, keys)) for line in lines]
    units = [(line, named) for line, named in units if named]
    if not units:
        return None
    constraints = []
    for line, named in units:
        prompt = LABEL_LINE_PROMPT.format(labels=", ".join(f"{l} = {i}" for i, l in enumerate(labels, 1)),
                                          variables=", ".join(keys), intro=intro, line=line,
                                          named=", ".join(named), feedback=feedback)
        parsed, raw = llm.ask_json(prompt, LabelRelationsModel, system=SYSTEM)
        constraints += [relation_expr(Relation(relation=LABEL_RELATION[r.relation], a=r.a, b=r.b), labels, keys)
                        for r in parsed.relations]
    return label_skeleton({"constraints": constraints}, keys, labels)


def named_in(text: str, names: list) -> list:
    t = _norm(text)
    return sorted((n for n in names if _norm(n) in t), key=lambda n: t.index(_norm(n)))


CONDITION_EXAMPLES = """Examples:
Mira owns a ferret.
{"relations":[{"relation":"same","a":"Mira","b":"ferret"}]}
The person who plays oboe owns a tortoise.
{"relations":[{"relation":"same","a":"oboe","b":"tortoise"}]}
Mira lives in house 2.
{"relations":[{"relation":"in_slot","a":"Mira","b":"2"}]}
Mira does not live in house 2.
{"relations":[{"relation":"not_in_slot","a":"Mira","b":"2"}]}"""


def formalize_grid(problem: dict, conditions: list, feedback: str) -> dict:
    ir = grid_skeleton({}, problem["answer_format"])
    for condition in conditions:
        named = named_in(condition, list(ir["variables"]))
        prompt = CONDITION_PROMPT.format(n=len(ir["all_different"][0]), named=", ".join(named), condition=condition,
                                         feedback=feedback, examples=CONDITION_EXAMPLES)
        parsed, raw = llm.ask_json(prompt, RelationsModel, system=SYSTEM)
        ir["constraints"] += [relation_expr(r, variables=list(ir["variables"])) for r in parsed.relations]
    return grid_skeleton(ir, problem["answer_format"])


def grid_skeleton(ir: dict, answer_format: str) -> dict:
    m = re.search(r'keys are (.*?) and whose values.*?Use exactly these values\W+(.*)', answer_format)
    n = len(re.findall(r'"([^"]*)"', m.group(1)))
    groups = []
    for part in m.group(2).split(";"):
        values = re.findall(r'"([^"]*)"', part.partition(":")[2])
        groups.append([re.sub(r"\W+", "_", v).strip("_") for v in values])
    return {"variables": {v: [1, n] for g in groups for v in g},
            "all_different": groups,
            "constraints": canonical_names(ir.get("constraints", []), [v for g in groups for v in g])}


def label_mapping(answer_format: str) -> Optional[tuple]:
    m = re.search(r'maps each of (.*?) to (.*)', answer_format)
    if not m:
        return None
    labels = re.findall(r'"([^"]*)"', m.group(2))
    keys = [re.sub(r"\W+", "_", k).strip("_") for k in re.findall(r'"([^"]*)"', m.group(1))]
    return (keys, labels) if len(labels) >= 2 else None


def label_skeleton(ir: dict, keys: list, labels: list) -> dict:
    if len(labels) == 2:
        return {"variables": {k: [0, 1] for k in keys}, "all_different": [],
                "constraints": canonical_names(ir.get("constraints", []), keys)}
    groups = [canonical_names(g, keys) for g in ir.get("all_different", [])]
    return {"variables": {k: [1, len(labels)] for k in keys}, "all_different": groups,
            "constraints": canonical_names(ir.get("constraints", []), keys)}


def canonical_names(constraints: list, names: list) -> list:
    canon = {_norm(v): v for v in names}

    def fix(name: str) -> str:
        if name in ("and", "or", "not", "abs"):
            return name
        close = difflib.get_close_matches(_norm(name), canon, n=1, cutoff=0.8)
        return canon[close[0]] if close else name

    return [re.sub(r"[A-Za-z_]\w*", lambda t: fix(t.group()), c) for c in constraints]


def validate_ir(ir: dict) -> list:
    """Return a list of human-readable error messages; an empty list means the IR is valid."""
    errors, domains = [], {}
    for name, dom in ir.get("variables", {}).items():
        if isinstance(dom, list) and len(dom) == 2 and all(isinstance(v, int) for v in dom):
            if dom[0] > dom[1]:
                errors.append(f"variable {name}: empty domain {dom}, lo must be <= hi")
            domains[name] = set(range(dom[0], dom[1] + 1))
        elif isinstance(dom, dict) and dom.get("values") and all(isinstance(v, int) for v in dom["values"]):
            domains[name] = set(dom["values"])
        else:
            errors.append(f'variable {name}: domain must be [lo, hi] or {{"values": [integers]}}, got {dom}')
    for group in ir.get("all_different", []):
        unknown = [g for g in group if g not in domains]
        if unknown:
            errors.append(f"all_different {group}: unknown variables {unknown}")
    if not errors:
        try:
            ir_solver.build(ir)
        except (ValueError, SyntaxError) as e:
            errors.append(f"bad constraint: {e}")
        for expression in (ir.get("objective") or {}).values():
            try:
                ir_solver.build({**ir, "constraints": [f"({expression}) == 0"]})
            except (ValueError, SyntaxError) as e:
                errors.append(f"bad objective: {e}")
    return errors


def suspicious_ir(ir: dict) -> list:
    warnings = []
    for group in ir.get("all_different", []):
        doms = [ir["variables"].get(g) for g in group]
        if all(isinstance(d, list) and len(d) == 2 for d in doms):
            values = set().union(*(range(d[0], d[1] + 1) for d in doms))
            if len(group) > len(values):
                warnings.append(f"all_different {group}: {len(group)} variables but only {len(values)} possible "
                                f"values, so this group can never hold. Check whether the text really requires "
                                f"pairwise distinct values.")
    return warnings


def run_solver(ir: dict) -> dict:
    """Run Z3 on the IR. Returns {"status": ..., "solutions": [...], "objective": ...}."""
    return ir_solver.solve(ir, limit=2)


PRESENT_PROMPT = """A puzzle has been solved by a constraint solver. Rewrite the solver's result in the required
answer format. Do NOT solve the puzzle again - only translate the solver's assignment.

Encoding used by the solver:
{ir}

Solver assignment (variable -> value):
{assignment}
0/1 variables: 1 = knight / true, 0 = knave / false.

{answer_format}"""


def _norm(name: str) -> str:
    return re.sub(r"[^0-9a-z]", "", name.lower())


def present_by_code(answer_format: str, ir: dict, assignment: dict) -> Optional[dict]:
    by_name = {_norm(k): v for k, v in assignment.items()}
    domains = {_norm(k): v for k, v in ir["variables"].items()}

    grid = re.search(r'keys are (.*?) and whose values.*?Use exactly these values\W+(.*)', answer_format)
    if grid:
        positions = re.findall(r'"([^"]*)"', grid.group(1))
        solution = {pos: {} for pos in positions}
        for part in grid.group(2).split(";"):
            category, _, values = part.partition(":")
            for value in re.findall(r'"([^"]*)"', values):
                pos = by_name.get(_norm(value))
                if pos is None or str(pos) not in solution or category.strip() in solution[str(pos)]:
                    return None
                solution[str(pos)][category.strip()] = value
        return solution

    mapping = re.search(r'maps each of (.*?) to (.*)', answer_format)
    if mapping:
        keys = re.findall(r'"([^"]*)"', mapping.group(1))
        labels = re.findall(r'"([^"]*)"', mapping.group(2))
        if any(_norm(k) not in by_name for k in keys):
            return None
        if not labels:
            return {k: by_name[_norm(k)] for k in keys}
        solution = {}
        for k in keys:
            value, dom = by_name[_norm(k)], domains.get(_norm(k))
            if dom == [0, 1] and len(labels) == 2:
                index = 0 if value == 1 else 1
            elif isinstance(dom, list) and len(dom) == 2:
                index = value - dom[0]
            else:
                return None
            if not 0 <= index < len(labels):
                return None
            solution[k] = labels[index]
        return solution
    return None


def present(problem: dict, ir: dict, result: dict) -> dict:
    """Turn the solver result into the required answer format."""
    status = result["status"]
    if status == "none":
        return Answer(status="none").model_dump()
    solution = present_by_code(problem["answer_format"], ir, result["solutions"][0])
    if solution is not None:
        return Answer(status=status, solution=solution, objective=result.get("objective")).model_dump()
    prompt = PRESENT_PROMPT.format(ir=json.dumps(ir, ensure_ascii=False),
                                   assignment=json.dumps(result["solutions"][0], ensure_ascii=False),
                                   answer_format=problem["answer_format"])
    parsed, raw = llm.ask_json(prompt, Answer)
    return Answer(status=status, solution=parsed.solution, objective=result.get("objective")).model_dump()


def solve(problem: dict) -> dict:
    """Returns {"answer": <Answer as dict>, "trace": {...}}. Raise HybridError if no answer can be produced."""
    trace = {"attempts": []}

    ir = formalize(problem)
    errors, warnings = validate_ir(ir), suspicious_ir(ir)
    trace["attempts"].append({"ir": ir, "errors": errors, "warnings": warnings})

    if errors or warnings:
        try:
            retry = formalize(problem, feedback="\n".join(errors + warnings))
            retry_errors = validate_ir(retry)
            trace["attempts"].append({"ir": retry, "errors": retry_errors, "warnings": suspicious_ir(retry)})
        except llm.LLMError as e:
            retry, retry_errors = None, [str(e)]
            trace["attempts"].append({"ir": None, "errors": retry_errors, "warnings": []})
        if not retry_errors or errors:
            ir, errors = retry, retry_errors
    if errors:
        raise HybridError("invalid IR: " + "; ".join(errors))

    try:
        result = run_solver(ir)
    except ValueError as e:
        raise HybridError(f"solver rejected the IR: {e}") from e
    trace["solver"] = {"status": result["status"], "n_solutions": len(result["solutions"]),
                       "objective": result.get("objective"),
                       "first_solution": result["solutions"][0] if result["solutions"] else None}

    answer = present(problem, ir, result)
    return {"answer": answer, "trace": trace}
