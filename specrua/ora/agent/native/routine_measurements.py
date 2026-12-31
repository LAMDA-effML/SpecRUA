# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Admission of one native measurement from a public incomplete-task worker."""
import ast
import json
import math
from dataclasses import replace

from specrua.ora.agent.composition.schema_validation import ToolSurfaceError, validate_schema_instance
from specrua.ora.agent.tools.compute import validate_source
from specrua.ora.agent.tools.compute_arguments import normalize_block, read_bindings
from specrua.ora.agent.tools.tool_errors import ToolError

from .tool_arguments import _arguments

CHECK_ASSIGNMENT = (
    "The current public task check returned unfinished. Make one independent native read or abstain. "
    "Use one object/part or one relation grounded in the visible task. Never return an action. "
    "For geometry use just one input form on a named camera, with nested point tuples; omit step for this frame. "
    "For compute, use explicit measured bindings, a numeric assignment and one named scalar output; "
    "do not print, import or request a second query."
)

def number(value):
    return type(value) in (int, float) and math.isfinite(value)

def _normalized(name, args, step):
    args = dict(args)
    if args.get("step", step) not in (None, step):
        raise ValueError("different_observation")
    if name == "geometry_query":
        for field, width in (("world_points_m", 3), ("points", 2)):
            value = args.get(field)
            if isinstance(value, list) and len(value) == width and all(number(v) for v in value):
                args[field] = [value]
        forms = [k for k in ("points", "region", "world_points_m") if args.get(k) is not None]
        if len(forms) != 1 or not args.get("camera"):
            raise ValueError("geometry_requires_one_input_form")
    elif name == "compute":
        source, _ = normalize_block(args.get("expressions"))
        if not isinstance(source, str) or len(source) > 8192:
            raise ValueError("invalid_compute_source")
        tree = ast.parse(source)
        # Only an unused display statement may be dropped. The named outputs
        # keep their original numeric expressions and pass the native grammar.
        kept = [n for n in tree.body if not (
            isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name) and n.value.func.id == "print")]
        if len(kept) != len(tree.body) and args.get("outputs"):
            tree.body = kept
            source = ast.unparse(tree)
            args["expressions"] = source
        validate_source(source)
        read_bindings(args.get("bindings") or [])
    return args

def admit_one(reply, definitions, step):
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in definitions}
    rejected = []
    for index, call in enumerate(reply.calls):
        try:
            name, original = _arguments(call)
            if name not in schemas or not call.get("id"):
                raise ValueError("unavailable_native_tool")
            args = _normalized(name, original, step)
            validate_schema_instance(args, schemas[name])
        except (KeyError, TypeError, ValueError, SyntaxError, ToolError, ToolSurfaceError) as exc:
            rejected.append(str(exc)[:150])
            continue
        accepted = {**call, "function":{**call["function"], "arguments":json.dumps(args, ensure_ascii=False)}}
        return replace(reply, calls=[accepted], assistant={**reply.assistant,"tool_calls":[accepted]}), {
            "selected":name, "selected_index":index, "repaired":args!=original,
            "proposed":len(reply.calls), "rejected":rejected}
    return None, {"selected":None,"proposed":len(reply.calls),"rejected":rejected}
