"""Tools with strict schemas, plus a retry wrapper.

Every tool declares its arguments as a pydantic model. The agent can only
call a tool with arguments that validate against that model - a malformed
call fails loudly instead of corrupting state quietly.

``with_retry`` wraps execution: transient failures are retried with a
small backoff, and every attempt is counted so behaviour is observable
in tests and in production logs alike.
"""
from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Callable

from pydantic import BaseModel, Field


class CalculatorArgs(BaseModel):
    expression: str = Field(description="Arithmetic expression, e.g. '12 * (3 + 4)'")


class UnitConvertArgs(BaseModel):
    value: float = Field(description="The number to convert")
    from_unit: str = Field(description="One of: km, mi, kg, lb, c, f")
    to_unit: str = Field(description="One of: km, mi, kg, lb, c, f")


class CurrentTimeArgs(BaseModel):
    timezone_name: str = Field(default="UTC", description="Only UTC is supported in this demo")


_ALLOWED_CHARS = set("0123456789+-*/(). %")


def calculator(args: CalculatorArgs) -> str:
    if not set(args.expression) <= _ALLOWED_CHARS:
        raise ValueError("expression contains characters that are not arithmetic")
    # eval is safe here ONLY because the charset above excludes letters,
    # quotes, brackets and underscores. Never relax that check.
    return str(eval(args.expression, {"__builtins__": {}}, {}))


def unit_convert(args: UnitConvertArgs) -> str:
    factors = {("km", "mi"): 0.621371, ("mi", "km"): 1.60934,
               ("kg", "lb"): 2.20462, ("lb", "kg"): 0.453592}
    pair = (args.from_unit.lower(), args.to_unit.lower())
    if pair in factors:
        return f"{args.value * factors[pair]:.4g} {pair[1]}"
    if pair == ("c", "f"):
        return f"{args.value * 9 / 5 + 32:.4g} f"
    if pair == ("f", "c"):
        return f"{(args.value - 32) * 5 / 9:.4g} c"
    raise ValueError(f"unsupported conversion {pair[0]} -> {pair[1]}")


def current_time(args: CurrentTimeArgs) -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


TOOLS: dict[str, tuple[type[BaseModel], Callable]] = {
    "calculator": (CalculatorArgs, calculator),
    "unit_convert": (UnitConvertArgs, unit_convert),
    "current_time": (CurrentTimeArgs, current_time),
}


def tool_specs() -> list[dict]:
    """OpenAI-style tool specs generated from the pydantic models."""
    return [{
        "type": "function",
        "function": {
            "name": name,
            "description": (fn.__doc__ or name).strip().split("\n")[0],
            "parameters": model.model_json_schema(),
        },
    } for name, (model, fn) in TOOLS.items()]


def with_retry(fn: Callable, attempts: int = 3, base_delay: float = 0.05):
    """Call fn, retrying on exception. Returns (result, attempts_used)."""
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn(), attempt
        except Exception as exc:  # noqa: BLE001 - retry on any tool failure
            last_error = exc
            if attempt < attempts:
                time.sleep(base_delay * (2 ** (attempt - 1)))
    raise RuntimeError(f"tool failed after {attempts} attempts: {last_error}")


def run_tool(name: str, raw_args: dict) -> str:
    """Validate args against the schema, then run with retry."""
    if name not in TOOLS:
        return f"error: unknown tool {name}"
    model, fn = TOOLS[name]
    try:
        parsed = model(**raw_args)
    except Exception as exc:  # validation error goes back to the model
        return f"error: invalid arguments for {name}: {exc}"
    try:
        result, used = with_retry(lambda: fn(parsed))
        return result if used == 1 else f"{result} (succeeded on attempt {used})"
    except RuntimeError as exc:
        return f"error: {exc}"
