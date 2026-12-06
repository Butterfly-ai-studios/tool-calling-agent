"""Model adapters.

The graph talks to a tiny interface: ``invoke(messages) -> AIMessage``.

* ``OpenAIModel`` - any OpenAI-compatible endpoint, via plain HTTP, with
  the tool specs attached. Used when ``LLM_API_KEY`` is set.
* ``RuleBasedModel`` - offline stand-in used by the demo and tests. It
  recognises arithmetic, unit conversions and time questions and emits
  real tool calls, so the graph, validation and retry logic are exercised
  exactly as they are with a live model.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
import uuid

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from .tools import tool_specs


def _last_user_text(messages: list[BaseMessage]) -> str:
    for msg in reversed(messages):
        if msg.type == "human":
            return str(msg.content)
    return ""


def _tool_results(messages: list[BaseMessage]) -> list[str]:
    return [str(m.content) for m in messages if isinstance(m, ToolMessage)]


class RuleBasedModel:
    name = "rule-based-offline"

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        results = _tool_results(messages)
        if results:  # tool already ran: compose the final answer
            return AIMessage(content=f"The answer is {results[-1]}.")
        text = _last_user_text(messages)
        lower = text.lower()
        conv = re.search(r"([\d.]+)\s*(km|mi|kg|lb|c|f)\s+(?:in|to)\s+(km|mi|kg|lb|c|f)\b", lower)
        if conv:
            return self._call("unit_convert", {
                "value": float(conv.group(1)), "from_unit": conv.group(2), "to_unit": conv.group(3)})
        expr = re.search(r"(-?[\d.]+\s*[-+*/]\s*\(?-?[\d.]+\)?(?:\s*[-+*/]\s*\(?-?[\d.]+\)?)*)", text)
        if expr and any(op in text for op in "+-*/") and ("what is" in lower or "calculate" in lower or expr.group(1).strip() != text.strip()):
            return self._call("calculator", {"expression": expr.group(1).strip()})
        if "time" in lower:
            return self._call("current_time", {})
        return AIMessage(content="I can calculate, convert units (km/mi, kg/lb, c/f), or tell the UTC time. Try one of those.")

    @staticmethod
    def _call(name: str, args: dict) -> AIMessage:
        return AIMessage(content="", tool_calls=[{
            "name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}])


class OpenAIModel:
    name = "openai-compatible"

    def __init__(self):
        self.model = os.environ.get("CHAT_MODEL", "gpt-4o-mini")
        self.base = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.key = os.environ["LLM_API_KEY"]

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        payload = {
            "model": self.model,
            "messages": [self._to_openai(m) for m in messages],
            "tools": tool_specs(),
        }
        req = urllib.request.Request(
            f"{self.base}/chat/completions",
            data=json.dumps(payload).encode(), method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
        msg = data["choices"][0]["message"]
        tool_calls = [{
            "name": t["function"]["name"],
            "args": json.loads(t["function"]["arguments"] or "{}"),
            "id": t["id"], "type": "tool_call",
        } for t in msg.get("tool_calls") or []]
        return AIMessage(content=msg.get("content") or "", tool_calls=tool_calls)

    @staticmethod
    def _to_openai(msg: BaseMessage) -> dict:
        if isinstance(msg, ToolMessage):
            return {"role": "tool", "tool_call_id": msg.tool_call_id, "content": str(msg.content)}
        if isinstance(msg, AIMessage) and msg.tool_calls:
            return {"role": "assistant", "content": msg.content or "", "tool_calls": [{
                "id": t["id"], "type": "function",
                "function": {"name": t["name"], "arguments": json.dumps(t["args"])}}
                for t in msg.tool_calls]}
        role = {"human": "user", "ai": "assistant", "system": "system"}.get(msg.type, "user")
        return {"role": role, "content": str(msg.content)}


def default_model():
    return OpenAIModel() if os.environ.get("LLM_API_KEY") else RuleBasedModel()
