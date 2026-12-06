"""The LangGraph state graph.

    model -> (tool calls?) -> tools -> model -> ... -> END

The model node never touches the tools directly and the tools node never
talks to the model; the graph owns the loop, a recursion limit owns the
runaway case. That separation is what makes the agent testable: swap the
model, keep the graph.
"""
from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from .model import default_model
from .tools import run_tool


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def build_agent(model=None):
    model = model or default_model()

    def model_node(state: AgentState) -> dict:
        return {"messages": [model.invoke(state["messages"])]}

    def tools_node(state: AgentState) -> dict:
        last = state["messages"][-1]
        outputs = []
        for call in getattr(last, "tool_calls", []) or []:
            outputs.append(ToolMessage(
                content=run_tool(call["name"], call["args"]),
                tool_call_id=call["id"]))
        return {"messages": outputs}

    def route(state: AgentState) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else END

    graph = StateGraph(AgentState)
    graph.add_node("model", model_node)
    graph.add_node("tools", tools_node)
    graph.set_entry_point("model")
    graph.add_conditional_edges("model", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "model")
    return graph.compile()


def ask(question: str, agent=None) -> str:
    agent = agent or build_agent()
    result = agent.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={"recursion_limit": 10})
    return str(result["messages"][-1].content)
