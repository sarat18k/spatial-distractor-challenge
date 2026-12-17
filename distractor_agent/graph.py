"""LangGraph loop. The model picks the next tool; the episode executes it.

Without OPENAI_API_KEY the same graph runs a scripted decider that follows
prompts/system.md literally, so an episode still finishes inside the budget.
"""
from __future__ import annotations

import base64
import io
import os
from typing import Annotated, List

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph, add_messages
from PIL import Image
from typing_extensions import TypedDict

from harness.session import ToolsProxy

from .episode import Episode

_PROMPT_PATH = os.path.join(os.path.dirname(__file__), "..", "prompts", "system.md")


def load_system_prompt() -> str:
    with open(_PROMPT_PATH, encoding="utf-8") as handle:
        return handle.read()


class GraphState(TypedDict):
    messages: Annotated[list, add_messages]
    submitted: bool
    steps: int


def _for_model(messages: list) -> list:
    """Keep the system prompt and a tail that never starts on a tool result.

    OpenAI rejects a tool message that is not the reply to the assistant
    message that requested it. A naive slice drops that assistant message.
    """
    if len(messages) <= 16:
        return list(messages)
    start = len(messages) - 10
    while start > 2 and isinstance(messages[start], ToolMessage):
        start -= 1
    return list(messages[:2]) + list(messages[start:])


def run_episode(tools: ToolsProxy) -> List[int]:
    episode = Episode(tools)
    system = load_system_prompt()
    use_llm = bool(os.environ.get("OPENAI_API_KEY"))
    episode.tools.remember("driver", "openai" if use_llm else "scripted")

    @tool
    def geometry_report() -> str:
        """Read the task, the piece list, and the board once. Returns ranked drop points."""
        return episode.geometry_report()

    @tool
    def probe(piece_id: int, x: float, y: float) -> str:
        """Drop one piece at (x, y). Returns whether it snapped and the next suggestion."""
        return episode.probe(piece_id, x, y)

    @tool
    def refine_silhouettes() -> str:
        """Re-measure unsolved outlines. Call once, after a probe fails to snap."""
        return episode.refine_silhouettes()

    @tool
    def submit_distractors(ids: List[int]) -> str:
        """Submit the two distractor piece ids and end the episode."""
        return episode.submit(ids)

    bound = [geometry_report, probe, refine_silhouettes, submit_distractors]
    by_name = {fn.name: fn for fn in bound}

    llm = None
    if use_llm:
        from langchain_openai import ChatOpenAI

        model_name = os.environ.get("OPENAI_MODEL", "gpt-4o")
        llm = ChatOpenAI(model=model_name, temperature=0, timeout=90).bind_tools(bound)

    def decide(state: GraphState) -> dict:
        if episode.submitted or state.get("steps", 0) >= 24:
            if not episode.submitted:
                episode.submit(episode._guess())
            return {"submitted": True, "steps": state.get("steps", 0) + 1}
        steps = state.get("steps", 0) + 1
        if llm is None:
            name, args = episode.scripted_action()
            message = AIMessage(
                content="",
                tool_calls=[{
                    "name": name,
                    "args": args,
                    "id": f"call_{steps}",
                    "type": "tool_call",
                }],
            )
            return {"messages": [message], "steps": steps}
        # Keep the system prompt and a tail that still contains each tool call.
        try:
            ai = llm.invoke(_for_model(state["messages"]))
        except Exception as exc:
            # The probes already recorded are ground truth. Submit them rather
            # than lose the episode to a context formatting error.
            episode.submit(episode._guess())
            return {
                "messages": [AIMessage(content=f"Model call failed ({type(exc).__name__}). Submitted the snap-based guess.")],
                "submitted": True,
                "steps": steps,
            }
        if not getattr(ai, "tool_calls", None):
            return {
                "messages": [ai, HumanMessage(content="Call a tool. " + episode._status())],
                "steps": steps,
            }
        return {"messages": [ai], "steps": steps}

    def act(state: GraphState) -> dict:
        last = state["messages"][-1]
        messages = []
        calls = getattr(last, "tool_calls", None) or []
        if not calls:
            # The model spoke instead of calling a tool. Hand the policy back a nudge.
            messages.append(HumanMessage(
                content="Call a tool. " + episode._status()
            ))
            return {"messages": messages, "submitted": episode.submitted}
        for call in calls:
            fn = by_name.get(call["name"])
            if fn is None:
                text = f"Unknown tool {call['name']}. " + episode._status()
            else:
                text = fn.invoke(call.get("args") or {})
            messages.append(ToolMessage(content=str(text), tool_call_id=call["id"]))
            if call["name"] == "geometry_report" and episode.image_png and llm is not None:
                messages.append(HumanMessage(content=_image_block(episode.image_png)))
        return {"messages": messages, "submitted": episode.submitted}

    def route(state: GraphState) -> str:
        if episode.submitted or state.get("submitted"):
            return END
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "act"
        if state.get("steps", 0) >= 24:
            return END
        return "decide"

    graph = StateGraph(GraphState)
    graph.add_node("decide", decide)
    graph.add_node("act", act)
    graph.set_entry_point("decide")
    graph.add_conditional_edges("decide", route, {"act": "act", "decide": "decide", END: END})
    graph.add_conditional_edges("act", route, {"act": "act", "decide": "decide", END: END})
    app = graph.compile()

    opening = (
        "Start. Call geometry_report, then follow the loop in your instructions "
        "until you can submit the two distractor ids."
    )
    app.invoke(
        {"messages": [SystemMessage(content=system), HumanMessage(content=opening)],
         "submitted": False, "steps": 0},
        config={"recursion_limit": 80},
    )
    if not episode.submitted:
        episode.submit(episode._guess())
    return list(episode.submitted_ids)


def _image_block(png: bytes):
    """One downscaled board image for the model. Perception uses the full PNG."""
    image = Image.open(io.BytesIO(png))
    image.thumbnail((640, 640))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return [
        {"type": "text", "text": "Board image, for context only. Trust the geometry report for coordinates."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
    ]
