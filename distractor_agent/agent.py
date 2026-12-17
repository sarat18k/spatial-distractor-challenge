"""Silhouette agent: a LangGraph tool loop over the harness.

Run:
    python -m harness.evaluate --agent distractor_agent.agent:SilhouetteAgent

Set OPENAI_API_KEY (and optionally OPENAI_MODEL, default gpt-4o) for the
model-driven loop. Without a key the same graph follows prompts/system.md
with a scripted decider, so the episode still finishes.
"""
from __future__ import annotations

from typing import List

from harness.agent_base import DistractorAgent
from harness.session import ToolsProxy

from .graph import run_episode


class SilhouetteAgent(DistractorAgent):
    name = "silhouette"
    # Each puzzle is a new shape. Piece ids are shuffled per seed, so nothing
    # learned on one board transfers to the next.
    STATEFUL = False

    def solve(self, tools: ToolsProxy) -> List[int]:
        return run_episode(tools)
