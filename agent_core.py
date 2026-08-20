"""Shared agent contracts: page parsing, plan steps, and backend interfaces.

EXTENSION POINT: the three abstract backends at the bottom are the seams
where a real LLM plugs in. Subclass one, render its method arguments into a
prompt, call your model, and parse the completion into an Action or a list of
PlanStep. The harnesses in react_agent.py and plan_and_act.py only ever touch
these interfaces, so the seeded mocks in policies.py can be swapped for real
models without changing any other file. Nothing here requires an API key.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from miniweb import Action, Task, tokens_of


# --------------------------------------------------------------- page parsing
@dataclass(frozen=True)
class ParsedPage:
    """Structured view of one rendered MiniWeb page."""
    kind: str                       # home|category|item|results|about|unknown
    item_name: str
    query: str
    links: tuple[tuple[int, str], ...]
    code: str
    hidden: bool
    empty_results: bool


def parse_observation(obs: str) -> ParsedPage:
    """Parse a rendered MiniWeb page the way an LLM would read the text."""
    m = re.search(r"=== MiniWeb :: (.+?) ===", obs)
    title = m.group(1) if m else ""
    kind, item_name, query = "unknown", "", ""
    if title == "Home":
        kind = "home"
    elif title == "About":
        kind = "about"
    elif title.startswith("Category: "):
        kind = "category"
    elif title.startswith("Item: "):
        kind, item_name = "item", title[len("Item: "):]
    elif title.startswith("Search results for"):
        kind = "results"
        q = re.search(r'"(.*)"', title)
        query = q.group(1) if q else ""
    links = tuple((int(i), t) for i, t in re.findall(r"^\s*\[(\d+)\] (.+)$", obs, re.M))
    cm = re.search(r"Product code: (SKU-\d+)", obs)
    return ParsedPage(kind, item_name, query, links, cm.group(1) if cm else "",
                      "Product code: [hidden]" in obs, "No items matched" in obs)


def alpha_tokens(text: str) -> list[str]:
    """Word tokens with numbers dropped (item names carry a trailing number)."""
    return [t for t in tokens_of(text) if t.isalpha()]


def find_link(parsed: ParsedPage, want_tokens: list[str] | None = None,
              prefix: str = "") -> tuple[int, str] | None:
    """First link whose text starts with prefix and contains all want_tokens."""
    for i, text in parsed.links:
        if prefix and not text.lower().startswith(prefix):
            continue
        if want_tokens and not set(want_tokens) <= set(tokens_of(text)):
            continue
        return i, text
    return None


# ------------------------------------------------------------------ contracts
@dataclass
class PlanStep:
    """One planner step: surface text plus grounded semantics (kind, value)."""
    text: str
    kind: str        # search|click_result|click_related|verify|finish_code|vague
    value: str = ""


@dataclass
class ExecContext:
    """Everything the executor is allowed to see. Bounded by construction:
    plan + current step index + CURRENT page + last two actions. It does not
    grow with episode length, unlike a ReAct trace."""
    task: Task
    plan: list[PlanStep]
    step_idx: int
    observation: str
    recent_actions: list[str]


@dataclass
class ExecDecision:
    """An action plus the completion signal the harness should watch for.
    expect: auto|stay|results|item|item-other:<name>|code|none"""
    action: Action
    expect: str


def expectation_met(expect: str, step: PlanStep, parsed: ParsedPage) -> bool:
    """Did the post-action page satisfy the executor's completion signal?"""
    if expect == "auto":
        return True
    if expect in ("stay", "none"):
        return False
    if expect == "results":
        return (parsed.kind == "results"
                and set(tokens_of(parsed.query)) == set(tokens_of(step.value)))
    if expect == "item":
        return (parsed.kind == "item"
                and set(alpha_tokens(step.value)) <= set(tokens_of(parsed.item_name)))
    if expect.startswith("item-other:"):
        return parsed.kind == "item" and parsed.item_name != expect[len("item-other:"):]
    if expect == "code":
        return bool(parsed.code)
    return False


# ----------------------------------------------------- LLM-replaceable seams
class ReactBackend(ABC):
    """Single-loop agent: full accumulated trace in, one (thought, action) out."""

    @abstractmethod
    def next_action(self, task: Task, trace: list[str]) -> tuple[str, Action]: ...


class PlannerBackend(ABC):
    """Writes a high-level plan from the user query and the initial page only."""

    @abstractmethod
    def initial_plan(self, task: Task, observation: str) -> list[PlanStep]: ...

    def replan(self, task: Task, plan: list[PlanStep], step_idx: int,
               observation: str) -> list[PlanStep]:
        """Rewrite the remaining steps given the newest page. Default: static."""
        return plan


class ExecutorBackend(ABC):
    """Grounds the current plan step into one action, from a pruned context."""

    @abstractmethod
    def next_action(self, ctx: ExecContext) -> ExecDecision: ...
