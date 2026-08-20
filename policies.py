"""Seeded mock decision policies for MiniWeb agents. No network, no LLM API.

Each policy is a deterministic function of its inputs plus a seeded random
stream that models the characteristic failure modes of real LLM agents:
ReactPolicy (slips grow with trace length: attention dilution in one
ever-growing context), NaivePlanner (vague, wrong-granularity steps),
GoodPlanner (concrete steps with actual values), Replanner (rewrites the
remaining steps after a surprise), GroundedExecutor (one step at a time over
a pruned, bounded context). To swap in a real LLM, implement the abstract
backends in agent_core.py; the harnesses never depend on these mocks.
"""
from __future__ import annotations

import random
import re

from agent_core import (ExecContext, ExecDecision, ExecutorBackend, ParsedPage,
                        PlanStep, PlannerBackend, ReactBackend, alpha_tokens,
                        find_link, parse_observation)
from miniweb import Action, Task, tokens_of

# Tuning constants, set so the qualitative ordering of the four benchmark
# configurations is stable across seeds (see README).
REACT_BASE_SLIP = 0.05         # ReAct slip probability with an empty trace
REACT_SLIP_PER_TOKEN = 0.0030  # slip growth per token of accumulated trace
REACT_SLIP_CAP = 0.65          # ceiling on the slip probability
EXEC_SLIP = 0.03               # executor slip probability (constant: pruned context)
VAGUE_LUCKY = 0.35             # chance per attempt to ground a value-free vague step
SURPRISE_LUCKY = 0.08          # chance a stale-plan executor improvises past a surprise
REPLAN_QUALITY = 0.85          # chance the replanner rewrites correctly per surprise

NOISE_QUERIES = ("kettle", "lantern", "best sellers", "discount deals", "cheap teapot")


# ----------------------------------------------------------------- ReAct mock
class ReactPolicy(ReactBackend):
    """Competent scripted solver whose error rate grows with the trace.

    It knows how to solve every task kind, but each turn it slips with
    probability min(cap, base + rate * trace_tokens): a random click, a noisy
    search, or a premature wrong finish. The trace only ever grows, so late
    turns are much less reliable than early ones."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.q_idx = 0
        self.expected_related = ""
        self.seen_codes: list[str] = []

    def next_action(self, task: Task, trace: list[str]) -> tuple[str, Action]:
        n_tokens = sum(len(part.split()) for part in trace)
        eps = min(REACT_SLIP_CAP, REACT_BASE_SLIP + REACT_SLIP_PER_TOKEN * n_tokens)
        parsed = parse_observation(trace[-1])
        if self.rng.random() < eps:
            return self._slip(parsed)
        query = task.reformulations[min(self.q_idx, len(task.reformulations) - 1)]
        want = alpha_tokens(query)
        if parsed.kind == "item":
            on_anchor = set(want) <= set(tokens_of(parsed.item_name))
            if task.kind == "multihop" and on_anchor:
                hit = find_link(parsed, prefix="related item:")
                self.expected_related = hit[1][len("Related item: "):]
                return ("The task wants the related item; open it.",
                        Action("click", str(hit[0])))
            if task.kind == "multihop":
                answer_page = parsed.item_name == self.expected_related != ""
            else:
                answer_page = on_anchor
            if answer_page and parsed.hidden:
                return ("The code is gated; verify with the item name.",
                        Action("type", parsed.item_name, field="verify"))
            if answer_page and parsed.code:
                return "This page shows the code; finish.", Action("finish", parsed.code)
            if parsed.code:
                self.seen_codes.append(parsed.code)   # a distractor page's code
            return f"Wrong page; search again for '{query}'.", Action("search", query)
        if parsed.kind == "results":
            hit = find_link(parsed, want_tokens=want, prefix="item:")
            if hit is not None:
                return (f"Open the matching result for '{query}'.",
                        Action("click", str(hit[0])))
            if parsed.empty_results and self.q_idx + 1 < len(task.reformulations):
                self.q_idx += 1
                q2 = task.reformulations[self.q_idx]
                return f"No hits; the site may call it '{q2}'.", Action("search", q2)
            return f"These results are off; search '{query}' again.", Action("search", query)
        return f"Start by searching for '{query}'.", Action("search", query)

    def _slip(self, parsed: ParsedPage) -> tuple[str, Action]:
        r = self.rng.random()
        if r < 0.15:
            guess = self.rng.choice(self.seen_codes) if self.seen_codes else "SKU-0000"
            return "I think I already saw the answer somewhere.", Action("finish", guess)
        if r < 0.40 or not parsed.links:
            noise = self.rng.choice(NOISE_QUERIES)
            return f"Maybe I should look at '{noise}' instead.", Action("search", noise)
        i, _ = self.rng.choice(list(parsed.links))
        return "This link looks vaguely relevant.", Action("click", str(i))


# -------------------------------------------------------------- planner mocks
class GoodPlanner(PlannerBackend):
    """Concrete steps with actual values, one unit of work each (granularity
    rules). Plans from the task and the initial page only, so site-side
    surprises (paraphrased vocabulary, gated codes) are invisible to it."""

    def initial_plan(self, task: Task, observation: str) -> list[PlanStep]:
        plan = [
            PlanStep(f"Search the catalog for '{task.alias}' using the search box.",
                     "search", task.alias),
            PlanStep(f"In the search results, open the item named '{task.alias}'.",
                     "click_result", task.alias),
        ]
        if task.kind == "multihop":
            plan.append(PlanStep("On the item's page, open the 'Related item' link.",
                                 "click_related"))
        plan.append(PlanStep("Read the product code on the current page and finish "
                             "with exactly that code.", "finish_code"))
        return plan


class NaivePlanner(PlannerBackend):
    """Deliberately violates the granularity rules: no concrete values, a
    non-actionable 'analyze' step, and a finish step that names no answer."""

    def initial_plan(self, task: Task, observation: str) -> list[PlanStep]:
        return [PlanStep("Go to the website and get ready.", "vague"),
                PlanStep("Look around for whatever the user wants.", "vague"),
                PlanStep("Analyze the results carefully.", "vague"),
                PlanStep("Wrap up and finish the task.", "vague")]


class Replanner(GoodPlanner):
    """Good planner that may rewrite the REMAINING steps after every action.

    Two surprises trigger a rewrite: empty search results (reformulate with
    site vocabulary, the way 'library at CMU' becomes 'libraries near CMU')
    and a gated code (insert a verify step). Each rewrite succeeds with
    probability REPLAN_QUALITY, rolled once per surprise."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self._quality: dict[str, bool] = {}

    def _roll(self, trigger: str) -> bool:
        if trigger not in self._quality:
            self._quality[trigger] = self.rng.random() < REPLAN_QUALITY
        return self._quality[trigger]

    def replan(self, task: Task, plan: list[PlanStep], step_idx: int,
               observation: str) -> list[PlanStep]:
        parsed = parse_observation(observation)
        canon = task.reformulations[-1]
        stale = [s for s in plan if s.kind in ("search", "click_result")
                 and s.value and s.value != canon]
        if parsed.kind == "results" and parsed.empty_results and stale:
            if not self._roll("reformulate"):
                return plan
            head = [PlanStep(f"Search the catalog for '{canon}' using the search box.",
                             "search", canon),
                    PlanStep(f"In the search results, open the item named '{canon}'.",
                             "click_result", canon)]
            tail = [s for s in plan[step_idx:]
                    if s.kind in ("click_related", "verify", "finish_code")]
            return plan[:step_idx] + head + tail
        if (parsed.kind == "item" and parsed.hidden
                and not any(s.kind == "verify" for s in plan[step_idx:])):
            if not self._roll("verify"):
                return plan
            gate = PlanStep(f"Type '{parsed.item_name}' into the verify field to "
                            "reveal the code.", "verify", parsed.item_name)
            return plan[:step_idx] + [gate] + plan[step_idx:]
        return plan


# ------------------------------------------------------------- executor mock
class GroundedExecutor(ExecutorBackend):
    """Follows one plan step at a time over the pruned ExecContext.

    Its context never grows, so its slip rate stays constant and small. When
    a step cannot be grounded on the current page (a stale plan after a
    surprise), it occasionally improvises a fix; otherwise it falls back to
    a known state and eventually skips the step."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.attempts: dict[int, int] = {}

    def next_action(self, ctx: ExecContext) -> ExecDecision:
        parsed = parse_observation(ctx.observation)
        step = ctx.plan[ctx.step_idx]
        if self.rng.random() < EXEC_SLIP:
            if parsed.links and self.rng.random() < 0.7:
                i, _ = self.rng.choice(list(parsed.links))
                return ExecDecision(Action("click", str(i)), "stay")
            return ExecDecision(Action("search", "sale items"), "stay")
        if step.kind == "vague":
            return self._ground_vague(ctx, step, parsed)
        if step.kind == "search":
            return ExecDecision(Action("search", step.value), "results")
        if step.kind == "click_result":
            hit = find_link(parsed, want_tokens=alpha_tokens(step.value), prefix="item:")
            if hit is not None:
                return ExecDecision(Action("click", str(hit[0])), "item")
        elif step.kind == "click_related":
            hit = find_link(parsed, prefix="related item:")
            if hit is not None and parsed.kind == "item":
                return ExecDecision(Action("click", str(hit[0])),
                                    f"item-other:{parsed.item_name}")
        elif step.kind == "verify":
            if parsed.kind == "item":
                return ExecDecision(Action("type", step.value or parsed.item_name,
                                           field="verify"), "code")
        elif parsed.code:                                  # finish_code
            return ExecDecision(Action("finish", parsed.code), "none")
        return self._surprise(ctx, step, parsed)

    def _surprise(self, ctx: ExecContext, step: PlanStep, parsed: ParsedPage) -> ExecDecision:
        """The page does not afford the step (the plan went stale)."""
        n = self.attempts.get(ctx.step_idx, 0) + 1
        self.attempts[ctx.step_idx] = n
        if self.rng.random() < SURPRISE_LUCKY:
            return self._improvise(ctx, step, parsed)
        expect = "auto" if n >= 2 else "stay"   # after two tries, give the step up
        for s in ctx.plan[:ctx.step_idx + 1][::-1]:
            if s.kind == "search" and s.value:  # re-establish a known state
                return ExecDecision(Action("search", s.value), expect)
        hit = find_link(parsed, prefix="home")
        if hit is not None:
            return ExecDecision(Action("click", str(hit[0])), expect)
        return ExecDecision(Action("noop"), expect)

    def _improvise(self, ctx: ExecContext, step: PlanStep, parsed: ParsedPage) -> ExecDecision:
        """Rarely, a strong executor recovers from a stale plan on its own by
        rewriting the remaining step values with what the page suggests."""
        if parsed.kind == "item" and parsed.hidden:
            step.text = f"Type '{parsed.item_name}' into the verify field."
            step.kind, step.value = "verify", parsed.item_name
            ctx.plan.insert(ctx.step_idx + 1,
                            PlanStep("Read the code and finish with it.", "finish_code"))
            return ExecDecision(Action("type", parsed.item_name, field="verify"), "code")
        canon = ctx.task.reformulations[-1]
        for s in ctx.plan[ctx.step_idx:]:
            if s.kind in ("search", "click_result") and s.value:
                s.text = s.text.replace(ctx.task.alias, canon)
                s.value = canon
        return ExecDecision(Action("search", canon), "stay")

    def _ground_vague(self, ctx: ExecContext, step: PlanStep, parsed: ParsedPage) -> ExecDecision:
        """Best-effort grounding of a value-free step (naive plans)."""
        text = step.text.lower()
        quoted = re.search(r"'([^']+)'", ctx.task.instruction)
        alias = quoted.group(1) if quoted else ctx.task.instruction
        if "look" in text or "search" in text or "find" in text:
            n = self.attempts.get(ctx.step_idx, 0) + 1
            self.attempts[ctx.step_idx] = n
            if self.rng.random() < VAGUE_LUCKY:   # guessed the missing value
                return ExecDecision(Action("search", alias), "auto")
            junk = " ".join(t for t in tokens_of(ctx.task.instruction) if len(t) > 3)
            return ExecDecision(Action("search", junk), "auto" if n >= 2 else "stay")
        if "analyze" in text or "review" in text:
            hit = (find_link(parsed, want_tokens=alpha_tokens(alias), prefix="item:")
                   or find_link(parsed, prefix="item:"))
            if hit is not None:
                return ExecDecision(Action("click", str(hit[0])), "auto")
            return ExecDecision(Action("noop"), "auto")
        if "finish" in text or "wrap" in text:
            return ExecDecision(Action("finish", parsed.code or "unknown"), "none")
        return ExecDecision(Action("noop"), "auto")
