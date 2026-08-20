"""MiniWeb: a deterministic, seeded synthetic website for benchmarking web agents.

The environment simulates a tiny product-catalog site. Every page is rendered
as pseudo-HTML text (the observation). Actions: search[query] (all query
tokens must appear in an item's name to match), click[link_id],
type[field=value], finish[answer]. An episode succeeds when finish[] names
the true product code within the step budget.

Task kinds: lookup (search the catalog name, open the item, read the code),
paraphrase (the task uses off-site vocabulary, so the literal search returns
nothing and must be reformulated), multihop (follow the anchor item's
"related item" link and report THAT code), gated (the code is hidden until
the item's full name is typed into a verify field, discoverable only on the
item page). Everything derives from an integer seed, so an episode is fully
reproducible and identical across agent configurations.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

DEFAULT_BUDGET = 10

ADJECTIVES = ["crimson", "amber", "cobalt", "ivory", "olive", "violet", "copper", "slate"]
NOUNS = ["kettle", "lantern", "satchel", "compass", "teapot", "hammock", "journal", "prism"]
CATEGORIES = ["kitchen", "outdoors", "office", "decor"]
# Canonical adjective -> paraphrase a task may use instead. The site search
# only knows canonical vocabulary, so paraphrased queries come back empty.
PARAPHRASES = {
    "crimson": "deep red", "amber": "golden yellow", "cobalt": "rich blue",
    "ivory": "off white", "olive": "muted green", "violet": "soft purple",
    "copper": "reddish brown", "slate": "grey stone",
}
TASK_MIX = (("lookup", 0.40), ("paraphrase", 0.30), ("multihop", 0.15), ("gated", 0.15))


def stable_seed(*parts: object) -> int:
    """Deterministic 64-bit seed from arbitrary parts.

    Uses sha256 rather than Python's hash(), which is salted per process and
    would break run-to-run reproducibility.
    """
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def tokens_of(text: str) -> list[str]:
    """Lowercase word tokens with punctuation stripped."""
    cleaned = "".join(c if c.isalnum() else " " for c in text.lower())
    return [t for t in cleaned.split() if t]


@dataclass(frozen=True)
class Action:
    """A grounded browser action. kind is one of search|click|type|finish|noop."""
    kind: str
    arg: str = ""
    field: str = ""

    def __str__(self) -> str:
        if self.kind == "type":
            return f"type[{self.field}={self.arg}]"
        if self.kind == "noop":
            return "noop[]"
        return f"{self.kind}[{self.arg}]"


@dataclass(frozen=True)
class Item:
    item_id: int
    name: str
    code: str
    category: str
    related_id: int


@dataclass(frozen=True)
class Task:
    """One episode's goal.

    reformulations lists ways to name the target, alias first and the site's
    own vocabulary last; it stands in for the linguistic knowledge a real
    language model would use to rephrase a failed query.
    """
    kind: str
    instruction: str
    alias: str
    reformulations: tuple[str, ...]
    target_id: int
    answer: str


@dataclass(frozen=True)
class StepResult:
    observation: str
    done: bool
    success: bool


@dataclass(frozen=True)
class EpisodeResult:
    success: bool
    steps: int


class MiniWebEnv:
    """A deterministic episode: one generated site, one task, a step budget."""

    def __init__(self, seed: int, budget: int = DEFAULT_BUDGET) -> None:
        rng = random.Random(seed)
        self.items = self._build_items(rng)
        self.task = self._build_task(rng)
        self.budget = budget
        self.reset()

    def _build_items(self, rng: random.Random) -> list[Item]:
        pairs = rng.sample([(a, n) for a in ADJECTIVES for n in NOUNS], 20)
        codes = rng.sample(range(1000, 10000), 20)
        items = []
        for i, ((adj, noun), code) in enumerate(zip(pairs, codes)):
            name = f"{adj} {noun} {rng.randint(2, 19)}"
            related = (i + rng.randrange(1, 20)) % 20
            items.append(Item(i, name, f"SKU-{code}", rng.choice(CATEGORIES), related))
        return items

    def _build_task(self, rng: random.Random) -> Task:
        roll, acc, kind = rng.random(), 0.0, TASK_MIX[-1][0]
        for name, share in TASK_MIX:
            acc += share
            if roll < acc:
                kind = name
                break
        target = rng.choice(self.items)
        adj, noun = target.name.split()[:2]
        canonical = f"{adj} {noun}"
        alias, refs, answer = canonical, (canonical,), target.code
        text = "Find the product '{alias}' on MiniWeb and finish with its product code."
        if kind == "paraphrase":
            alias = f"{PARAPHRASES[adj]} {noun}"
            refs = (alias, canonical)
        elif kind == "multihop":
            answer = self.items[target.related_id].code
            text = ("Find the product '{alias}' on MiniWeb, open its related item, "
                    "and finish with the related item's product code.")
        return Task(kind, text.format(alias=alias), alias, refs, target.item_id, answer)

    # ------------------------------------------------------------ dynamics
    def reset(self) -> str:
        """Reset to the home page and return the first observation."""
        self.loc: tuple = ("home",)
        self.verified: set[int] = set()
        self.steps_taken = 0
        self.done = False
        self.success = False
        self._note = ""
        return self._render()

    def step(self, action: Action) -> StepResult:
        """Apply one action; returns the new observation, done and success flags."""
        if self.done:
            raise RuntimeError("episode is over")
        self.steps_taken += 1
        self._note = ""
        if action.kind == "finish":
            self.done = True
            self.success = action.arg.strip().lower() == self.task.answer.lower()
        elif action.kind == "search" or (action.kind == "type" and action.field == "search"):
            self.loc = ("results", " ".join(tokens_of(action.arg)))
        elif action.kind == "type":
            self._type(action)
        elif action.kind == "click":
            self._click(action)
        else:
            self._note = "NOTE: the agent hesitated and did nothing this turn."
        if not self.done and self.steps_taken >= self.budget:
            self.done = True
        return StepResult(self._render(), self.done, self.success)

    def _type(self, action: Action) -> None:
        if self.loc[0] == "item" and action.field == "verify":
            item = self.items[self.loc[1]]
            if " ".join(tokens_of(action.arg)) == item.name:
                self.verified.add(item.item_id)
            else:
                self._note = "NOTE: verification failed; the typed name did not match."
        else:
            self._note = f"NOTE: there is no '{action.field}' field on this page."

    def _click(self, action: Action) -> None:
        links = self._links()
        try:
            self.loc = links[int(action.arg)][1]
        except (ValueError, IndexError):
            self._note = f"NOTE: link id '{action.arg}' does not exist on this page."

    def _links(self) -> list[tuple[str, tuple]]:
        loc = self.loc
        if loc[0] == "home":
            links = [(f"Category: {c}", ("category", c)) for c in CATEGORIES]
            return links + [("About MiniWeb", ("about",))]
        if loc[0] == "category":
            links = [(f"Item: {it.name}", ("item", it.item_id))
                     for it in self.items if it.category == loc[1]]
            return links + [("Home", ("home",))]
        if loc[0] == "item":
            it = self.items[loc[1]]
            rel = self.items[it.related_id]
            return [("Home", ("home",)),
                    (f"Category: {it.category}", ("category", it.category)),
                    (f"Related item: {rel.name}", ("item", rel.item_id))]
        if loc[0] == "results":
            qt = set(tokens_of(loc[1]))
            hits = [it for it in self.items if qt and qt <= set(tokens_of(it.name))]
            links = [(f"Item: {it.name}", ("item", it.item_id)) for it in hits]
            return links + [("Home", ("home",))]
        return [("Home", ("home",))]

    def _render(self) -> str:
        loc = self.loc
        if loc[0] == "home":
            title, body = "Home", ["Welcome to MiniWeb, a tiny product catalog."]
        elif loc[0] == "category":
            title, body = f"Category: {loc[1]}", [f"Products filed under '{loc[1]}':"]
        elif loc[0] == "about":
            title, body = "About", ["MiniWeb is a synthetic site for benchmarking web agents."]
        elif loc[0] == "results":
            title = f'Search results for "{loc[1]}"'
            n_hits = sum(1 for t, _ in self._links() if t.startswith("Item: "))
            body = ["No items matched your query." if n_hits == 0 else f"{n_hits} item(s) matched."]
        else:
            it = self.items[loc[1]]
            title = f"Item: {it.name}"
            gated = self.task.kind == "gated" and it.item_id == self.task.target_id
            if gated and it.item_id not in self.verified:
                code_line = ("Product code: [hidden] - type the item's full name into the "
                             "'verify' field to reveal it (type[verify=<full item name>]).")
            else:
                code_line = f"Product code: {it.code}"
            body = [f"Category: {it.category}", code_line]
        lines = [f"=== MiniWeb :: {title} ==="]
        if self._note:
            lines.append(self._note)
        lines.extend(body)
        lines.append("Links:")
        lines.extend(f"  [{i}] {text}" for i, (text, _) in enumerate(self._links()))
        lines.append("Search box: search[<query>]")
        return "\n".join(lines)
