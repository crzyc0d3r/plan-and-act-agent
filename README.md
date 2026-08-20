# plan-and-act-agent

A small, fully offline benchmark that demonstrates *why* the Plan-and-Act
agent architecture ([arXiv:2503.09572](https://arxiv.org/pdf/2503.09572))
beats a classic ReAct loop on long-horizon web tasks, using a deterministic
synthetic website and seeded mock policies. No API keys, no network, no
third-party dependencies: `python benchmark.py` reproduces every number below
bit for bit.

## The problem: one loop, one ever-growing context

A ReAct agent runs a single loop: think, act, observe, and append all three
to one context, forever. That design has a structural flaw on long tasks:

- **Everything competes for attention.** Every stale observation, every
  wrong turn, every dead-end search stays in context and dilutes the signal
  of the actual objective. The longer the episode, the worse each decision
  gets.
- **One model does two jobs at once.** Deciding *what* to do next
  (strategy) and *how* to do it on this exact page (grounding) are different
  problems, but ReAct forces a single forward pass to solve both.

## The fix: split planning from acting

Plan-and-Act separates the loop into two roles:

- **Planner.** Reads the user query and the initial page, and writes a
  short sequence of high-level steps. It thinks in units of work, not
  clicks.
- **Executor.** Reads the plan, the current step, the *current* page, and
  its own last couple of actions, then emits exactly one grounded action
  (`search[...]`, `click[...]`, `type[...]`, `finish[...]`). Observations
  the executor no longer needs are dropped, so execution context stays
  bounded instead of growing like a ReAct trace.

### Plan granularity rules

The paper's key practical finding is that a plan is only useful at the right
granularity, and this repo's planners encode exactly that contrast:

| Rule | Good step | Bad step |
|---|---|---|
| One unit of work per step | "Search the catalog for 'ivory prism' using the search box." | "Click the search button." (too small) |
| Steps must be actionable | "In the search results, open the item named 'ivory prism'." | "Analyze the results carefully." (not an action) |
| Steps must name actual values | "Type 'slate kettle 18' into the verify field." | "Look around for whatever the user wants." (no value to ground) |

A *naively* built planner that violates these rules is **worse than no
planner at all**: the executor cannot ground vague steps, so a bad plan
actively misleads it. The benchmark reproduces this.

### Replanning

Static plans go stale the moment the site does something the planner could
not see from the initial page. After **every action**, a replanner may
rewrite the remaining steps given the newest observation. Two examples that
occur in this environment (the second mirrors the paper's example of
rewriting a failed "library at CMU" query into "libraries near CMU"):

- A search for the task's phrasing ("off white prism") returns nothing, so
  the replanner rewrites the remaining steps around the site's own
  vocabulary ("ivory prism").
- An item page turns out to hide its product code behind a verify field, so
  the replanner inserts "Type 'slate kettle 18' into the verify field"
  before the finish step.

## What this repository actually measures

Real LLMs are replaced by **deterministic, seeded mock policies** that model
the failure modes the paper describes, so the whole benchmark runs offline
in about a second:

- The ReAct mock knows how to solve every task, but its per-turn slip
  probability grows with the length of its accumulated trace (attention
  dilution). Slips are wrong clicks, noisy searches, or premature wrong
  answers.
- The executor mock sees only a pruned context, so its slip rate is small
  and *constant*.
- The naive planner emits vague steps the executor can only ground by
  lucky guessing; the good planner emits concrete, valued steps; the
  replanner rewrites remaining steps after surprises.

Because the policies are mocks, the *absolute* success rates are a product
of tuning. What the benchmark reproduces, robustly across seeds, is the
paper's *qualitative* result: *naive planner < no planner (ReAct) < static
planner < replanning*, and the mechanisms behind each gap.

## Results

Paper numbers are WebArena-Lite success rates for the planner ablation
(Table: ReAct-style executor without a planner, a naively built planner, a
properly built planner, and replanning after every action). Simulation
numbers are this repo's defaults: `--episodes 300 --seed 0 --budget 10`.

| Configuration | Paper (WebArena-Lite) | This simulation |
|---|---|---|
| Naive planner | 20.60% | 19.7% |
| ReAct-style, no planner | 36.97% | 36.7% |
| Static (properly built) planner | 43.63% | 59.3% |
| Replanning after every action | 53.94% | 87.0% |

```text
MiniWeb benchmark | episodes=300 seed=0 budget=10

configuration      success  avg steps
-------------------------------------
naive-planner        19.7%       4.81
react                36.7%       6.01
static-planner       59.3%       4.45
replan               87.0%       4.00
-------------------------------------
expected ordering naive-planner < react < static-planner < replan: HOLDS
```

The ordering holds on every seed tested (0, 1, 2, 3, 7, 42). The simulation
overshoots the paper's top two rows because MiniWeb's surprises are always
recoverable by one rewrite; the ordering and the reasons for it are the
point, not the magnitudes.

## Code map

| File | Responsibility |
|---|---|
| `miniweb.py` | The environment. Seeded synthetic product-catalog site: pages rendered as pseudo-HTML text, token-based search, category/item/related links, a gated verify field, distractor pages, and four parameterized task kinds (lookup, paraphrase, multihop, gated). Also defines `Action`, `Task`, and the episode step/budget logic. |
| `agent_core.py` | The contracts everything shares: `parse_observation` (read a page like an LLM would), `PlanStep`, the pruned `ExecContext`, step-completion checks, and the three abstract backends (`ReactBackend`, `PlannerBackend`, `ExecutorBackend`) that a real LLM implementation would subclass. |
| `policies.py` | The seeded mock brains: `ReactPolicy` (slips grow with trace length), `NaivePlanner` (vague steps), `GoodPlanner` (concrete, valued steps), `Replanner` (rewrites remaining steps after surprises), `GroundedExecutor` (grounds one step at a time, bounded context). All tuning constants live at the top. |
| `react_agent.py` | ReAct harness: one loop, appends every thought/action/observation to a single trace that is never pruned, and feeds the whole trace back to the policy each turn. |
| `plan_and_act.py` | Plan-and-Act harness: planner writes the plan, executor grounds one step per turn from a fresh pruned context, harness tracks step completion; with `replan=True` the planner may rewrite the remaining steps after every action. |
| `benchmark.py` | CLI runner: N seeded episodes for all four configurations on identical environments, success/steps table, ordering check, `results/results.json`. |

How the pieces fit: `benchmark.py` builds one `MiniWebEnv` per episode and
hands it to either harness; harnesses talk to policies only through the
abstract backends in `agent_core.py`; policies read pages through
`parse_observation` and emit `Action`s that `miniweb.py` executes.

## Architecture

```mermaid
flowchart TB
    subgraph R["ReAct baseline: one growing loop"]
        RA["Agent (thought + action)"] -->|action| RE[MiniWeb]
        RE -->|observation| RT[("Trace: every thought, action, and observation ever seen")]
        RT -->|full history every turn| RA
    end
    subgraph P["Plan-and-Act"]
        Q["User query + initial page"] --> PL[Planner]
        PL -->|"high-level steps with concrete values"| EX[Executor]
        EX -->|one grounded action| EN[MiniWeb]
        EN -->|"current page only (old observations dropped)"| EX
        EN -->|"newest observation, after every action"| RP[Replanner]
        RP -->|"rewritten remaining steps"| EX
    end
```

## Run it

Requires Python 3.10+. No dependencies.

```bash
# full benchmark, default seed
python benchmark.py --episodes 300

# other seeds / budgets
python benchmark.py --episodes 300 --seed 7
python benchmark.py --episodes 1000 --seed 0 --budget 12

# results land in results/results.json (per-configuration and per-task-kind)
```

Everything is deterministic: the same command line always produces the same
table, and every configuration is evaluated on the same environments.

## Plugging in a real LLM

The mocks exist so the benchmark runs offline, but the seams are real:
subclass `ReactBackend`, `PlannerBackend`, or `ExecutorBackend` in
`agent_core.py`, render the method arguments (task, plan, current page,
recent actions) into a prompt, call your model, and parse the completion
into an `Action` or a list of `PlanStep`. The harnesses and the benchmark
need no changes.

## Reference

*Plan-and-Act: Improving Planning of Agents for Long-Horizon Tasks*, 2025.
https://arxiv.org/pdf/2503.09572
