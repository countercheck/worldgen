# Worldgen

Hex-based procedural world generator for TTRPGs, worldbuilding, and wargaming.
1 hex = 1 km. Python 3.11+. Every run is fully reproducible from a single integer seed.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Commands

```bash
python3 -m pytest          # run tests, in parallel (pytest-xdist, one worker per core)
python3 -m pytest -n0      # in sequence, for --pdb or ordered output
python3 -m ruff check .    # lint
python3 -m ruff format .   # format
python3 -m mypy            # type check (worldgen/ only)
python3 -m vulture         # dead code
cd campaign && npm run lint && npm run typecheck
```

## Static analysis

ruff (complexity at 15, security, NumPy and assorted bug rules), mypy, vulture, and
eslint/tsc for `campaign/` all gate CI and the pre-commit hook. Findings that predate a
check are a **baseline** held in inline suppressions: `# noqa: <code>`,
`# type: ignore[<code>]`, `// eslint-disable-line complexity`, and the "Baseline" sections
of `tools/vulture_whitelist.py`. Each tool flags a suppression that has stopped being
needed, so the baseline can only shrink.

CI type-checks against the numpy and numba pinned in `typecheck-constraints.txt`, since
both ship type information that changes between releases. If mypy passes for you and
fails in CI, the cause is usually your venv's numpy or numba version. Install the
pinned ones to reproduce: `pip install -c typecheck-constraints.txt numpy numba`.

- Never add a suppression to get new code through. Fix the finding instead. The one
  exception is a genuine false positive, and then the comment says why.
- If you fix a baselined finding, delete its suppression in the same change.
- The baseline is tech debt. Shrinking it follows the same issue process as other debt.

## Architecture (never violate)

See `docs/ARCHITECTURE.md` for Mermaid diagrams of the layer structure and the
generation pipeline in run order.

- `core/` — data types and pipeline only; no rendering, no file I/O
- `stages/` — pure transformers: `stage.run(WorldState) -> WorldState`
- `export/` — all file I/O lives here; stages never write files and import nothing from
  it except the two read-only loaders `export.heightmap_import` and `export.culture_packs`.
  `export/__init__` loads its writers lazily, so reading through a loader never pulls in
  matplotlib
- `render/` — matplotlib debug viewer; never imported by stages or core
- `analysis/` — measurements over a finished world (drainage-network shape, and whatever
  follows); imports `core/` only, does no file I/O, and is **never imported by a stage** —
  a stage that could read its own report card would start tuning itself against a metric
- `web/` — `worldgen serve`, the local web interface; the top layer beside `cli.py`, and
  **imported by no other package**

These are checked, not just described: `tests/test_layering.py` parses every module and
fails on a layer importing one above it. Add a rule there when you add one here.
- All random calls use a seeded `numpy.random.Generator` passed explicitly — no global state
- All tunable parameters live in `WorldConfig`; nothing hardcoded in stage logic
- A `dict`, `list`, `set`, `tuple` or `frozenset` annotation says what it holds —
  `dict[HexCoord, float]`, not `dict`; `dict[str, Any]` only for a genuinely mixed mapping
  such as JSON. Checked too: `tests/test_annotations.py` fails on a bare one, since no ruff
  rule catches it

## Testing rules

- Every stage gets a corresponding test file in `tests/`
- Write tests for new code before or immediately after implementing it — never skip
- Tests assert structural invariants, not exact values (outputs are seed-dependent)
- Key invariants: rivers reach ocean, no uphill flow, city separation respected,
  road paths connected, JSON round-trips losslessly, same seed → same output

## Worktrees (required)

All work happens in a git worktree, never in the main checkout. Before editing any
file, create one under `.claude/worktrees/<name>` on its own branch (the `EnterWorktree`
tool does this; by hand: `git worktree add .claude/worktrees/<name> -b <branch> master`).
`.claude/worktrees/` is gitignored.

- One task, one worktree, one branch. Don't reuse another session's worktree.
- The main checkout's `.venv` works from a worktree: `python3 -m pytest` run from the
  worktree root imports the worktree's `worldgen/`, not the editable install's.
- `campaign/node_modules` is not shared — run `npm install` in the worktree's `campaign/`.
- Remove the worktree once its branch is merged: `git worktree remove .claude/worktrees/<name>`.

## Tech debt

Tracked as GitHub issues labelled `tech-debt`, not in a file in the repo. The pinned issue
#131 gives the order to work them in. `TECH_DEBT.md` is retired; its items became #113–#130.

- Found some debt you aren't fixing now? Open an issue with the `tech-debt` label. Give its
  category, a priority score (Priority = (Impact + Risk) × (6 − Effort), each 1–5) and an
  effort size (S/M/L). Then record what you measured and the shape of the fix. If its order
  relative to other debt matters, add it to #131.
- Closing one: close the issue from the PR (`Closes #N`) and tick it in #131.
- Deciding something should *not* be fixed: close it as "not planned" with the reason, so
  it isn't raised again.
- In code, cite the issue (`tech-debt #116`), never an item number.

## Pre-commit checks

The pre-commit hook runs `ruff check`, `ruff format --check`, `mypy`, `vulture` and
`pytest` before every commit. It also runs the campaign's eslint and tsc when the
commit touches `campaign/`. It is tracked at `.githooks/pre-commit`; install it once after cloning:

```bash
git config core.hooksPath .githooks
```

It runs with the project's `.venv` (the main checkout's, from a worktree), not whatever
`python3` is first on PATH, which may lack pytest-xdist.

To bypass in an emergency: `git commit --no-verify` (use sparingly).

## Implementation order

Follow the phase order in `worldgen_plan.md`. Do not start a new phase until
the debug viewer confirms the current phase output looks geographically plausible.
