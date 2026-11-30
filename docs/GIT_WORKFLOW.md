# Git workflow and history

## Branch policy

- `main` is the canonical integration branch for the current POC. Integration
  means software checks passed, not that the CV pipeline has verified accuracy.
- Start each focused change from an up-to-date `main` on a short-lived branch:
  `feat/<topic>`, `fix/<topic>`, `test/<topic>`, or `docs/<topic>`.
- Use one branch and pull request per coherent change. Do not keep adding
  unrelated features after its original purpose is complete.
- Before merging, review the diff, run relevant tests, and record validation
  limits. Use `python -m pytest -q` for the CPU suite. The default selection
  excludes `requires_torch`; on a working PyTorch runtime, use
  `python -m pytest -q -m requires_torch` to exercise those tests too.
- Preserve useful, focused commits. Squash only noisy unpublished topic work
  when appropriate; do not rewrite shared history just to improve appearance.
- After merging and verifying the remote, delete the merged topic branch with
  the owner's approval. Tags, not long-lived feature branches, mark checkpoints.
- Ask before commits, pushes, branch deletion, force-pushes, or history rewrites.
  Never force-push `main`.

Typical PowerShell flow:

```powershell
git switch main
git pull --ff-only origin main
git switch -c fix/one-focused-problem
# Make and validate the change, then request permission to commit/push.
```

In GitHub, open a pull request targeting `main`. Recommended repository settings
are to block force-pushes/deletion of `main` and require PR review/checks once
reviewers and CI actually exist. These settings are recommendations, not
configured or enforced by this document. Do not require nonexistent checks or
an unavailable reviewer in a solo research repository.

## Cleanup on 30 November 2026

The published history contained 13 commits in one linear chain. `main` pointed
at the initial scaffold, while `player-reid` held the subsequent calibration,
identity, teams, ball, shot, and tooling work. There were no existing tags or PRs.

`main` was fast-forwarded to the complete history without changing any existing
commit hash. `player-reid` is retained as a **legacy, merged branch** because
deletion was not explicitly confirmed. Do not continue development there.
Once deletion is approved, it can be removed locally and remotely; its commits
remain reachable through `main` and the checkpoint tags.

Local `refs/agents/...` commits are agent recovery checkpoints, not feature
branches or published project commits. Leave them to the owning tooling. For a
project-only graph, use:

```powershell
git --no-pager log --graph --decorate --oneline --branches --remotes --tags
```

## Published history index

These are historical source milestones, **not validated releases or accuracy
claims**. Checkpoint tags are annotated, should not be moved, and do not imply
that every intermediate state passed the current test suite.

| Commit | Scope | Checkpoint tag |
|---|---|---|
| `6260491` | Initial detection/tracking scaffold | |
| `710cb35` | Automatic court calibration and stabilized player projections | |
| `fcd341b` | Temporal player ReID and court-map review | `checkpoint/reid-2026-10-19` |
| `a085376` | Automatic roles/teams and coverage-aware rendering | |
| `f3f4282` | SportsMOT basketball preparation notebook | |
| `efa2702` | Standalone ball benchmark and tracking | |
| `c449e7e` | Ball benchmark improvements and player-control fusion | |
| `4eaf511` | Unified SAM3 basketball pipeline and video support | `checkpoint/unified-pipeline-2026-11-24` |
| `4a8aeb6` | Rim probing and pass-event tooling | |
| `97f1e22` | Hoop tracking and shot-event pipeline | `checkpoint/shot-events-2026-11-28` |
| `a708871` | Notebook cell identifiers | |
| `61ca13c` | 3D minimap, backboard calibration, and Colab runner | |
| `203316c` | Stage fingerprints, comparison validation, CPU tests, and handoff | `checkpoint/reproducibility-2026-11-30` |

Use experimental checkpoint names until there is an explicitly defined,
validated release. Record source commit, configuration, model versions and
input/output hashes alongside each experiment; a Git tag alone is not enough
to reproduce model results. Keep source videos, model weights, secrets and run
outputs out of Git as specified by [`.gitignore`](../.gitignore).
