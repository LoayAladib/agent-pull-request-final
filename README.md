# Does Code Review Reach the Risk?

Replication package for the study *"Does Code Review Reach the Risk? Review Escape and Risk Persistence in Agent-Authored Pull Requests"* (Aladib, Su, Yang; University of Wollongong). The manuscript is prepared for submission to *Information and Software Technology* (IST).

The study compares security and supply-chain risk indicators in pull requests (PRs) authored by autonomous coding agents against matched human-authored PRs, and measures how much human inline review reaches the risky diff hunks. It also tracks how long merged risk indicators persist on default branches.

## Status

- **Agent-arm measurement:** the headline analysis uses GitHub's net pull request diff for the agent arm (same notion as the human arm), harvested into `data/agent_pr_diffs.parquet` (~99.9% coverage of eligible merged PRs). See [Reproducing the results](#reproducing-the-results) for available commands. The old patch-based / merge-commit sensitivity is kept under `results/no_merge_run/` and `results/raw/merge_commit_validation.json` for comparison only.
- **Observation cutoff:** follow-up is right-censored at **2026-11-30** (`OBSERVATION_CUTOFF` in `src/risk_escape/config.py`). The earlier 2025-11-30 run is kept in `backups/run_2025cutoff/`.
- **Known-vulnerable versions (D7):** a version counts as known-vulnerable only if an OSV.dev advisory was published on or before the PR's creation date. Versions whose advisories appeared later are reported separately as `D7L` and are not part of the frozen catalogue.
- **Detector review:** one author confirmed 288 positives in a 400-item, rule-assisted sample; 112 items remain unresolved. The 99.7% development codebook-positive rate is not an independent accuracy estimate. See [Validation](#validation).
- **Data deposit:** the anonymous snapshot is not a permanent archive, and a study-specific archival DOI has not been identified. AIDev v4 has its own DOI, `10.5281/zenodo.16919272`.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/risk_escape/` | Python package: data loaders, risk detectors, matching, analysis, reporting, validation |
| `src/risk_escape/detectors/` | Risk indicators: `rc1_deps.py` (dependencies), `rc2_secrets.py` (secrets), `rc3_cicd.py` (CI/CD), `rc4_controls.py` (weakened controls), `rc5_patterns.py` (excluded dangerous-sink candidate) |
| `src/risk_escape/analysis/` | Pilot gate, escape, chance baseline for localisation (`chance.py`), within-repository prevalence model (`within_repo.py`), persistence (survival), regression, equivalence (TOST) |
| `src/risk_escape/matching/` | Coarsened exact matching and covariates |
| `src/risk_escape/validation/` | Codebook, annotation scoring (`agreement.py`), held-out sample builder (`heldout.py`) |
| `scripts/prepare_heldout_revalidation.py` | Creates a private, single-reviewer sample, excluding earlier samples |
| `scripts/suggest_heldout_labels.py` | Creates local rule-based review suggestions; not independent labels |
| `scripts/sync_tables.py` | Copies regenerated tables from `results/generated/tables.tex` into the manuscript by `\label` (inserts `tab:precision` if missing) |
| `data/` | Cached human PR cohort (`human_prs.parquet`, `human_review_comments.parquet`) and SQLite/clone caches |
| `results/raw/` | Current analysis outputs (`summary.json`, persistence and validation CSVs) |
| `backups/run_2025cutoff/` | Full backup of the 2025-cutoff run (results, figures, human cohort, caches); not tracked by git |
| `results/figures/`, `results/generated/` | PNG figures and auto-generated LaTeX tables; the manuscript references figures in `results/figures/` |
| `validation/` | Aggregate review summary and coding guide; private sheets and keys are ignored |
| `tests/` | pytest suite, including checks that manuscript numbers match the serialised results |
| `tex/` | Local, Git-ignored IST manuscript, cover letter, bibliography and highlights (`highlights.tex`) |
| `archive/` | Original Springer-format draft (kept for the record; not used in the build) |

## Requirements

- Python 3.11 or later
- A personal GitHub token in `GITHUB_TOKEN` for the human-PR harvest (`harvest_large.sh` requires it and refuses the work account; do not rely on the `gh` CLI keyring)
- Access to the Hugging Face dataset `hao-li/AIDev` (revision `v4`) for agent PRs
- Network access to the GitHub API and OSV.dev (or use the cached databases in `data/cache/`)
- TeX Live with the `elsarticle` class, `pdflatex`, and `bibtex`, to build the manuscript

Install the package and development tools from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Reproducing the results

Run the unit tests:

```bash
pytest
```

The saved headline results are in `results/raw/summary.json`. The full analysis
requires the ignored input caches and can take substantial time and network access.
Use a personal GitHub token supplied through the environment for harvesting;
never commit tokens. Available CLI steps include:

```bash
export PYTHONPATH=src
python -m risk_escape.cli harvest-human --top-repos 500 --per-repo 100 --per-month-cap 30 --all-months --status-tag done_x4 --workers 8 --require-env-token
python -m risk_escape.cli harvest-agent-diffs
python -m risk_escape.cli run --mode improved --agent-diff-source net --out-subdir raw
python -m risk_escape.cli report --out-subdir raw
python scripts/sync_tables.py
```

Offline robustness analyses use the ignored cached frames, persistence events,
and clone caches. `python -m risk_escape.cli robustness` writes
`results/raw/robustness.json` and creates a qualitative sample, but refuses to
overwrite an existing sample: preserve the coded private sheet before rerunning.
The qualitative 90-PR, two-coder study is separate from the single-person
detector review.

`--status-tag` marks which harvest configuration a repository was completed under, so a new tag re-queries every repository while keeping PRs already cached.

Useful flags for `run`: `--skip-osv-network` (use the cached OSV.dev results only), `--skip-persistence` (skip the git clone survival analysis), and `--mode baseline` (turns off detector hardening and the strict non-author/bot comment filter, for the ablation).

Outputs are written to `results/<out-subdir>/`. A fresh run does not recreate or overwrite the private detector-review sample. Synchronising generated tables does not update narrative claims or the separately reported detector-review table; check them against the saved results.

## Manuscript

```bash
cd tex
pdflatex -interaction=nonstopmode manuscript-ist.tex
bibtex manuscript-ist
pdflatex -interaction=nonstopmode manuscript-ist.tex
pdflatex -interaction=nonstopmode manuscript-ist.tex
```

The manuscript's numbers are checked against `results/raw/summary.json` by `tests/test_manuscript_numbers.py`. The IST formatting rules (abstract length, highlights, keywords, generative AI declaration, reference style) are checked by `tests/test_ist_guidelines.py`.

## Validation

The current detector review is a single-person, rule-assisted review of 400
stratified agent-PR detections. The author confirmed 288 suggested positives and
their reasons collectively; 112 items remain unresolved. The review does not
provide an independent precision estimate or inter-rater agreement. The
non-sensitive counts are in `validation/review_summary.json`; the underlying
suggestions, source snippets, sample manifest, and private key remain ignored in
`validation/heldout/`. The private `annotator_a.csv` label column
remains blank; confirmation was collective, not a separate per-item annotation log.

The sample excludes previous PR/indicator/file combinations. Its private manifest
records the frame hash and seed. All 41 eligible secret-exposure detections are
unresolved. An earlier held-out batch had unverifiable label provenance and was removed; its
results are not treated as human validation. The current sample manifest records
the exclusions used when the replacement sample was drawn.
`scripts/prepare_heldout_revalidation.py`
prepares one sheet and refuses to overwrite an existing output directory.

The 90-PR qualitative escape study used two coders and is separate from the detector
review. Its aggregate scores are retained; the detailed sheet is private.
Detailed persistence event CSVs identify PRs and flagged files and are also kept
local. Ignore rules and untracking affect future commits, not copies already shared
or existing Git history. Check all outputs before publication.

The TOST equivalence analysis is in `src/risk_escape/analysis/equivalence.py`, with a test in `tests/test_equivalence_agreement.py`.

## Data sources and ethics

- Agent PRs come from the public AIDev v4 dataset (`hao-li/AIDev`).
- Human PRs come from public GitHub repositories through the GitHub REST and GraphQL APIs. The harvest stores PR metadata, diffs, and inline review comments in `data/`. Only public data is collected. The harvest queries public repositories through the GitHub API. Check GitHub's terms and your institution's ethics requirements before redistributing these caches.
- Git clones used for the persistence analysis are cached in `data/cache/rq4_clones/`.

## Known limitations

- The development-sample codebook-positive rate is 99.7% for frozen categories (329/330), not independently measured detector precision.
- Inline comment coordinates: 85% of comments on risky agent PRs were made on an earlier commit than the one they now attach to, and AIDev's `position` field is never empty, so outdated comments cannot be flagged directly. The file-level rule in the robustness appendix does not depend on line numbers. The harvested human arm stores no commit or position fields, and its PRs are the first results of GitHub's default search ranking, not a random draw.
- The human arm stores at most 20 review events per PR, so its review funnel can miss events on heavily reviewed PRs.
- The 0/200 recall audit uses the same structural probes as the detectors and is a consistency check, not an independent recall estimate.
- Persistence estimates are right-censored at the 2026-11-30 cutoff. Every sampled PR was merged at least 365 days before it, so all instances have a full year of follow-up.
- Secret indicators (`RC2`) are rare among merged PRs, so their survival estimates rest on few instances.

## Licence

To be decided by the authors before public release.
