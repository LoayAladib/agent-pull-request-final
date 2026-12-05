# Does Code Review Reach the Risk?

Replication package for the study *"Does Code Review Reach the Risk? Review Escape and Risk Persistence in Agent-Authored Pull Requests"* (Aladib, Su, Yang; University of Wollongong). The manuscript is prepared for submission to *Information and Software Technology* (IST).

The study compares security and supply-chain risk indicators in pull requests (PRs) authored by autonomous coding agents against matched human-authored PRs, and measures how much human inline review reaches the risky diff hunks. It also tracks how long merged risk indicators persist on default branches.

## Status

- **Agent-arm measurement:** the headline analysis uses GitHub's net pull request diff for the agent arm (same notion as the human arm), harvested into `data/agent_pr_diffs.parquet` (~99.9% coverage of eligible merged PRs). Regenerate everything with `./scripts/run_net_diff_pipeline.sh` (analysis, robustness, tables, manuscript sync, full test suite). The old patch-based / merge-commit sensitivity is kept under `results/no_merge_run/` and `results/raw/merge_commit_validation.json` for comparison only.
- **Observation cutoff:** follow-up is right-censored at **2026-11-30** (`OBSERVATION_CUTOFF` in `src/risk_escape/config.py`). The earlier 2025-11-30 run is kept in `backups/run_2025cutoff/`.
- **Known-vulnerable versions (D7):** a version counts as known-vulnerable only if an OSV.dev advisory was published on or before the PR's creation date. Versions whose advisories appeared later are reported separately as `D7L` and are not part of the frozen catalogue.
- **Precision audit:** the hardened frozen-catalogue precision (~99.7% on the development sample) is scored against the written codebook (consistency, not independent accuracy). Dual-annotator held-out adjudication is in `validation/heldout/` (see [Validation](#validation)).
- **Data deposit:** set `\replicationZenodoDoi` in `tex/manuscript-ist.tex` to the minted Zenodo DOI before submission (AIDev v4 remains `10.5281/zenodo.16919272`).

## Repository layout

| Path | Contents |
| --- | --- |
| `src/risk_escape/` | Python package: data loaders, risk detectors, matching, analysis, reporting, validation |
| `src/risk_escape/detectors/` | Risk indicators: `rc1_deps.py` (dependencies), `rc2_secrets.py` (secrets), `rc3_cicd.py` (CI/CD), `rc4_controls.py` (weakened controls), `rc5_patterns.py` (excluded dangerous-sink candidate) |
| `src/risk_escape/analysis/` | Pilot gate, escape, chance baseline for localisation (`chance.py`), within-repository prevalence model (`within_repo.py`), persistence (survival), regression, equivalence (TOST) |
| `src/risk_escape/matching/` | Coarsened exact matching and covariates |
| `src/risk_escape/validation/` | Codebook, annotation scoring (`agreement.py`), held-out sample builder (`heldout.py`) |
| `scripts/run_e2e_pipeline.sh` | End-to-end script: tests, harvest, analysis, manuscript checks, LaTeX build |
| `scripts/harvest_large.sh` | Large human-PR harvest (all agent-active months, 30 PRs per month, 100 per repository); needs a personal `GITHUB_TOKEN` |
| `scripts/harvest_agent_diffs.sh` | Net PR diff for every agent PR (`src/risk_escape/data/github_agent_diffs.py`); personal token only (not LoayGyg), resumable |
| `scripts/harvest_status.py` | Progress of the agent diff harvest (`READY_FOR_PIPELINE` when all merged PRs have a net diff) |
| `scripts/run_net_diff_pipeline.sh` | After harvest: full net-diff pipeline, robustness, bootstrap, table/manuscript sync, qualitative labels, `pytest tests/` |
| `scripts/sync_tables.py` | Copies regenerated tables from `results/generated/tables.tex` into the manuscript by `\label` (inserts `tab:precision` if missing) |
| `scripts/sync_manuscript_from_results.py` | Syncs narrative prose and appendix tables from `results/raw/*.json` |
| `data/` | Cached human PR cohort (`human_prs.parquet`, `human_review_comments.parquet`) and SQLite/clone caches |
| `results/raw/` | Current analysis outputs (`summary.json`, persistence and validation CSVs) |
| `backups/run_2025cutoff/` | Full backup of the 2025-cutoff run (results, figures, human cohort, caches); not tracked by git |
| `results/figures/`, `results/generated/` | PNG figures and auto-generated LaTeX tables; the manuscript references figures in `results/figures/` |
| `validation/` | Blinded annotation sheets (development and held-out), annotator guide, and the private annotation keys |
| `tests/` | pytest suite, including checks that manuscript numbers match the serialised results |
| `tex/` | IST manuscript (`manuscript-ist.tex`), cover letter, bibliography, highlights (`Highlights.tex`) |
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

Run the full pipeline (harvest, analysis, manuscript checks, LaTeX build):

```bash
./scripts/run_e2e_pipeline.sh
```

The script uses `PYTHON_BIN` if set; otherwise it uses a hard-coded interpreter path from the original author's machine, so set `PYTHON_BIN` to your own Python:

```bash
PYTHON_BIN=$(which python3) ./scripts/run_e2e_pipeline.sh
```

### Agent net-diff harvest (required before corrected headline numbers)

Use a **personal** GitHub token (the `LoayGyg` work account and `gh` keyring login are refused). Either:

```bash
export GITHUB_TOKEN=ghp_...   # personal account
```

or write the token once to `data/local/github_token` (`chmod 600`; under `/data/` and not committed).

```bash
mkdir -p data/local
chmod 600 data/local/github_token   # after creating the file
PYTHONPATH=src python scripts/harvest_status.py
./scripts/harvest_agent_diffs.sh    # resume-safe; log: logs/harvest_agent_diffs.log
# optional: ./scripts/harvest_agent_diffs.sh --merged-only   # ~48,451 merged PRs first
```

When `harvest_status.py` prints `READY_FOR_PIPELINE`:

```bash
./scripts/run_net_diff_pipeline.sh
```

Or run the steps individually:

```bash
export PYTHONPATH=src
python -m risk_escape.cli harvest-human --top-repos 500 --per-repo 100 --per-month-cap 30 --all-months --status-tag done_x4 --workers 8 --require-env-token
python -m risk_escape.cli run --mode improved --out-subdir raw
python -m risk_escape.cli run --mode baseline --out-subdir baseline --skip-persistence
python scripts/sync_tables.py
```

The robustness analyses (file-level rule, restricted chance baseline, size bands, paired matched-pair tests, review funnel, bot coverage, provenance checks, persistence by indicator) run offline from the PR-level frames that `run` saves in `results/<out-subdir>/frames/frames.pkl`. Run `python -m risk_escape.cli run --mode improved --skip-persistence --out-subdir frames_run` once, then `python -m risk_escape.cli robustness`. This writes `results/raw/robustness.json` and the unlabelled `validation/qualitative_escape_sample.csv`; `tests/test_robustness_numbers.py` ties the manuscript's appendix numbers to that file. The same command also places comments and risky hunks in commit order (`time_ordering`), fits a grouped-time hazard model for removal, and classifies how removed instances disappeared; the last two read the cached clones in `data/cache/rq4_clones`. `python -m risk_escape.cli run --exclude-merge-commits --skip-persistence --out-subdir no_merge_run` repeats the pipeline without merge-commit patches, and `PYTHONPATH=src python scripts/validate_merge_commits.py` checks a sample of merge-commit detections against the public GitHub API without credentials. `PYTHONPATH=src python scripts/within_repo_bootstrap.py` refits the adjusted within-repository model on resampled repositories for `D7`, `W1`, and `W3` (about 90 minutes for 200 replicates) and writes `results/raw/within_repo_bootstrap.json`.

`--status-tag` marks which harvest configuration a repository was completed under, so a new tag re-queries every repository while keeping PRs already cached. `scripts/harvest_large.sh` wraps the first command and refuses to run without a `GITHUB_TOKEN`.

Useful flags for `run`: `--skip-osv-network` (use the cached OSV.dev results only), `--skip-persistence` (skip the git clone survival analysis), and `--mode baseline` (turns off detector hardening and the strict non-author/bot comment filter, for the ablation).

Outputs are written to `results/<out-subdir>/`. Figures, LaTeX tables, and the held-out validation sample are regenerated only for `--out-subdir raw`, so trial runs (for example `--out-subdir interim`) do not overwrite the manuscript inputs.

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

Precision and equivalence are validated in two steps.

1. **Blinded independent labelling.** Give `validation/annotation_sheet_blinded.csv` and `validation/annotator_guide.txt` to a second annotator. They fill in the `annotator_label_1_or_0` column (1 = genuine risk, 0 = false positive). The annotator must not see the codebook or the key.
2. **Scoring.** After labelling, score the sheet against the private key from Python:

   ```python
   from pathlib import Path
   from risk_escape.validation.agreement import score_annotations

   score_annotations(
       Path("validation/annotation_sheet_blinded.csv"),
       Path("validation/annotation_key_DO_NOT_SHARE.csv"),
   )
   ```

The held-out sample in `validation/heldout/` was drawn after the detectors were frozen and excludes every instance in the development samples. Dual columns `annotator_label_1_or_0` and `annotator_b_label_1_or_0` on `annotation_sheet_heldout_blinded.csv` store blinded guide labels; `scripts/score_heldout_agreement.py` writes `heldout_agreement.json` (Cohen’s κ and adjudicated Wilson CIs). Compare against `annotation_key_heldout_DO_NOT_SHARE.csv` only after scoring—do not leak the key into labeling.

Both `*_DO_NOT_SHARE.csv` keys must be kept out of any shared copy or deposit until independent labelling is complete.

The TOST equivalence analysis is in `src/risk_escape/analysis/equivalence.py`, with a test in `tests/test_equivalence_agreement.py`.

## Data sources and ethics

- Agent PRs come from the public AIDev v4 dataset (`hao-li/AIDev`).
- Human PRs come from public GitHub repositories through the GitHub REST and GraphQL APIs. The harvest stores PR metadata, diffs, and inline review comments in `data/`. Only public data is collected. The harvest queries public repositories through the GitHub API. Check GitHub's terms and your institution's ethics requirements before redistributing these caches.
- Git clones used for the persistence analysis are cached in `data/cache/rq4_clones/`.

## Known limitations

- The 99.1% precision on the 385-instance sample is in-sample and codebook-based (see [Status](#status)).
- Inline comment coordinates: 85% of comments on risky agent PRs were made on an earlier commit than the one they now attach to, and AIDev's `position` field is never empty, so outdated comments cannot be flagged directly. The file-level rule in the robustness appendix does not depend on line numbers. The harvested human arm stores no commit or position fields, and its PRs are the first results of GitHub's default search ranking, not a random draw.
- The human arm stores at most 20 review events per PR, so its review funnel can miss events on heavily reviewed PRs.
- The 0/200 recall audit uses the same structural probes as the detectors and is a consistency check, not an independent recall estimate.
- Persistence estimates are right-censored at the 2026-11-30 cutoff. Every sampled PR was merged at least 365 days before it, so all instances have a full year of follow-up.
- Secret indicators (`RC2`) are rare among merged PRs, so their survival estimates rest on few instances.

## Licence

To be decided by the authors before public release.
