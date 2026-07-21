# NeuroSieve: LLM-filtered neurosynth meta-analytic maps

A handy pipeline that uses a large language model (Mistral) to sieve each
paper's relationship to a cognitive term, then runs filtered Neurosynth
meta-analyses and projects the results to surface space.

## Background

[Neurosynth](https://neurosynth.org/) performs automated meta-analysis of
neuroimaging studies by linking cognitive terms to reported activation
coordinates. However, a term appearing in a paper's abstract does **not**
guarantee it was the experimental condition of interest — it may be a control
condition, background framing, or simply mentioned in passing.

This pipeline refines the standard Neurosynth workflow by:

1. **LLM classification** — each term–paper pair is scored by Mistral as
   `primary_condition`, `contrast_condition`, `background_only`, or `absent`.
2. **Filtered meta-analyses** — three variants are generated per term:
   - `_orig` — all studies that Neurosynth associates with the term (standard).
   - `_strict` — among the studies selected by the original NeuroSynth text-processing, **only** LLM high-confidence
     `primary_condition` studies are retained.
   - `_extended` — all studies that LLM assigns high-confidence `primary_condition` to, across the entire NeuroSynth corpus.
3. **Surface projection** — z-maps are projected to `fsaverage7` surface space.
4. **Parcellation** — surface maps are reduced to the Desikan-Killiany atlas.

> **Important**: LLM classifications are **not ground truth**. They are
> probabilistic predictions that should be verified against the original
> papers. Always inspect the `reasoning` field and spot-check classifications
> before drawing scientific conclusions.

## Prerequisites

- Python ≥ 3.10
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- FreeSurfer (for `mri_vol2surf`; `$SUBJECTS_DIR` must be set)
- A [Mistral API key](https://console.mistral.ai/)

## Installation

```bash
# Clone and enter the project
cd neurosynth-llm

# Install with uv (recommended)
uv sync
```

> **Note**: `neurosynth` is installed from a [custom fork](
> https://github.com/liuzhenqi77/neurosynth). `netneurotools` is installed from
> the [netneurolab/netneurotools](
> https://github.com/netneurolab/netneurotools) repository. These are
> configured in `pyproject.toml` under `[tool.uv.sources]`.

## Data Setup

Place the following files under `data/`:

```
data/
├── neurosynth-data-old/
│   ├── database.txt          # Neurosynth database
│   └── features.txt          # Neurosynth features
└── neurosynth-data-old-pubmed-abstracts.csv  # PMID, title, abstract
```

The `database.txt` and `features.txt` files come from the
[neurosynth-data](https://github.com/neurosynth/neurosynth-data) repository at
[commit `e8f27c4`](
https://github.com/neurosynth/neurosynth-data/tree/e8f27c4a9a44dbfbc0750366166ad2ba34ac72d6).
The PubMed abstracts CSV can be fetched from the PubMed IDs in the database
using the [NCBI E-utilities API](
https://www.ncbi.nlm.nih.gov/books/NBK25501/). The CSV must contain columns:
`pmid`, `title`, `abstract`.

## Configuration

Edit `main.py` to adjust:

| Variable | Description |
|---|---|
| `SEL_TERMS` | List of cognitive terms to process |
| `WHICH_RUN` | Run identifier; output goes to `outputs/<WHICH_RUN>/` |
| `MISTRAL_MODEL` | Mistral model name (default: `mistral-small-latest`) |

Set your API key via environment variable:

```bash
export MISTRAL_API_KEY="your-key-here"
```

Or edit the `MISTRAL_API_KEY` fallback string in `main.py`.

## Usage

```bash
uv run main.py
```

The pipeline runs in five check-pointed steps — you can safely interrupt and
re-run; completed steps will be skipped.

### What happens at each step

**Step 1 — Submit batch jobs.** One JSONL file per term is created (one request
per paper), uploaded to Mistral, and a batch job is submitted. Job IDs are saved
to `outputs/<run>/batch_jobs_submitted.pkl`.

**Step 2 — Poll & parse.** The script polls all batch jobs every 60 seconds
until they complete. Mistral batch jobs are **asynchronous** — they can take
minutes to hours depending on queue load. It is safe to Ctrl+C during polling;
re-running will resume from the saved pickle. Results are written to
`term_roles.csv`. Any failed individual requests (`stage: request`) or
malformed LLM outputs that cannot be parsed (`stage: parsing`) are written
to `term_roles_errors.csv`. Note that this pipeline does **not**
automatically retry errors.

**Step 3 — Meta-analyses.** Three Neurosynth meta-analyses per term (`_orig`,
`_strict`, `_extended`). Skipped if `.nii.gz` outputs already exist.

**Step 4 — Surface projection.** `mri_vol2surf` runs in parallel (8 workers)
to project `association-test_z` and `uniformity-test_z` maps to `fsaverage7`.

**Step 5 — Parcellation.** Surface `.mgh` files are reduced to Desikan-Killiany
region averages via `netneurotools.interface.vertices_to_parcels`, saved as
`.npy`.

## Cost & time considerations

The Neurosynth database contains ~14,370 abstracts. Sending each abstract to an
LLM synchronously would take hours per term. To deal with time, we use Mistral's
[batch API](https://docs.mistral.ai/capabilities/batch/), which processes
requests asynchronously — results typically return in minutes to a few hours.
This code can be easily adapted to [OpenAI](
https://platform.openai.com/docs/guides/batch) or [Anthropic](
https://docs.anthropic.com/en/docs/build-with-claude/batch-processing), which
also provide batch endpoints.

To deal with cost, we use `mistral-small-latest`. For a rough estimate, ~20
terms cost about **€5 in total**.

### Output structure

```
outputs/<WHICH_RUN>/
├── batch_jobs_submitted.pkl       # Mistral job IDs
├── term_roles.csv                 # LLM classifications
├── term_roles_errors.csv          # Any failed requests (if present)
├── pkg-neurosynth_r-6mm_orig/<term>/
├── pkg-neurosynth_r-6mm_strict/<term>/
├── pkg-neurosynth_r-6mm_extended/<term>/
│   ├── association-test_z.nii.gz
│   ├── uniformity-test_z.nii.gz
│   ├── lh.fsa7.association-test_z.mgh
│   ├── lh.fsa7.association-test_z.aparc.npy
│   └── ...
```

## Citations

If you use this pipeline, please cite:

- **Neurosynth**
  - https://github.com/neurosynth/neurosynth
  - https://doi.org/10.1038/nmeth.1635
- **netneurotools**
  - https://github.com/netneurolab/netneurotools
  - https://www.biorxiv.org/content/10.1101/2025.09.09.675160v1
- **Mistral AI**
  - https://mistral.ai/

## Maintenance & contributions

This project is provided as-is for research purposes. Contributions are welcome — feel free to open a pull request. If you find a critical bug, please raise an issue.
