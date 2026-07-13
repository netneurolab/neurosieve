#!/usr/bin/env python3
"""Neurosynth LLM-filtered meta-analysis pipeline.

Steps:
  1. Submit Mistral batch jobs to classify each term's role per paper.
  2. Download & parse batch results.
  3. Run Neurosynth meta-analyses: original / strict / extended.
  4. Project association/uniformity z-maps to fsaverage7 surface (parallel).
  5. Parcellate surface maps to Desikan-Killiany atlas.
"""

# ---------------------------------------------------------------------------
# Imports ------------------------------------------------------------------
# ---------------------------------------------------------------------------
import json
import os
import pickle
import subprocess
import time
from pathlib import Path

import joblib
import nibabel as nib
import numpy as np
import pandas as pd
from mistralai.client import Mistral
from netneurotools.interface import vertices_to_parcels
import neurosynth as ns

# ---------------------------------------------------------------------------
# Cognitive terms to classify -----------------------------------------------
# ---------------------------------------------------------------------------
# Each term will be scored against every paper abstract via Mistral batch API.
# Comment/uncomment terms to control which ones are processed.
SEL_TERMS = [
    "insight",
    # "integration",
    # "balance",
    # "association",
    # "strength",
    # "induction",
    # "learning",
    # "focus",
    # "categorization",
    # "context",
    # "sustained attention",
    # "reinforcement learning",
    # "updating",
    # "effort",
    # "reward anticipation",
    # "consciousness",
    # "verbal fluency",
    # "visual perception",
    # "manipulation",
    # "eating",
    # "goal",
    # "planning",
]

# ---------------------------------------------------------------------------
# Run & API config – change WHICH_RUN to start a new output folder ----------
# ---------------------------------------------------------------------------
WHICH_RUN = "20260712-1655"
# Mistral API credentials – prefer setting MISTRAL_API_KEY env var
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY", "<FILL IN YOUR KEY>")
MISTRAL_MODEL = "mistral-small-latest"

# ---- IO paths ----------------------------------------------------------
DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs") / WHICH_RUN
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Neurosynth database & feature files
NEUROSYNTH_DB = Path("data/neurosynth-data-old/database.txt")
NEUROSYNTH_FEATURES = Path("data/neurosynth-data-old/features.txt")

# FreeSurfer fsaverage subject directory (reads $SUBJECTS_DIR)
FSAVERAGE_DIR = Path(os.environ["SUBJECTS_DIR"]) / "fsaverage"
APARC_ANNOT_LH = FSAVERAGE_DIR / "label" / "lh.aparc.annot"
APARC_ANNOT_RH = FSAVERAGE_DIR / "label" / "rh.aparc.annot"

# ---------------------------------------------------------------------------
# Mistral batch API: structured output schema & system prompt ----------------
# ---------------------------------------------------------------------------
# Each abstract is classified into one of four term_role categories.
TERM_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "NeuroimagingTermRelevance",
        "schema": {
            "type": "object",
            "properties": {
                "term_role": {
                    "type": "string",
                    "enum": [
                        "primary_condition",
                        "contrast_condition",
                        "background_only",
                        "absent",
                    ],
                },
                "confidence": {"type": "string", "enum": ["high", "low"]},
                "reasoning": {"type": "string"},
            },
            "required": ["term_role", "confidence", "reasoning"],
        },
    },
}

# System prompt instructs the LLM how to classify each term–abstract pair.
SYSTEM_PROMPT = (
    "You are an expert in cognitive neuroscience. All studies in this database are confirmed "
    "neuroimaging studies that report brain activation coordinates.\n"
    "Your sole task: determine what role the provided term plays in this specific study.\n"
    "- primary_condition: the term names the psychological process, cognitive function, "
    "behavioural task, or mental state that participants were engaged in or experiencing "
    "WHILE being scanned, and to which the reported activation coordinates are attributed.\n"
    "- contrast_condition: the term describes a baseline or control condition being "
    "subtracted from, not the condition of interest.\n"
    "- background_only: the term appears in abstract but only to frame or motivate the study, "
    "not as a scanned condition.\n"
    "- absent: the term is not meaningfully present.\n"
    "Rules:\n"
    "- Use only information present in the abstract. Do not infer unstated methods or conditions.\n"
    "- If genuinely ambiguous, choose the most likely role and set confidence to low.\n"
    "- For reasoning, cite the shortest abstract phrase that determined your classification."
)


def make_user_prompt(title, abstract, term):
    """Format a single term + paper into the user message for batch submission."""
    return f"Term: {term}\nTitle: {title}\nAbstract: {abstract}\n"


# ---------------------------------------------------------------------------
# Neurosynth meta-analysis helper -------------------------------------------
# ---------------------------------------------------------------------------
# Output images that Neurosynth generates.
META_FILES = ["pA", "pAgF", "pFgA", "association-test_z", "uniformity-test_z"]


def run_neurosynth(
    term,
    pubmed_ids,
    output_dir,
    suffix="",
    dataset=None,
):
    """Run a Neurosynth meta-analysis and save result images.

    Skips if all expected .nii.gz outputs already exist on disk.
    """
    ma_path = (
        output_dir / f"pkg-neurosynth_r-6mm{suffix}" / term.replace(" ", "_")
    )
    ma_path.mkdir(parents=True, exist_ok=True)

    if not all((ma_path / f"{f}.nii.gz").exists() for f in META_FILES):
        ma = ns.MetaAnalysis(dataset, pubmed_ids)
        ma.save_results(ma_path, image_list=META_FILES)


# ---------------------------------------------------------------------------
# Surface projection: mri_vol2surf ------------------------------------------
# ---------------------------------------------------------------------------
# Target resolutions: fsaverage (fsaverage7) surface.
SURF_RESOLUTIONS = [
    ("fsaverage", "fsa7"),
    # ("fsaverage6", "fsa6"),
    # ("fsaverage5", "fsa5"),
    # ("fsaverage4", "fsa4"),
    # ("fsaverage3", "fsa3"),
]
# Metrics to project from volume to surface.
SURF_METRICS = ["association-test_z", "uniformity-test_z"]
# Meta-analysis variants.
SURF_SUFFIXES = ["_orig", "_strict", "_extended"]


def build_vol2surf_commands():
    """Return a flat list of mri_vol2surf commands (each as a list of args)."""
    term_roles = pd.read_csv(OUTPUT_DIR / "term_roles.csv")
    terms = sorted(term_roles["term"].unique())
    cmds = []

    for suffix in SURF_SUFFIXES:
        for term in terms:
            ma_path = (
                OUTPUT_DIR
                / f"pkg-neurosynth_r-6mm{suffix}"
                / term.replace(" ", "_")
            )
            for metric in SURF_METRICS:
                for res, res_str in SURF_RESOLUTIONS:
                    for hemi in ["lh", "rh"]:
                        src = str(ma_path.resolve() / f"{metric}.nii.gz")
                        dst = str(
                            ma_path.resolve()
                            / f"{hemi}.{res_str}.{metric}.mgh"
                        )
                        cmds.append(
                            [
                                "mri_vol2surf",
                                "--src",
                                src,
                                "--out",
                                dst,
                                "--hemi",
                                hemi,
                                "--mni152reg",
                                "--trgsubject",
                                res,
                                "--projfrac",
                                "0.5",
                                "--interp",
                                "nearest",
                            ]
                        )
    return cmds


def run_vol2surf_parallel(n_jobs=8):
    """Execute mri_vol2surf commands in parallel via joblib."""
    cmds = build_vol2surf_commands()
    if not cmds:
        print("No vol2surf commands generated.")
        return

    print(f"Running {len(cmds)} mri_vol2surf commands with {n_jobs} workers …")

    def _run(cmd):
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300
        )
        return proc.returncode, proc.stderr.strip()

    results = joblib.Parallel(n_jobs=n_jobs, verbose=10)(
        joblib.delayed(_run)(cmd) for cmd in cmds
    )

    errors = [(i, ret, err) for i, (ret, err) in enumerate(results) if ret != 0]
    if errors:
        print(f"  {len(errors)} failures:")
        for i, ret, err in errors:
            print(f"    [{i}] ERR({ret}): {err[:120]}")

    print("vol2surf complete.")


# ---------------------------------------------------------------------------
# Pipeline: checkpoint-driven execution -------------------------------------
# ---------------------------------------------------------------------------
# Steps 1 & 2 are skippable if their output files already exist.
# Steps 3–5 always run (they handle internal skipping via file existence).
BATCH_PKL = OUTPUT_DIR / "batch_jobs_submitted.pkl"
TERM_ROLES_CSV = OUTPUT_DIR / "term_roles.csv"

# ---- Load NeuroSynth dataset ---------------------------------------------
print("Loading Neurosynth dataset …")
ns_dataset = ns.Dataset(str(NEUROSYNTH_DB.resolve()))
ns_dataset.add_features(str(NEUROSYNTH_FEATURES.resolve()))

# =========================================================================
# STEP 1: Submit Mistral batch jobs ----------------------------------------
# =========================================================================
# Creates one JSONL file per term, uploads it, and submits a batch job.
# Result: batch_jobs_submitted.pkl containing job IDs for each term.
if BATCH_PKL.exists():
    print("--- STEP 1 SKIPPED ---")
    print(f"  {BATCH_PKL} already exists – batch jobs were already submitted.")
else:
    print("--- STEP 1: Submit Mistral batch jobs ---")
    # Connect to Mistral API.
    client = Mistral(api_key=MISTRAL_API_KEY)
    # Load paper abstracts.
    df = pd.read_csv(DATA_DIR / "neurosynth-data-old-pubmed-abstracts.csv.gz")
    jobs = {}

    for term in SEL_TERMS:
        # Write one JSONL file with a request per paper for this term.
        jsonl_path = OUTPUT_DIR / f"batch_input_{term.replace(' ', '_')}.jsonl"
        with open(jsonl_path, "w") as f:
            for row in df.itertuples():
                record = {
                    "custom_id": f"{row.pmid}__{term}",
                    "body": {
                        "max_tokens": 128,
                        "response_format": TERM_SCHEMA,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": make_user_prompt(
                                    row.title, row.abstract, term
                                ),
                            },
                        ],
                    },
                }
                f.write(json.dumps(record) + "\n")
        print(f"  [{term}] Written {len(df)} requests → {jsonl_path}")

        # Upload JSONL file to Mistral.
        with open(jsonl_path, "rb") as f:
            uploaded = client.files.upload(
                file={"file_name": str(jsonl_path), "content": f},
                purpose="batch",
            )

        # Submit the batch job.
        job = client.batch.jobs.create(
            input_files=[uploaded.id],
            model=MISTRAL_MODEL,
            endpoint="/v1/chat/completions",
            metadata={"job": "pubmed-term-scoring", "term": term},
        )
        jobs[term] = job
        print(f"  [{term}] Batch submitted: {job.id}")

    # Persist job IDs so we can resume polling later.
    with open(BATCH_PKL, "wb") as f:
        pickle.dump(jobs, f)
    print(f"  Saved → {BATCH_PKL}")

# =========================================================================
# STEP 2: Poll jobs & parse results ----------------------------------------
# =========================================================================
# Polls each batch job every 60 s until all are SUCCESS / FAILED / TIMEOUT.
# It is safe to Ctrl+C during polling – re-run will resume from the pickle.
# Result: term_roles.csv with LLM classifications for every term–paper pair.
if TERM_ROLES_CSV.exists():
    print("--- STEP 2 SKIPPED ---")
    print(f"  {TERM_ROLES_CSV} already exists – results already downloaded & parsed.")
else:
    print("--- STEP 2: Poll jobs & parse results ---")
    print("  (Safe to Ctrl+C during polling – re-run will resume.)")
    # Reconnect and reload job IDs from pickle.
    client = Mistral(api_key=MISTRAL_API_KEY)
    with open(BATCH_PKL, "rb") as f:
        jobs = pickle.load(f)

    # Poll loop: checks all pending jobs every 60 seconds.
    pending = dict(jobs)
    while pending:
        for term, job in list(pending.items()):
            job = client.batch.jobs.get(job_id=job.id)
            print(
                f"  [{term}] {job.status}  "
                f"succeeded={job.succeeded_requests}  failed={job.failed_requests}"
            )
            if job.status in ("SUCCESS", "FAILED", "TIMEOUT_EXCEEDED"):
                jobs[term] = job
                del pending[term]
        if pending:
            time.sleep(60)

    results = []
    errors = []

    # Download & parse each job's output (or error) file.
    for term, job in jobs.items():
        if job.status != "SUCCESS":
            # Job-level failure – record and skip.
            errors.append(
                {
                    "term": term,
                    "error": f"Job ended with status {job.status}",
                    "stage": "job",
                }
            )
            continue

        if job.failed_requests > 0:
            # Some individual requests failed – download error file for inspection.
            error_raw = client.files.download(file_id=job.error_file).read()
            err_path = OUTPUT_DIR / f"batch_error_{term.replace(' ', '_')}.jsonl"
            err_path.write_bytes(error_raw)

            for line in error_raw.decode().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                pmid, rec_term = rec["custom_id"].split("__", 1)
                if rec.get("error"):
                    errors.append(
                        {
                            "pmid": pmid,
                            "term": rec_term,
                            "error": rec["error"],
                            "stage": "request",
                        }
                    )

        # Download successful output.
        raw = client.files.download(file_id=job.output_file).read()
        out_path = OUTPUT_DIR / f"batch_output_{term.replace(' ', '_')}.jsonl"
        out_path.write_bytes(raw)

        # Parse each line of the JSONL output.
        for line in raw.decode().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            pmid, rec_term = rec["custom_id"].split("__", 1)
            try:
                # Extract structured output from the LLM response.
                content = rec["response"]["body"]["choices"][0]["message"]["content"]
                data = json.loads(content)
                results.append(
                    {
                        "pmid": pmid,
                        "term": rec_term,
                        "term_role": data["term_role"],
                        "confidence": data["confidence"],
                        "reasoning": data["reasoning"],
                    }
                )
            except (KeyError, IndexError, json.JSONDecodeError) as e:
                errors.append(
                    {"pmid": pmid, "term": rec_term, "error": str(e), "stage": "parsing"}
                )

    # Save term-role classifications.
    results_df = pd.DataFrame(results)
    results_df.to_csv(TERM_ROLES_CSV, index=False)

    if errors:
        pd.DataFrame(errors).to_csv(OUTPUT_DIR / "term_roles_errors.csv", index=False)

    print(f"  {len(results_df)} term-paper pairs parsed")
    print(f"  {len(errors)} errors")
    print(f"  term_role counts:\n{results_df['term_role'].value_counts()}")
    print(f"  confidence per role:\n{results_df.groupby('term_role')['confidence'].value_counts()}")

# =========================================================================
# STEP 3: Run meta-analyses -------------------------------------------------
# =========================================================================
# Three variants per term:
#   _orig     – all studies that Neurosynth associates with the term
#   _strict   – intersection of orig ∩ LLM high-confidence primary_condition
#   _extended – all LLM high-confidence primary_condition (superset of _strict)
# Skips internally if .nii.gz outputs already exist.
print("--- STEP 3: Run Neurosynth meta-analyses ---")
term_roles = pd.read_csv(TERM_ROLES_CSV)
terms = sorted(term_roles["term"].unique())

for t in terms:
    # Original Neurosynth studies for this term.
    orig_ids = ns_dataset.get_studies(features=t)
    # LLM-filtered: high-confidence primary_condition only.
    valid_ids = term_roles.loc[
        (term_roles["term"] == t)
        & (term_roles["term_role"] == "primary_condition")
        & (term_roles["confidence"] == "high"),
        "pmid",
    ].tolist()
    # Intersection: papers that both Neurosynth & LLM agree on.
    valid_ids_in_orig = [x for x in valid_ids if x in orig_ids]

    run_neurosynth(t, orig_ids, OUTPUT_DIR, suffix="_orig", dataset=ns_dataset)
    run_neurosynth(
        t, valid_ids_in_orig, OUTPUT_DIR, suffix="_strict", dataset=ns_dataset
    )
    run_neurosynth(
        t, valid_ids, OUTPUT_DIR, suffix="_extended", dataset=ns_dataset
    )
    print(
        f"  {t} — orig={len(orig_ids)}  strict={len(valid_ids_in_orig)}  "
        f"extended={len(valid_ids)}"
    )

# =========================================================================
# STEP 4: Project volume maps to fsaverage7 surface -------------------------
# =========================================================================
# Runs mri_vol2surf for all z-maps (association & uniformity) in parallel.
print("--- STEP 4: Project to fsaverage7 surface ---")
run_vol2surf_parallel(n_jobs=8)

# =========================================================================
# STEP 5: Parcellate surface maps to Desikan-Killiany atlas -----------------
# =========================================================================
# Reduces vertex-level .mgh files to region-level .npy arrays.
print("--- STEP 5: Parcellate to Desikan-Killiany atlas ---")
term_roles = pd.read_csv(TERM_ROLES_CSV)
terms = sorted(term_roles["term"].unique())

for suffix in SURF_SUFFIXES:
    for t in terms:
        print(f"  {WHICH_RUN} {suffix} {t} …")
        ma_path = (
            OUTPUT_DIR
            / f"pkg-neurosynth_r-6mm{suffix}"
            / t.replace(" ", "_")
        )
        reduced, _, _ = vertices_to_parcels(
            (
                nib.load(
                    ma_path / "lh.fsa7.association-test_z.mgh"
                ).get_fdata().squeeze(),
                nib.load(
                    ma_path / "rh.fsa7.association-test_z.mgh"
                ).get_fdata().squeeze(),
            ),
            (
                str(APARC_ANNOT_LH.resolve()),
                str(APARC_ANNOT_RH.resolve()),
            ),
            hemi="both",
        )
        np.save(
            ma_path / "lh.fsa7.association-test_z.aparc.npy", reduced[0]
        )
        np.save(
            ma_path / "rh.fsa7.association-test_z.aparc.npy", reduced[1]
        )
