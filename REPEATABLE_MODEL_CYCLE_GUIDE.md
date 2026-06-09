# Repeatable Model Cycle: collect → train → evaluate → test → compare

This guide is the clean repeatable loop for your calibration lab.

## Core idea
Use **two sets** each cycle:

- **Training set**: goes into `calibration.db`
- **Frozen benchmark set**: does **not** go into `calibration.db` until you intentionally retire it

Recommended cycle split:
- **~80% of your manual effort** on training labels
- **~20% of your manual effort** on frozen benchmark labels

Do **not** use a random train/test split inside the training scripts as your main evaluation method. The project already has **OOF evaluation** for that. Instead:
- use **OOF** for within-version overall evaluation
- use the **frozen benchmark set** for apples-to-apples v1 vs v2 vs v3 comparison on the same spots

---

## New files to add
Copy these scripts into your existing project's `scripts/` folder:

- `generate_benchmark_set.py`
- `run_benchmark_quiz_all_versions.py`
- `compare_oof_versions.py`
- `analyze_benchmark_run.py`

You can also keep this guide file in your project root if you want.

---

## One full repeatable cycle

Assume your cycle id is:

```bash
export CYCLE_ID=cycle_20260414_a
```

### Step 0 — optional sanity check
Use this once if you have changed code recently.

```bash
python3 scripts/smoke_test.py
python3 scripts/smoke_test_v3.py
```

---

## Step 1 — create the frozen benchmark set
Do this **before** collecting the cycle's training labels.

Current best default:
- benchmark count: 10–20 spots
- use the common supported nodes across v1/v2/v3

```bash
python3 scripts/generate_benchmark_set.py --cycle-id "$CYCLE_ID" --count 15
```

What this does:
- generates a fresh fixed benchmark spot set
- saves it under `data/benchmark_sets/`
- keeps it out of `calibration.db`

Use this set later for the manual cross-version test.

---

## Step 2 — collect training labels
Use your shared data-collection flow for the training set.

### Best default: active labeling
```bash
python3 scripts/run_active_label_quiz.py --count 25 --pool-size 800
```

### Fast continuous labeling
```bash
python3 scripts/run_cli_quiz.py
```

### If you already queued spots
```bash
python3 scripts/label_existing_spots.py
```

### Good practice
- Spend most of your labeling time here
- Prioritize the slices that were weak in the previous cycle
- Keep benchmark labels separate from training labels

---

## Step 3 — train all three versions

### v1
```bash
python3 -u scripts/train_models.py
```

### v2
```bash
python3 -u scripts/train_models_v2.py
```

### v3
```bash
python3 -u scripts/train_models_v3.py
```

---

## Step 4 — run overall OOF evaluation for each version
These are your **overall** statistical checks.

### v1
```bash
python3 scripts/evaluate_models_oof.py
python3 scripts/analyze_model_eval.py
```

### v2
```bash
python3 scripts/evaluate_models_oof_v2.py
python3 scripts/analyze_model_eval_v2.py
```

### v3
```bash
python3 scripts/evaluate_models_oof_v3.py
python3 scripts/analyze_model_eval_v3.py
```

---

## Step 5 — compare OOF outputs across versions
This is useful for tracking all three together, but remember:
- OOF is best for **within-version** tracking over time
- the label sets differ across versions, so this is **not** the main apples-to-apples comparison

```bash
python3 scripts/compare_oof_versions.py --output-prefix "$CYCLE_ID"
```

Outputs go under:
- `data/version_comparisons/`

Use this for:
- quick side-by-side overview
- checking whether a new version is directionally improving
- spotting node-level strengths/weaknesses

---

## Step 6 — run the frozen benchmark quiz once and score all versions together
This is the **main apples-to-apples cross-version comparison**.

```bash
python3 scripts/run_benchmark_quiz_all_versions.py --benchmark-file "data/benchmark_sets/${CYCLE_ID}.jsonl"
```

Optional:
```bash
python3 scripts/run_benchmark_quiz_all_versions.py --benchmark-file "data/benchmark_sets/${CYCLE_ID}.jsonl" --reveal-after-each
```

What this does:
- loads the fixed benchmark set
- prompts you **once** per spot
- scores **v1, v2, and v3** on the same exact manual answers
- writes both wide and long CSV outputs under `data/benchmark_runs/`

This is your true manual benchmark / test-set step.

---

## Step 7 — analyze benchmark results and choose next targets

```bash
python3 scripts/analyze_benchmark_run.py
```

Optional explicit input:
```bash
python3 scripts/analyze_benchmark_run.py --long-csv data/benchmark_runs/<your_long_file>.csv --top-n 10
```

Outputs go under:
- `data/benchmark_analysis/`

This step tells you:
- which version matched your manual distributions best
- which version matched your top actions best
- which version matched selected/final actions best
- which node × villain slices had the biggest human-vs-model deltas
- which slices had the biggest disagreement across versions
- which node × villain slices still have the lowest distribution-label coverage
- which individual spots should be revisited or emphasized next cycle

This closes the loop:

**compare → choose next data targets**

---

# What to look at each cycle

## A. Training progress
Look at:
- total distribution rows
- rows by node
- rows by villain
- especially `facing_raise` coverage

## B. Overall model quality
Look at OOF:
- top-action accuracy
- soft Brier / MAE where available
- node-level summaries
- villain-level summaries

## C. Apples-to-apples version comparison
Look at benchmark results:
- average probability absolute error
- soft Brier
- top-action match
- selected-action match
- size error when relevant

## D. Next-cycle targets
Prioritize:
1. **node × villain slices with highest benchmark error**
2. **node × villain slices with highest version disagreement**
3. **node × villain slices with lowest distribution-label coverage**
4. **individual spots with the biggest human-vs-model delta**

---

# Simple recommended cadence

## Small cycle
- 20 training labels
- 5 benchmark labels

## Standard cycle
- 40 training labels
- 10 benchmark labels

## Strong cycle
- 80 training labels
- 20 benchmark labels

---

# Important rules

## Keep benchmark sets frozen
Do not add benchmark answers into `calibration.db` until you intentionally retire that benchmark set.

## Use benchmark results for cross-version decisions
This is the cleanest way to compare v1 vs v2 vs v3.

## Use OOF for within-version health checks
OOF is best for checking whether a version is improving across cycles.

## Keep cycle IDs
Use one cycle id for all outputs so you can track history cleanly.

---

# Minimal command checklist

```bash
export CYCLE_ID=cycle_20260414_a

python3 scripts/generate_benchmark_set.py --cycle-id "$CYCLE_ID" --count 15
python3 scripts/run_active_label_quiz.py --count 25 --pool-size 800

python3 -u scripts/train_models.py
python3 -u scripts/train_models_v2.py
python3 -u scripts/train_models_v3.py

python3 scripts/evaluate_models_oof.py
python3 scripts/analyze_model_eval.py
python3 scripts/evaluate_models_oof_v2.py
python3 scripts/analyze_model_eval_v2.py
python3 scripts/evaluate_models_oof_v3.py
python3 scripts/analyze_model_eval_v3.py

python3 scripts/compare_oof_versions.py --output-prefix "$CYCLE_ID"

python3 scripts/run_benchmark_quiz_all_versions.py --benchmark-file "data/benchmark_sets/${CYCLE_ID}.jsonl"
python3 scripts/analyze_benchmark_run.py
```

That is the full repeatable cycle.
