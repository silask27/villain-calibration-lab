# Villain Calibration Lab v2

This is a v2 fork of the original villain-calibration-lab.

It keeps the existing storage format, predictor pipeline, and current CatBoost training flow compatible, while upgrading the **labeling workflow** so you can collect richer villain-policy data with minimal extra manual effort.

## What changed in v2

### 1. Action labels are now collected as distributions
Instead of only recording one broad categorical action, the main labeling scripts now ask for action percentages in **5% increments**.

Examples:

- open action: `check 35 / bet 65`
- facing bet: `fold 20 / call 65 / raise 15`
- facing raise: `fold 55 / call 40 / raise 5`

### 2. Backward compatibility is preserved
For every distribution label, v2 still derives and stores the legacy **top action**:

- `x` / `b` for open action
- `f` / `c` / `r` for facing bet / facing raise

The current model-training code still uses that derived top action exactly like the original lab, so the existing training pipeline continues to work.

### 3. Size collection stays simple
To keep manual entry light, v2 keeps sizing input essentially the same:

- you only enter a size when the **derived top action** is aggressive (`b` or `r`)
- all size normalization is still derived from the generated spot state

### 4. UI text is now villain-perspective
The CLI display is now phrased from the villain point of view:

- `villain` becomes `we`
- `hero` becomes `they`

Example:

- `hero check, villain bet 12.5` becomes `they check, we bet 12.5`

### 5. Scenario names are flipped only for UI readability
Scenario IDs stored in the DB are **unchanged**.

The CLI display only maps them into villain-perspective terms for readability.

## Main scripts

### Streamlit labeling UI
Always launch Streamlit through the project venv so saved sklearn artifacts are loaded with the matching package versions.

```bash
./scripts/run_streamlit_labeler.sh
```

Equivalent manual command:

```bash
.venv/bin/python -m compileall lab streamlit_labeler.py
.venv/bin/python -m streamlit run streamlit_labeler.py
```

The Streamlit UI has three targeted collection lanes:

- Hybrid blueprint batches for broad curriculum volume across the 11 blueprints.
- Active targeted queue for individual weak slices after eval cycles.
- Contrast batches for isolating one variable while holding the base spot steady.

Use Contrast batches separately from Hybrid blueprint batches. Contrast batches still use active queue logic to choose meaningful base spots, then show all variants from the same base spot in order before moving on. The default facing-bet size ladder is 50 base spots x 4 sizes = 200 labels with 3 candidates per base spot. The default facing-raise size ladder is 40 base spots x 4 raise sizes = 160 labels with 4 candidates per base spot, including normal raises at 2x, 3.5x, and 6x plus one all-in stack-depth variant sampled between 4x and 8x. All-in facing raises only allow fold or call labels. The default open-action villain comparison is 30 base spots x 7 villains = 210 labels with 3 candidates per base spot. The default facing-bet villain comparison is 20 base spots x 7 villains = 140 labels with 3 candidates per base spot.

### Fast continuous labeling
```bash
python3 scripts/run_cli_quiz.py
```

### Label existing queued spots
```bash
python3 scripts/label_existing_spots.py
```

### Uncertainty-driven active labeling
```bash
python3 scripts/run_active_label_quiz.py --count 25 --pool-size 800
```

### Fresh human-vs-model evaluation
```bash
python3 scripts/run_model_eval_quiz.py --count 15
```

### Dataset export
```bash
python3 scripts/export_dataset.py
```

### Optional one-time backfill for legacy labels
This writes explicit one-hot action distributions into existing `label_json` payloads so older labels look like v2 labels when exported.

```bash
python3 scripts/backfill_action_distributions.py
```

## Current training workflow

The current model refresh path is unchanged:

```bash
python3 scripts/backfill_predictors.py --all
python3 scripts/train_models.py
python3 scripts/evaluate_models_oof.py
python3 scripts/analyze_model_eval.py
python3 scripts/run_model_eval_quiz.py --count 15
```

## Important note about model training

v2 is primarily a **data-collection upgrade**.

Right now:
- the richer distribution labels are stored
- exports include them
- active/eval CSVs include user-vs-model probability discrepancy fields
- the training pipeline still fits the existing hard-label models off the derived top action

That means v2 already improves:
- data quality
- disagreement tracking
- future active-learning analysis
- future soft-label model upgrades

without breaking the current workflow.


## v2 labeling changes

- action labels are entered as 5%-increment distributions
- size entry stays the same and is only prompted when the derived top action is aggressive
- scenario names are flipped for UI only into villain-facing terms
- hero/villain wording in the CLI is flipped to they/we for readability
- stored scenario IDs and all saved model/training fields remain unchanged
