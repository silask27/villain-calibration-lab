# V2 Models Patch — Installation and Usage

This patch is **add-only**. It does **not** replace the V1 training/inference stack.

## Files to copy into your current project

Copy these `lab/` files into your project's `lab/` folder:
- `lab/model_features_v2.py`
- `lab/trainer_v2.py`
- `lab/model_inference_v2.py`

Copy these `scripts/` files into your project's `scripts/` folder:
- `scripts/train_models_v2.py`
- `scripts/evaluate_models_oof_v2.py`
- `scripts/analyze_model_eval_v2.py`
- `scripts/run_model_eval_quiz_v2.py`
- `scripts/predict_spot_v2.py`

Copy this file into the project root:
- `INSTRUCTIONS_V2_MODELS.md`

## What V2 does

### Action models
V2 action models:
- train **only** on rows where `labeling_mode = distribution`
- use **soft probability targets**
- use **decisiveness weighting** based on top-gap
- center the feature design around:
  - villain_type
  - hand_subgroup
  - hand_equity
  - previous_action_summary
  - opponent_perceived_strength
  - scenario
- add villain-centered interaction features
- keep the same node-based structure as V1

### Size models
V2 size predictions intentionally continue to reuse the V1 size artifacts and full historical size data path.

## Train V2

Run from the project root:

```bash
source .venv/bin/activate
python3 scripts/train_models_v2.py
```

Artifacts will be saved into:

```text
data/trained_models_v2/
```

## Evaluate V2 with honest OOF

```bash
python3 scripts/evaluate_models_oof_v2.py
python3 scripts/analyze_model_eval_v2.py
```

OOF predictions will be written to:

```text
data/model_eval_predictions_v2.csv
```

## Human review vs V2

```bash
python3 scripts/run_model_eval_quiz_v2.py --count 15
```

## Quick one-spot prediction check

```bash
python3 scripts/predict_spot_v2.py
```

## Important expectations

- V2 is experimental and should be compared **against V1**, not assumed better immediately.
- With only the current distribution-labeled rows, V2 may still be noisy in some slices.
- The real comparison becomes more meaningful after several more 150-label batches.

## Recommended comparison workflow

After each new batch:

```bash
python3 scripts/train_models.py
python3 scripts/evaluate_models_oof.py
python3 scripts/analyze_model_eval.py

python3 scripts/train_models_v2.py
python3 scripts/evaluate_models_oof_v2.py
python3 scripts/analyze_model_eval_v2.py

python3 scripts/run_model_eval_quiz.py --count 15
python3 scripts/run_model_eval_quiz_v2.py --count 15
```

Then compare:
- open_action
- facing_bet
- facing_raise
- villain-specific behavior (especially Steve / Erik / Mike / Alex)
- soft probability alignment with your human responses
