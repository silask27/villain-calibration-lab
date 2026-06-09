# Model Version Summary

This document summarizes the model families currently present in this repo, based on the actual code and saved training summaries in `data/trained_models*`.

It covers:
- action models: `v1`, `v2`, `v3`, `v4`, `v5`
- the shared production-ish size-model stack
- the experimental size-model stack

The goal of this repo is not to keep only one model generation. Multiple versions are intentionally preserved so you can compare modeling choices, identify strengths/weaknesses, and promote the best final downstream behavior later.

---

## 1. Shared problem framing

### Action prediction nodes
The action stack is hierarchical and node-specific. Across versions, the main action spots are:
- `open_action`
  - predict `x` vs `b`
- `facing_bet`
  - stage 1: fold vs continue
  - stage 2: call vs raise conditional on continuing
- `facing_raise`
  - stage 1: fold vs continue
  - stage 2: call vs reraise conditional on continuing

That means every action family ultimately maps to five learned models:
- open action
- facing bet stage 1
- facing bet stage 2
- facing raise stage 1
- facing raise stage 2

### Shared data source
All action models train from the SQLite calibration dataset in `data/calibration.db`, using the latest label per spot.

The labels can be either:
- **hard labels**: one chosen action
- **distribution labels**: a full manual action distribution plus a derived top action

### Shared inference structure
Across versions, post-processing still follows the same poker logic:
- open node predicts `x` / `b`
- facing nodes first estimate whether villain continues
- conditional raise/reraise probabilities are then combined into final `f/c/r` probabilities

### Important size-model fact
The main size models live in the original `v1` stack and are still reused by later action-model versions at inference time.

That means:
- `v1` action models use the shared size stack directly
- `v2` action models reuse the same shared size stack
- `v3` action models reuse the same shared size stack
- `v4` action models also reuse the same shared size stack

So the action-model experiment surface is broader than the size-model experiment surface.

### V5 downstream selection policy note
V5 still blends raw action probabilities from the prior expert versions. The current downstream selection policy now defaults to **deterministic top-action selection** rather than weighted random sampling. The raw probabilities are preserved for scoring, analysis, and debrief context, while the final selected action is the highest-probability action. V5 also exposes close-spot metadata:
- `pred_second_action`
- `pred_second_action_probability`
- `pred_top_action_margin`
- `selection_confidence_band` (`clear`, `lean`, or `mixed`)

This is an inference/runtime policy change only. It does not retrain models, change training data, or change the legacy `hand_subgroup` feature taxonomy.

---

## 2. Shared predictor families

### V1/base flattened predictor set
The original action stack uses the flattened predictor set from `lab/features.py`.

Core predictors used by `lab/trainer.py` include:
- `villain_type`
- `scenario_id`
- `street`
- `open_action_type` (open node only)
- `current_aggressor`
- `previous_street_villain_last_action`
- `villain_is_ip`
- `pot_size`
- `effective_stack_size`
- `spr`
- `facing_size_raw`
- `facing_size_pct_pot`
- `facing_size_pct_stack`
- `hand_equity`
- `hand_subgroup`
- `previous_action_summary`
- `hero_prev_street_last_action_type`
- `hero_prev_street_last_aggressive_size_pct_pot`
- `hero_prev_street_total_investment_pct_pot`
- `hero_prev_street_called_raise`
- `previous_street_ended_aggressive`
- `opponent_perceived_strength`
- `board_high_card_bucket`
- board texture flags such as paired / rainbow / monotone / two-tone / completed-draw flags / connectedness
- `vulnerability_score`

This is the widest and most explicit hand-state/context feature set in the project.

### V3-derived predictor layer
`lab/features_v3.py` is a redesigned feature-derivation layer that compresses and re-organizes context into more modeling-friendly buckets/interactions.

It adds or emphasizes:
- equity buckets
- opponent perceived strength buckets
- compact board-type encodings
- draw-missed indicator on river
- flop/turn-only and river-only support features
- villain-specific interaction features such as `vx_*`

### V4 action feature set
`lab/model_features_v4.py` is a narrower, trimmed action-feature layout built on top of V3-derived features.

It keeps the strong signal groups and villain-specific interaction buckets, but drops some of the broader support context used in V3.

In practice:
- `v2` action models use **V4 features**
- `v3` action models use **V4 features**
- `v4` action models also use **V4 features**

So a big part of the later experimentation is not just target strategy, but also the move from the broad V1 feature space to the tighter V4 action feature space.

---

## 3. V1 action models

### Files
- training: `lab/trainer.py`
- inference: `lab/model_inference.py`
- train script: `scripts/train_models.py`
- OOF eval: `scripts/evaluate_models_oof.py`

### Modeling type
V1 uses **hierarchical binary CatBoost classifiers**.

Specifically:
- `CatBoostClassifier`
- `loss_function="Logloss"`
- `eval_metric="Logloss"`
- `auto_class_weights="Balanced"`

Each node/stage is trained as a binary classification problem.

### Training data
V1 trains on **all labeled rows**, using the stored hard action target (`label.action`).

Current saved summary (`data/trained_models/training_summary.json`):
- total labeled rows: **1807**
- node counts:
  - `open_action`: **757**
  - `facing_bet`: **582**
  - `facing_raise`: **468**

### Current class breakdown from saved summary
- `open_action`: `x=483`, `b=274`
- `facing_bet` stage 1: `continue=405`, `f=177`
- `facing_bet` stage 2: `c=298`, `r=107`
- `facing_raise` stage 1: `continue=235`, `f=233`
- `facing_raise` stage 2: `c=194`, `r=41`

### Inference behavior
V1 is **deterministic argmax / threshold-like** at action selection time.

Examples:
- `open_action`: choose `b` if `p_b >= p_x`, else `x`
- facing nodes: compute `p_f`, `p_c`, `p_r`, then choose the max-probability action

### Strengths
- uses the largest amount of available action data
- clean, interpretable hierarchical structure
- CatBoost handles mixed numeric/categorical features naturally
- deterministic behavior is stable and benchmark-friendly
- strong baseline for top-action accuracy and practical deployment consistency

### Weaknesses
- ignores the richer distribution labels during training; everything becomes a hard top action
- can be too sharp / too deterministic in mixed-strategy spots
- may underrepresent human uncertainty and villain mix frequencies
- broad feature set can sometimes encourage extra complexity rather than tighter generalization

### Current stored evaluation snapshot
From `data/benchmark_analysis/cycle_3__manual_compare__20260419T153344Z_long_overall.csv`:
- average probability absolute error: **0.1258**
- soft Brier: **0.0378**
- top-action accuracy: **0.88**
- selected-action accuracy: **0.88**

On the latest stored frozen benchmark in this repo, **V1 is currently the strongest overall version**.

---

## 4. V2 action models

### Files
- training: `lab/trainer_v2.py`
- inference: `lab/model_inference_v2.py`
- train script: `scripts/train_models_v2.py`
- OOF eval: `scripts/evaluate_models_oof_v2.py`

### Modeling type
V2 is a **hierarchical binary CatBoost classifier stack**, structurally similar to V1.

It still trains five binary action models.

### Key difference vs V1
V2 does **not** change the training target into soft probabilities.

Instead, V2 changes two main things:
1. it moves action training onto the **V4 action feature set**
2. it changes inference-time action selection to **weighted random sampling from predicted probabilities** rather than pure argmax

### Training data
V2 trains on **all labeled rows**.

Current saved summary (`data/trained_models_v2/training_summary_v2.json`):
- all labeled rows: **1807**
- distribution rows present in dataset: **628**
- hard rows present in dataset: **1179**

But training still uses the stored **top action** as the target.

Even when a row was distribution-labeled, the model target remains `label.action`, not the full distribution.

### Predictor variables
V2 uses:
- `derive_predictors_v3(...)`
- then `build_v4_feature_dict(...)`
- then node-specific V4 feature subsets

So V2 effectively tests:
- same overall hierarchical hard-label strategy as V1
- but with the tighter later-generation feature design

### Inference behavior
V2 samples from normalized predicted probabilities using a spot-seeded RNG.

That means:
- same spot -> repeatable selection for the same salt/spot id
- but the selected action can differ from the top action in mixed spots

### Size behavior
V2 reuses the shared V1 size stack via `lab/model_inference.py`.

### Strengths
- isolates the effect of the later feature design without fully changing the training target
- can produce more mixed-strategy behavior than V1 because selection is sampled, not argmax-only
- still benefits from all labeled rows, not only distribution rows
- lower implementation risk than a full soft-label redesign

### Weaknesses
- still throws away the full distribution target during action training
- sampled final action can hurt benchmark-style selected-action accuracy even when raw probabilities are reasonable
- hybrid identity can make it harder to interpret: newer features, older hard-label objective

### Current stored evaluation snapshot
Latest OOF comparison (`data/version_comparisons/cycle_3_overall.csv`):
- top-action accuracy on distribution-labeled OOF rows: **0.7357**
- soft Brier: **0.0657**

Latest frozen benchmark (`data/benchmark_analysis/cycle_3__manual_compare__20260419T153344Z_long_overall.csv`):
- average probability absolute error: **0.1345**
- soft Brier: **0.0464**
- top-action accuracy: **0.85**
- selected-action accuracy: **0.74**

So V2 looks competitive, but it is currently behind V1 on the latest stored benchmark.

---

## 5. V3 action models

### Files
- training: `lab/trainer_v3.py`
- inference: `lab/model_inference_v3.py`
- train script: `scripts/train_models_v3.py`
- OOF eval: `scripts/evaluate_models_oof_v3.py`

### Modeling type
V3 is the first major **soft-probability action model family**.

It uses **CatBoost regressors** to learn probabilities directly rather than hard action classes.

Specifically:
- `CatBoostRegressor`
- `loss_function="RMSE"`
- one regressor per hierarchical stage/target

Targets learned include:
- `p_b` for open action
- `p_continue`
- `p_raise_given_continue`
- `p_reraise_given_continue`

### Training data strategy
V3 uses **all labels**, but not all in the same way.

#### Distribution labels
If a row is distribution-labeled:
- the model trains on the actual entered action distribution
- these rows receive a higher base weight (`1.35`)

#### Hard labels
If a row is only hard-labeled:
- the one-hot action is **softened** using a hierarchical prior book built from distribution-labeled rows
- the prior search progressively backs off across keys such as:
  - node + villain + street + scenario + action
  - node + villain + street + action
  - node + villain + action
  - node + street + action
  - node + action
- hard rows receive a lower base weight (`0.90`)

V3 also adds:
- target-gap weighting (more decisive target distributions get a bonus)
- prior-support bonus for softened hard rows

### Stage-2 training rule
For raise-given-continue models, V3 only keeps rows that actually contain enough continue mass:
- distribution rows with continue mass >= 0.05
- hard rows where the chosen action was `c` or `r`

### Predictor variables
V3 trains on the **V4 action feature set**, not the wider original V1 feature set.

### Inference behavior
V3 predicts normalized action probabilities and then performs **weighted sampling from raw probabilities**.

Important accuracy note from the current code:
- `use_temperature` is still present in the function signature for compatibility
- but in the current code it is explicitly ignored
- current V3 selection is just **raw weighted sampling**, not temperature-adjusted sampling

So older notes about deterministic override thresholds / villain-aware temperatures are stale relative to the current code.

### Size behavior
V3 reuses the shared V1 size stack during inference.

### Current saved training snapshot
From `data/trained_models_v3/training_summary_v3.json`:
- action rows, all labels: **1807**
- distribution rows: **628**
- hard rows: **1179**

### Strengths
- first version that truly learns from the richer distribution labels
- keeps full dataset coverage by softly incorporating hard-label rows instead of discarding them
- CatBoost still handles mixed categorical/numeric action features well
- probability targets are more aligned with the real downstream need: villain action distributions
- often a stronger candidate when you care about probability quality, not only top-action classification

### Weaknesses
- more complex target construction means more moving parts and more assumptions
- prior-softening can help, but it can also bias hard-label rows toward historical averages
- sampled action selection can reduce selected-action benchmark scores even if raw probabilities improve
- later documentation in the repo does not always match the current code, so V3 needs especially careful interpretation

### Current stored evaluation snapshot
Latest OOF comparison (`data/version_comparisons/cycle_3_overall.csv`):
- top-action accuracy on distribution-labeled OOF rows: **0.7611**
- soft Brier: **0.0628**

This is the best OOF top-action accuracy among the compared versions in the stored `cycle_3` OOF summary.

Latest frozen benchmark (`data/benchmark_analysis/cycle_3__manual_compare__20260419T153344Z_long_overall.csv`):
- average probability absolute error: **0.1529**
- soft Brier: **0.0424**
- top-action accuracy: **0.86**
- selected-action accuracy: **0.72**

So V3 currently looks strongest in the stored OOF comparison, but **not** strongest on the latest stored frozen benchmark.

---

## 6. V4 action models

### Files
- training: `lab/trainer_v4.py`
- inference: `lab/model_inference_v4.py`
- train script: `scripts/train_models_v4.py`
- OOF eval: `scripts/evaluate_models_oof_v4.py`

### Modeling type
V4 is a softer-probability family like V3, but with a different algorithmic choice.

It uses:
- `GradientBoostingRegressor`
- `loss="huber"`
- one-hot / dummy encoded features rather than CatBoost categorical handling

So V4 mainly tests whether a **simpler regressor + narrower feature stack + distribution-only training** can outperform the more elaborate V3 design.

### Training data strategy
V4 trains on **distribution-labeled rows only**.

It loads rows from V3-prepared data, but filters to distribution-only examples.

Current saved summary (`data/trained_models_v4/training_summary_v4.json`):
- total action rows: **628**
- node counts:
  - `open_action`: **249**
  - `facing_bet`: **192**
  - `facing_raise`: **187**

It also reuses the V3 sample weights for those distribution rows.

### Predictor variables
V4 uses the **same V4 feature family** as V2/V3.

The difference is not a brand-new feature layer; the difference is mainly:
- distribution-only targets
- gradient boosting regressor instead of CatBoost
- explicit one-hot design-matrix encoding

### Inference behavior
The current code performs **weighted sampling from normalized raw probabilities**.

Important note:
- some saved notes in the repo describe V4 as deterministic downstream selection
- the current `lab/model_inference_v4.py` code actually samples from the probability vector

So the source of truth here is the code: V4 is currently sampled, not argmax-only.

### Size behavior
V4 also reuses the shared V1 size stack during inference.

### Strengths
- cleanest test of pure distribution-only action supervision
- simpler training pipeline than V3
- avoids prior-softening assumptions because hard-label rows are excluded
- narrower feature/input design can sometimes improve generalization by trimming support noise

### Weaknesses
- much smaller dataset than V1/V2/V3
- dummy encoding can be less elegant than CatBoost for high-cardinality categorical interactions
- throws away hard-label rows entirely, which may be too expensive at current dataset size
- current stored benchmark and OOF results suggest it is not yet the leading version

### Current stored evaluation snapshot
Latest OOF comparison (`data/version_comparisons/cycle_3_overall.csv`):
- top-action accuracy on distribution-labeled OOF rows: **0.7293**
- soft Brier: **0.0752**

Latest frozen benchmark (`data/benchmark_analysis/cycle_3__manual_compare__20260419T153344Z_long_overall.csv`):
- average probability absolute error: **0.1674**
- soft Brier: **0.0564**
- top-action accuracy: **0.84**
- selected-action accuracy: **0.63**

On the current stored evidence, V4 appears to be a useful experiment, but not the front-runner.

---

## 7. Shared size-model stack (default size models)

### Files
- training: `lab/trainer.py`
- inference: `lab/model_inference.py`
- feature builder: `lab/size_model_features.py`
- train script: `scripts/train_models.py`
- OOF eval: `scripts/evaluate_size_models_oof.py`

### What the stack predicts
There are three separate size regressors:
- `open_bet_size_model`
  - target: `size_pct_pot`
- `raise_vs_bet_size_model`
  - target: `raise_multiple_vs_facing`
- `reraise_vs_raise_size_model`
  - target: `reraise_multiple_vs_facing`

### Modeling type
These are **CatBoost regressors** trained with:
- `loss_function="MAE"`
- `eval_metric="MAE"`
- explicit feature weights

### Training data
The shared size stack uses all labeled rows that have the required aggressive action and size target available.

Current saved summary (`data/trained_models/training_summary.json`):
- open-bet size rows: **274**
- raise-vs-bet size rows: **107**
- reraise-vs-raise size rows: **41**

### Predictor variables
The size feature layer is distinct from the action feature layer.

Important variables include:
- `villain_type`
- `hand_equity` and equity bucket
- `hand_subgroup`
- `scenario_id`
- `street`
- `spr` and SPR bucket
- `vulnerability_score` and vulnerability bucket
- `villain_is_ip`
- villain interaction buckets like `vx_hand_equity_bucket`, `vx_hand_subgroup`, `vx_scenario_id`, `vx_street`, `vx_spr_bucket`, `vx_vulnerability_bucket`
- open-bet models additionally get pot-size and compact board-type features
- raise/reraise models additionally get facing-size features

### Feature weighting philosophy
`lab/size_model_features.py` assigns heavier weights to:
- villain type
- primary bucket features
- interaction features

That reflects a design choice that sizing should remain strongly villain-specific.

### Inference post-processing
Predicted sizes are clipped to reasonable ranges:
- open bet pct pot: clipped to `[0.25, 2.00]`
- raise multiple: clipped to `[2.00, 7.00]`
- reraise multiple: clipped to `[2.00, 8.00]`

### Strengths
- cleanly separated from action prediction
- preserves villain-specific sizing identity via weighted interaction features
- reused consistently across all action-model families, which makes action-version comparisons cleaner

### Weaknesses
- size sample sizes are still relatively small, especially for reraises
- later action versions have more experimentation than the size stack, so action improvements may outpace size improvements
- because all action families reuse this same stack, later action experiments are not isolating size-model effects

### Current stored size-eval snapshot
From `data/size_model_eval/cycle_3_overall.csv`:
- `open_bet_size_model`: MAE **0.1509**, median AE **0.1143**
- `raise_vs_bet_size_model`: MAE **0.8075**, median AE **0.4996**
- `reraise_vs_raise_size_model`: MAE **0.7442**, median AE **0.4953**

The open-bet size model looks materially healthier than the raise/reraise size models, which is consistent with the larger sample size.

---

## 8. Experimental size-model stack

### Files
- training: `lab/size_trainer_experimental.py`
- train script: `scripts/train_size_models_experimental.py`
- eval script: `scripts/evaluate_size_models_oof_experimental.py`

### Modeling type
The experimental size stack uses:
- `GradientBoostingRegressor`
- `loss="huber"`

This is a separate experimental alternative to the default CatBoost size stack.

### Training data and targets
It uses the same three size targets:
- open bet size pct pot
- raise multiple vs facing bet
- reraise multiple vs facing raise

Current saved training summary (`data/trained_models_size_experimental/training_summary_size_experimental.json`):
- open-bet rows: **224**
- raise-vs-bet rows: **102**
- reraise-vs-raise rows: **37**

### Predictor variables
It still uses `lab/size_model_features.py`, so the feature concepts are similar to the default size stack.

### Deployment status
This stack is **not** the default size stack used by the action inference code paths.

The main action inference files (`v1`, `v2`, `v3`, `v4`) all route size prediction back through the shared default size models in `lab/model_inference.py`.

So the experimental size models are present for comparison / research, but not wired into the standard action-model inference path.

### Strengths
- useful clean experiment against the CatBoost size baseline
- huber loss may be more robust to noisy or extreme sizing examples

### Weaknesses
- not the deployed default path
- smaller training counts than the main size artifacts saved later
- this repo snapshot does not include the same kind of stored summarized comparison outputs for the experimental stack that it has for the main size stack

---

## 9. Practical interpretation of the current repo state

### If you care most about benchmarked downstream stability right now
The latest stored frozen benchmark says **V1 is still the strongest current overall candidate**.

### If you care most about learning true mixed distributions
**V3** is the most important experiment in the repo because it is the strongest serious attempt to learn action probabilities from richer supervision while still using the full dataset.

### If you want a simpler pure-distribution experiment
**V4** is the cleaner ablation of:
- distribution-only rows
- narrower feature set
- simpler regression algorithm

### If you want to isolate feature-set changes without changing training targets too much
**V2** is a useful bridge version.

### If you want the cleanest current interpretation of size modeling
Use the shared default size stack as the main reference, and treat the experimental size models as research-only until they clearly outperform the default stack on stored evaluation.

---

## 10. Bottom line by family

### V1
Best current benchmarked baseline. Hard-label, deterministic, practical.

### V2
Hard-label bridge model using later features and sampled action selection.

### V3
Most ambitious soft-label action model. Best current OOF snapshot, but not yet the best frozen-benchmark winner.

### V4
Cleaner/smaller distribution-only soft-regression experiment. Useful, but currently behind.

### Shared default size models
Still the main size stack used everywhere. Open-bet model currently looks better than raise/reraise size models.

### Experimental size models
Interesting alternative research path, but not the current default inference path.
