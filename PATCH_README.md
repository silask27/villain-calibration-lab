# VCL Blueprint Targeted Scenarios Patch v6

This patch finishes the blueprint-targeted scenario fixes requested after v4.

## Files to replace

Copy these files into your project root, replacing the existing versions:

```text
streamlit_labeler.py
lab/generator.py
lab/blueprint_queue.py
```

Then run:

```bash
python -m compileall lab streamlit_labeler.py
streamlit run streamlit_labeler.py
```

## What changed in v6

### 1. Blueprint 3 now uses stricter nut-changing river draw logic

Blueprint 3 no longer treats noisy river cards as generic draw-completion spots.

A river is marked as a clean `complete` only when it newly creates an obvious nut-changing major draw class:

- **Flush completion:** the turn had exactly a two-flush draw, and the river creates a clean 3-flush board.
  - Example: `Ah 8h 3s 5d Th`
- **Straight completion:** the turn did not already allow straights, no flush was already available, and the river newly creates possible nut straights.
  - Example: `Qh Js 6d 5d 9c`

The classifier rejects noisy cases such as:

- paired boards where boats/quads muddy the nut class;
- boards where a flush was already available before the river;
- straight arrivals that happen on top of an already-available/completing flush texture;
- river cards that do not clearly create or miss a major draw.

Blueprint 3 metadata now includes both:

```text
actual_draw_outcome
actual_nut_changing_draw_outcome
```

Blueprint 3 enforces `actual_nut_changing_draw_outcome` for the 50/50 complete/miss split.

### 2. Blueprint 4 now requires pure draws only

Blueprint 4 now rejects `Pair + Draw` hands.

Allowed actual subgroups are only:

```text
Gutshot
Straight Draw
Flush Draw
Combo Draw
```

This fixes spots where a hand was strategically more like SDV/Value plus draw but got collapsed into the high-level `Draw` bucket.

### 3. The Fold 100% Streamlit display error is fixed

The frontend `RangeError: min (0) is equal/bigger than max (0)` came from rendering a `select_slider` with only one possible value after presets like:

```text
100 / 0 / 0
```

The three-action distribution UI now detects that locked state and displays the forced second-action value instead of rendering a degenerate slider.

### 4. v4 fixes are still included

This patch also preserves the earlier v4 fixes:

- blueprint effective stacks randomized from 30bb to 400bb;
- final villain hand and board selected before prior/current action line generation;
- optional forced `villain_hand` and `board` overrides in `generate_spot()`;
- more realistic weighted bet/raise sizing instead of flat-uniform huge sizes;
- active queue Streamlit parameters wired correctly;
- all seven original blueprint definitions preserved.

## Validation performed

I ran:

```bash
python -m compileall lab streamlit_labeler.py
```

I also smoke-tested all seven blueprints and verified:

- all generated stacks stayed between 30bb and 400bb;
- Blueprint 1 stayed balanced across Air / SDV / Draw / Value / Nutted Value and produced zero hero-current-aggressor spots;
- Blueprint 2 stayed flop/turn facing-bet only with equity > .80 and correct small/big size bands;
- Blueprint 3 produced a 50/50 split of clean nut-changing `complete` and `miss` river outcomes;
- Blueprint 4 produced only pure draw subgroups and rejected `Pair + Draw`;
- Blueprint 5 stayed river facing-bet only and excluded villain-current-aggressor spots;
- Blueprint 6 stayed facing-raise only, excluded Air, and kept raise multipliers inside 2.2x–12x;
- Blueprint 7 stayed balanced across buckets, facing-bet only, and excluded villain-current-aggressor spots.
