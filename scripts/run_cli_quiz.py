# File: scripts/run_cli_quiz.py
# Purpose: Fast continuous terminal quiz loop for collecting villain-action
# training data using 5%-increment action distributions.
#
# Workflow:
# 1. generate one random coherent villain-decision spot
# 2. derive and store predictor variables
# 3. display the spot in villain-perspective UI text
# 4. collect action percentages in 5% increments
# 5. derive the legacy top action from the percentages
# 6. if the derived top action is aggressive (b / r), collect a size
# 7. save the label automatically to SQLite
# 8. immediately move to the next generated spot

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab.db import CalibrationDB
from lab.features import derive_predictors
from lab.generator import CalibrationSpotGenerator
from lab.labeling import format_distribution_for_cli, prompt_action_distribution, prompt_size_if_needed
from lab.repository import CalibrationRepository
from lab.schemas import new_action_label_from_distribution
from lab.ui import format_spot_for_cli


def print_session_header(repo: CalibrationRepository) -> None:
    print("=" * 72)
    print("Villain Calibration Lab v2")
    print("=" * 72)
    print(f"DB schema version: {repo.db.get_schema_version()}")
    print(f"Total spots:        {repo.count_spots()}")
    print(f"Labeled spots:      {repo.count_labeled_spots()}")
    print(f"Total labels:       {repo.count_labels()}")
    print("=" * 72)
    print("Enter q at the distribution prompt to quit.")
    print()


def run_quiz_loop() -> None:
    db = CalibrationDB()
    repo = CalibrationRepository(db=db)
    generator = CalibrationSpotGenerator()

    print_session_header(repo)

    index = 0

    try:
        while True:
            index += 1
            spot = generator.generate_spot()
            predictors = derive_predictors(spot)

            repo.save_spot(spot)
            repo.save_predictors(spot.spot_id, predictors)

            print("-" * 72)
            print(f"Spot #{index}")
            print(format_spot_for_cli(spot))
            print("-" * 72)

            action_distribution = prompt_action_distribution(spot.legal_actions)
            if action_distribution is None:
                print("\nDone.")
                break

            top_action = max(spot.legal_actions, key=lambda action: action_distribution.get(action, 0.0))
            size = prompt_size_if_needed(top_action)

            label = new_action_label_from_distribution(
                spot_id=spot.spot_id,
                legal_actions=spot.legal_actions,
                action_distribution=action_distribution,
                size=size,
                note=None,
            )
            repo.save_label(label)

            print("Saved.")
            print(f"spot_id:       {spot.spot_id}")
            print(f"top_action:    {label.action}")
            print(f"distribution:  {format_distribution_for_cli(label.action_distribution, spot.legal_actions)}")
            print(f"size:          {label.size}")
            print(f"labeled:       {repo.count_labeled_spots()} / {repo.count_spots()} spots")
            print()

    except KeyboardInterrupt:
        print("\nDone.")


if __name__ == "__main__":
    run_quiz_loop()
