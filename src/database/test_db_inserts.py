from __future__ import annotations

from src.database.db_utils import (
    DatabaseValidationError,
    fetch_latest_model_runs,
    fetch_prediction_by_id,
    fetch_predictions_for_fixture,
    insert_model_run,
    insert_prediction,
)

FIXTURE = {
    "date": "2026-03-10",
    "league": "EPL",
    "season": "25/26",
    "home_team": "Arsenal",
    "away_team": "Manchester City",
}


def main() -> None:
    model_run_id = insert_model_run(
        model_name="hybrid_model",
        accuracy=0.58,
        macro_f1=0.44,
        weighted_f1=0.56,
        trained_on="EPL + LaLiga (23/24, 24/25)",
        notes="Smoke test insert",
    )
    print(f"Inserted model_run_id={model_run_id}")

    prediction_id = insert_prediction(
        **FIXTURE,
        model_name="hybrid_model",
        home_win_prob=0.41,
        draw_prob=0.29,
        away_win_prob=0.30,
        predicted_result="H",
        expected_home_goals=1.42,
        expected_away_goals=1.18,
        expected_total_goals=2.60,
        prediction_date="2026-03-10 10:00:00",
    )
    print(f"Inserted prediction_id={prediction_id}")

    saved_prediction = fetch_prediction_by_id(prediction_id)
    assert saved_prediction is not None, "Prediction should be retrievable"
    assert saved_prediction["home_team"] == "Arsenal"
    assert saved_prediction["away_team"] == "Manchester City"
    assert saved_prediction["predicted_result"] == "H"

    fixture_predictions = fetch_predictions_for_fixture(**FIXTURE)
    assert len(fixture_predictions) >= 1, "Fixture predictions should be returned"

    latest_model_runs = fetch_latest_model_runs(model_name="hybrid_model", limit=3)
    assert len(latest_model_runs) >= 1, "Latest model runs should be returned"

    try:
        insert_prediction(
            **FIXTURE,
            model_name="bad_model",
            home_win_prob=0.90,
            draw_prob=0.40,
            away_win_prob=0.30,
            predicted_result="H",
            prediction_date="2026-03-10 11:00:00",
        )
        raise AssertionError("Expected DatabaseValidationError for invalid probabilities")
    except DatabaseValidationError:
        print("Validation test passed for invalid probabilities.")

    print("All database smoke tests completed successfully.")


if __name__ == "__main__":
    main()