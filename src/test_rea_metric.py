
import numpy as np

from src.rea import candidate_rea_score, rea_row_scores


def main():
    # Synthetic test data only.
    contributions = np.array([
        [0.9, 0.1, 0.0],
        [0.9, 0.1, 0.0],
    ])

    values = np.array([
        [2.0, 0.2, 0.1],
        [0.2, 2.0, 0.1],
    ])

    scores = rea_row_scores(
        contributions,
        values,
        top_k=2,
    )

    assert np.isclose(scores[0], 0.9)
    assert np.isclose(scores[1], 0.1)

    overall = candidate_rea_score(
        contributions,
        values,
        high_risk_mask=np.array([True, True]),
        top_k=2,
    )

    assert np.isclose(overall, 0.5)

    high_only = candidate_rea_score(
        contributions,
        values,
        high_risk_mask=np.array([True, False]),
        top_k=2,
    )

    assert np.isclose(high_only, 0.9)

    empty = candidate_rea_score(
        contributions,
        values,
        high_risk_mask=np.array([False, False]),
        top_k=2,
    )

    assert np.isnan(empty)

    print("REA metric tests passed.")
    print("Row REA scores:", scores.tolist())
    print("Mean REA score:", round(overall, 4))
    print("First-row REA score:", round(high_only, 4))
    print("Empty-mask test passed.")


if __name__ == "__main__":
    main()
