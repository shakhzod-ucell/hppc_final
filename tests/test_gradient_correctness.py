
from src.correctness import (
    compare_serial_to_two_worker_average
)


def test_serial_gradient_matches_worker_average():
    correct, difference = (
        compare_serial_to_two_worker_average(
            seed=42
        )
    )

    assert correct, (
        "Gradient mismatch: "
        f"max_abs_diff={difference}"
    )
