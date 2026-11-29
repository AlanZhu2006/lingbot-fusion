"""Supply an explicit one-edge batch to the frozen independent objective check."""
import numpy as np
import s38_score as evaluator
from s38_run import OUT, check_manifest

batched_squared = evaluator.squared


def squared(residual, covariance):
    if residual.ndim == 2:
        return batched_squared(residual[None], covariance[None])[0]
    return batched_squared(residual, covariance)


if __name__ == "__main__":
    check_manifest(OUT / "dev_evaluator_shape_fix.sha256")
    evaluator.squared = squared
    evaluator.main()
