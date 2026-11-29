from pathlib import Path
import importlib.util
import time

import numpy as np

from sklearn.metrics import balanced_accuracy_score

BASE = Path.cwd()

def load_module(name, filename):

    spec = importlib.util.spec_from_file_location(
        name,
        BASE / "10_scripts/machine_learning" / filename
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module

old = load_module("original", "01_classifiers.py")

new = load_module(
    "improved",
    "05_gradient_descent.py"
)

FEATURE = BASE / "07_ml/feature_selection"

X = np.load(
    FEATURE / "X_training_ranked_scaled.npy"
)

y = np.load(
    FEATURE / "y_training.npy"
)

assert X.shape == (173, 34189)

print("Training:", X.shape)
print("Validation PSI accessed: NO")
print("Test PSI accessed: NO")

settings = [
    (10, 1.0),
    (50, 1.0),
    (34189, 0.001),
    (34189, 100000.0)
]

for k, lam in settings:

    print(
        f"\n=== Features={k}, lambda={lam} ===",
        flush=True
    )

    Xk = np.ascontiguousarray(
        X[:, :k],
        dtype=np.float64
    )

    start = time.perf_counter()

    model = new.FastLectureLogisticRegression(
        lambda_=lam
    )

    model.fit(Xk, y)

    elapsed = time.perf_counter() - start

    print("Converged:", model.converged_)
    print("Iterations:", model.n_iter_)
    print("Elapsed seconds:", elapsed)

    print(
        "Optimization dimensions:",
        model.optimization_dimensions_
    )

    print(
        "Final gradient norm:",
        model.gradient_norm_
    )

    print(
        "Final regularized cost:",
        model.final_cost_
    )

    print(
        "Training BA:",
        balanced_accuracy_score(
            y,
            model.predict(Xk)
        )
    )

    history = np.asarray(
        model.cost_history
    )

    print(
        "Cost decreasing:",
        bool(
            np.all(
                np.diff(history) <= 1e-8
            )
        )
    )

    if k <= 50:

        reference = old.LectureLogisticRegression(
            lambda_=lam
        ).fit(Xk, y)

        cost_difference = abs(
            reference.final_cost_
            - model.final_cost_
        )

        score_difference = np.max(
            np.abs(
                reference.decision_function(Xk)
                - model.decision_function(Xk)
            )
        )

        agreement = np.mean(
            reference.predict(Xk)
            == model.predict(Xk)
        )

        print(
            "Original converged:",
            reference.converged_
        )

        print(
            "Objective difference:",
            cost_difference
        )

        print(
            "Maximum score difference:",
            score_difference
        )

        print(
            "Prediction agreement:",
            agreement
        )

        assert reference.converged_
        assert model.converged_
        assert cost_difference < 1e-6
        assert score_difference < 1e-3
        assert agreement == 1.0

print("\n=== VERIFICATION FINISHED ===")

