import numpy as np
from src.optimizers.neuro_inspired import NeuroInspiredOptimizer


def run_experiment(eval_fn):
    param_space = [
        (1e-5, 1e-3),   # learning rate
        (4, 32),        # batch size
        (20, 100)       # epochs
    ]

    optimizer = NeuroInspiredOptimizer(
        param_space=param_space,
        population=10,
        iterations=15
    )

    best_params, best_score = optimizer.optimize(eval_fn)

    print("Best Parameters:", best_params)
    print("Best Validation Score:", best_score)
