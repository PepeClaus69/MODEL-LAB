import math
import random
from statistics import mean, stdev


def summarize(values, confidence=0.95, bootstrap_samples=4000, seed=17):
    try:
        values = [float(value) for value in values]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("values must be finite numeric observations") from exc
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("values must be a non-empty collection of finite numbers")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be finite and between 0 and 1")
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int) or not 100 <= bootstrap_samples <= 100000:
        raise ValueError("bootstrap_samples must be an integer between 100 and 100000")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    avg = mean(values)
    spread = stdev(values) if len(values) > 1 else 0.0
    rng = random.Random(seed)
    boot = sorted(mean([values[rng.randrange(len(values))] for _ in values]) for _ in range(bootstrap_samples))
    alpha = (1.0 - confidence) / 2.0
    lower = boot[max(0, min(len(boot) - 1, int(alpha * len(boot))))]
    upper = boot[max(0, min(len(boot) - 1, int((1.0 - alpha) * len(boot)) - 1))]
    return {"n": len(values), "mean": avg, "std": spread, "ci_level": confidence,
            "bootstrap_ci": [lower, upper], "min": min(values), "max": max(values)}
