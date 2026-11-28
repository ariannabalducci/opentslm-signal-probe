"""How much does each of OpenTSLM's two channels carry on its own?

`stats_baseline.py` shows that the six numbers in the prompt reach 0.598 on the
probe's subset. A natural objection to the swap results is that the model may
follow the statistics simply because the z-normalised series carries too little
information. This script answers it by fitting the same gradient-boosting
classifier on three feature sets:

  * series only: simple features of the z-normalised series, i.e. what the
    time-series encoder sees (spectrum in 16 bands, autocorrelation at 10 lags,
    cross-axis correlations, skewness, kurtosis, max and min, per axis);
  * statistics only: the six prompt numbers (as in stats_baseline.py);
  * both together.

The features are hand-made and deliberately simple: they give a lower bound on
what each channel can deliver, not the best achievable score.

    python scripts/download_data.py
    python scripts/channel_baseline.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import LABELS, SEED  # noqa: E402
from src.data import load_split, normalise, prompt_features  # noqa: E402
from src.sampling import stratified_subset  # noqa: E402

AUTOCORR_LAGS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)


def series_features(signals):
    """Hand-made features of the z-normalised series, (N, 3, T) -> (N, 105)."""
    z = normalise(signals)
    n = len(z)
    spectrum = np.abs(np.fft.rfft(z, axis=-1))[..., 1:]  # drop the DC bin (always 0)
    bands = spectrum.reshape(n, 3, 16, -1).mean(-1)
    autocorr = np.stack([(z[..., :-k] * z[..., k:]).mean(-1) for k in AUTOCORR_LAGS], -1)
    cross = np.stack([(z[:, a] * z[:, b]).mean(-1) for a, b in ((0, 1), (0, 2), (1, 2))], -1)
    shape = [(z ** 3).mean(-1), (z ** 4).mean(-1), z.max(-1), z.min(-1)]
    return np.concatenate([bands.reshape(n, -1), autocorr.reshape(n, -1), cross, *shape], axis=1)


def library_versions():
    import pandas
    import sklearn
    return {"python": sys.version.split()[0], "numpy": np.__version__,
            "pandas": pandas.__version__, "scikit-learn": sklearn.__version__}


def stats_backend():
    try:
        import torch
    except ImportError:
        return "numpy"
    return f"torch {torch.__version__}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default=ROOT / "data" / "raw", type=Path)
    parser.add_argument("--per-class", default=50, type=int)
    parser.add_argument("--out", default=ROOT / "results" / "channel_baseline.json", type=Path)
    args = parser.parse_args()

    print("Loading splits...")
    train_x, train_y = load_split(args.data_dir, "train")
    test_x, test_y = load_split(args.data_dir, "test")
    subset = stratified_subset(test_y, args.per_class, SEED)

    s_train, s_test = series_features(train_x), series_features(test_x)
    p_train, p_test = prompt_features(train_x), prompt_features(test_x)
    feature_sets = {
        "series only": (s_train, s_test),
        "statistics only": (p_train, p_test),
        "series + statistics": (np.hstack([s_train, p_train]), np.hstack([s_test, p_test])),
    }

    results = {
        "classifier": "HistGradientBoostingClassifier(random_state=SEED)",
        "n_train": int(len(train_y)), "n_test": int(len(test_y)), "n_balanced_subset": int(len(subset)),
        "library_versions": library_versions(), "statistics_backend": stats_backend(),
        "models": {},
    }
    for name, (f_train, f_test) in feature_sets.items():
        pred = HistGradientBoostingClassifier(random_state=SEED).fit(f_train, train_y).predict(f_test)
        results["models"][name] = {
            "n_features": int(f_train.shape[1]),
            "test_accuracy": accuracy_score(test_y, pred),
            "test_macro_f1": f1_score(test_y, pred, labels=list(LABELS), average="macro"),
            "subset_accuracy": accuracy_score(test_y[subset], pred[subset]),
            "subset_macro_f1": f1_score(test_y[subset], pred[subset], labels=list(LABELS), average="macro"),
            "per_class_recall_subset": {
                label: float(np.mean(pred[subset][test_y[subset] == label] == label)) for label in LABELS
            },
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(results, f, indent=2)
        f.write("\n")

    print("\n| Features (gradient boosting) | Test accuracy | Test macro-F1 "
          "| Balanced subset accuracy | Balanced subset macro-F1 |")
    print("|---|---|---|---|---|")
    for name, r in results["models"].items():
        print(f"| {name} | {r['test_accuracy']:.3f} | {r['test_macro_f1']:.3f} "
              f"| {r['subset_accuracy']:.3f} | {r['subset_macro_f1']:.3f} |")
    print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
