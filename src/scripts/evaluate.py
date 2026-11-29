
import argparse
import json
import time
from pathlib import Path
from typing import Any, Type  # noqa: UP035

import numpy as np

import config
from src.tools.metrics import evaluate_predictions
from src.tools.radical_dataset import RadicalDataset
from src.training.binary_relevance import BinaryRelevanceClassifier
from src.training.classifier import Classifier
from src.training.unified import UnifiedClassifier


def test(
  classifier: Classifier,
  test_ds: RadicalDataset
) -> tuple[np.ndarray, np.ndarray, int]:
  """Evaluate a classifier using the test dataset.

  Normalizes the input images, obtains the true labels and predicted
  probabilities, and converts probabilities into binary predictions
  using the configured threshold.

  Args:
    classifier: The trained classifier to evaluate.
    test_ds: The dataset containing the test images and their true labels.

  Returns:
    A tuple containing:
      - The true labels as a NumPy array.
      - The predicted binary labels as a NumPy array.
      - The evaluation duration in nanoseconds.
  """
  config.apply_seed()
  start = time.time_ns()
  images = test_ds.x.float().div_(255.0)

  y_true = test_ds.y.numpy().astype(int)

  probs = classifier.predict_proba(images).numpy()
  y_pred = (probs >= config.THRESHOLD).astype(int)

  end = time.time_ns()
  return y_true, y_pred, end - start


def round_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
  """Round floating-point metric values to METRICS_DECIMALS (see config.py) decimal places.

  Rounds individual float values and float elements within lists.
  Other values remain unchanged.

  Args:
    metrics: Dictionary containing the evaluation metrics.

  Returns:
    The dictionary with its floating-point values rounded to four
    decimal places.
  """
  for key, value in metrics.items():
    if isinstance(value, float):
      metrics[key] = round(value, config.METRICS_DECIMALS)
    elif isinstance(value, list):
      metrics[key] = [round(n, config.METRICS_DECIMALS) if isinstance(n, float) else n for n in value]
    else:
      metrics[key] = value
  return metrics


def log_test(
  y_true: np.ndarray,
  y_pred: np.ndarray,
  classifier_type: str,
  duration: int,
  log_dir: Path
) -> None:
  """Calculate evaluation metrics and save the results to a JSON file.

  Args:
    y_true: Array containing the true labels.
    y_pred: Array containing the predicted binary labels.
    classifier_type: Name identifying the classifier being evaluated.
    duration: Evaluation duration in nanoseconds.
    log_dir: Directory where the JSON log file will be saved.
  """
  log_file = log_dir / f"{classifier_type}-{time.time_ns()}.json"
  metrics = evaluate_predictions(y_true, y_pred)
  metrics = round_metrics(metrics)
  log = json.dumps(
    {
      "classifier_type": classifier_type,
      "time": duration,
      "metrics:": metrics
    },
    indent=2
  )
  log_file.write_text(log)
  print(f"Saved to {log_file}")


def load_classifier(
  weights: Path,
  n_labels: int,
  classifier: Type[BinaryRelevanceClassifier] | Type[UnifiedClassifier]
) -> Classifier:
  """Instantiate a classifier and load its trained weights.

  Args:
    weights: Path to the file containing the trained model weights.
    n_labels: Number of radical labels supported by the classifier.
    classifier: Class of the classifier to instantiate.

  Returns:
    An initialized classifier with its trained weights loaded.
  """
  cls = classifier(n_labels)
  cls.load(weights)
  return cls


def main() -> None:
  """Run the evaluation of both classifier architectures.

  Loads the test dataset and the trained Binary Relevance and Unified
  classifiers, evaluates their predictions, and saves their evaluation
  metrics and execution times.
  """
  parser = argparse.ArgumentParser()
  parser.add_argument("--out", type=Path, default=Path(config.LOGS_DIR),
                      help="output folder (default: config.LOGS_DIR)")
  parser.add_argument("--model", type=Path, default=Path(config.RESULTS_DIR),
                      help="input for the models (default: config.RESULTS_DIR)")
  args = parser.parse_args()

  args.out.mkdir(parents=True, exist_ok=True)

  test_ds = RadicalDataset(split="test")
  n_labels = test_ds.n_radicals

  binary_path = args.model / f"{config.BINARY}.pt"
  unified_path = args.model / f"{config.UNIFIED}.pt"

  binary = load_classifier(binary_path, n_labels, BinaryRelevanceClassifier)
  unified = load_classifier(unified_path, n_labels, UnifiedClassifier)

  print("Starting tests for binary relevance classifier")
  y_true_binary, y_pred_binary, binary_time = test(binary, test_ds)
  print("Finished tests for binary relevance classifier")

  print("Starting tests for unified classifier")
  y_true_unified, y_pred_unified, unified_time = test(unified, test_ds)
  print("Finished tests for unified classifier")

  log_test(y_true_binary, y_pred_binary, config.BINARY, binary_time, args.out)
  log_test(y_true_unified, y_pred_unified, config.UNIFIED, unified_time, args.out)


if __name__ == "__main__":
  main()
