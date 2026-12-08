"""Evaluate an externally locked score table against a separate sales file."""

import csv
import hashlib
import io
import math
from itertools import groupby
from statistics import StatisticsError, correlation


def table(raw, column):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    if len(reader.fieldnames or []) != 2 or set(reader.fieldnames or []) != {"stimulus_id", column}:
        raise ValueError(f"expected CSV columns stimulus_id,{column}")
    result = {}
    for row in reader:
        key = row["stimulus_id"]
        if None in row or not row.get(column):
            raise ValueError(f"malformed CSV row {reader.line_num}")
        value = float(row[column])
        if (
            not key
            or key in result
            or not math.isfinite(value)
            or (column == "units_sold" and value < 0)
        ):
            raise ValueError(f"invalid or duplicate row in {column}")
        result[key] = value
    if len(result) < 2:
        raise ValueError("at least two products required")
    return result


def ranks(values):
    result = {}
    for _, group in groupby(sorted(values, key=values.get), key=values.get):
        keys = list(group)
        rank = len(result) + (len(keys) + 1) / 2
        result.update(dict.fromkeys(keys, rank))
    return result


def evaluate(pred_file, locked_hash, truth_file, k):
    raw = pred_file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != locked_hash:
        raise ValueError("predictions differ from locked SHA-256")
    predicted = table(raw, "score")
    raw_truth = truth_file.read_bytes()
    actual = table(raw_truth, "units_sold")
    if predicted.keys() != actual.keys() or not 1 <= k <= len(actual):
        raise ValueError(
            "prediction and truth must cover identical IDs and 1 <= k <= product count"
        )
    x, y = ranks(predicted), ranks(actual)
    try:
        rho = correlation([x[i] for i in x], [y[i] for i in x])
    except StatisticsError:
        rho = None

    def top(values):
        return set(sorted(values, key=lambda i: (-values[i], i))[:k])

    hits = top(predicted) & top(actual)
    return dict(
        products=len(actual),
        k=k,
        top_k_hits=len(hits),
        precision_at_k=len(hits) / k,
        spearman=rho,
        top_tie_break="ascending stimulus_id",
        prediction_sha256=locked_hash,
        truth_sha256=hashlib.sha256(raw_truth).hexdigest(),
    )
