"""Scalar binary64 classification reference. Run with a worked JSON fixture."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import time

from .gradient_microscope import _finite, _number, _sum
from .least_squares import _unique_fields, _vector


def _validate(x, weights, bias, labels, active):
    b = _vector(bias, "bias", 32)
    if len(b) < 2:
        raise ValueError("need at least two classes")
    if not isinstance(weights, (tuple, list)) or not 1 <= len(weights) <= 32:
        raise ValueError("invalid weight rows")
    w = tuple(_vector(row, "weights", 32, len(b)) for row in weights)
    if not isinstance(x, (tuple, list)) or not 1 <= len(x) <= 4096:
        raise ValueError("invalid feature rows")
    rows = tuple(_vector(row, "features", 32, len(w)) for row in x)
    if (not isinstance(labels, (tuple, list)) or len(labels) != len(rows)
            or any(type(y) is not int or not 0 <= y < len(b) for y in labels)):
        raise ValueError("invalid class labels")
    if (not isinstance(active, (tuple, list)) or len(active) != len(rows)
            or any(type(on) is not bool for on in active)):
        raise ValueError("invalid mask")
    if not any(active):
        raise ValueError("empty active set")
    return rows, w, b


def evaluate(x, weights, bias, labels, active):
    rows, w, b = _validate(x, weights, bias, labels, active)
    count = sum(active)
    losses, gradients, predictions = [], [], []
    for row, y, on in zip(rows, labels, active):
        logits = [_sum([offset, *(v * coeff[j] for v, coeff in zip(row, w))], "logit")
                  for j, offset in enumerate(b)]
        peak = max(logits)
        predictions.append(logits.index(peak))
        shifted = [z - peak for z in logits]
        exp = list(map(math.exp, shifted))
        total = math.fsum(exp)
        losses.append(_finite(math.log(total) - shifted[y], "loss") if on else 0.0)
        gradients.append([(p / total - (j == y)) / count if on else 0.0 for j, p in enumerate(exp)])
    columns = list(zip(*gradients))
    dw = [[_sum((v * d for v, d in zip(feature, col)), "weight derivative") for col in columns]
          for feature in zip(*rows)]
    return dict(active_count=count, mean_nll=_sum(losses, "loss") / count, predictions=predictions,
                gradient_weights=dw, gradient_bias=list(map(math.fsum, columns)),
                accuracy=sum(p == y and on for p, y, on in zip(predictions, labels, active)) / count)


def step(batch, rate):
    rate = _number(rate, "learning rate")
    if rate <= 0:
        raise ValueError("learning rate must be positive")
    result = evaluate(**batch)

    def update(params, grad):
        return [_finite(p - rate * d, "update") for p, d in zip(params, grad)]

    return dict(batch, weights=[update(w, g) for w, g in zip(batch["weights"], result["gradient_weights"])],
                bias=update(batch["bias"], result["gradient_bias"]))


def check_gradient(batch, h=1e-5):
    """Rebuild the scalar loss independently, perturbing row-major W followed by b."""
    h = _number(h, "perturbation")
    ref = evaluate(**batch)
    k = len(batch["bias"])
    params = [float(v) for row in batch["weights"] for v in row] + list(map(float, batch["bias"]))
    analytic = [v for row in ref["gradient_weights"] for v in row] + ref["gradient_bias"]

    def objective(values):
        losses = []
        for row, label, on in zip(batch["x"], batch["labels"], batch["active"]):
            if on:
                z = [values[j-k] + sum(v * values[i*k+j] for i, v in enumerate(row)) for j in range(k)]
                top = max(z)
                losses.append((top-z[label]) + math.log(sum(math.exp(a-top) for a in z)))
        return math.fsum(losses) / len(losses)

    errors, failures = [], []
    for i, value in enumerate(params):
        if not value-h < value < value+h:
            raise ValueError("unrepresentable perturbation")
        plus, minus = params.copy(), params.copy()
        plus[i], minus[i] = value+h, value-h
        numeric = _finite((objective(plus)-objective(minus)) / (2*h), "difference")
        errors.append(abs(analytic[i] - numeric))
        if errors[-1] > 1e-6:
            failures.append(dict(index=i, analytic=analytic[i], numeric=numeric))
    return dict(step=h, max_error=max(errors), failures=failures, coordinates=len(params))


def study(data):
    if (data.get("version") != "classification-study/v1" or data.get("tie_break") != "lowest_index"
            or (data["seed"], data["steps"], data["learning_rate"], data["cpu_seconds"]) != (17, 20, .1, 60)
            or data["weights"] != [[0]*3, [0]*3] or data["bias"] != [0]*3):
        raise ValueError("invalid study protocol")
    seen = set()

    def batch(rows):
        x, y = [], []
        for key, first, second, label in rows:
            if not isinstance(key, str) or not key or key in seen:
                raise ValueError("invalid or repeated family")
            seen.add(key)
            x.append([first, second])
            y.append(label)
        return dict(x=x, weights=data["weights"], bias=data["bias"], labels=y, active=[True]*len(y))

    train, dev = batch(data["train"]), batch(data["dev"])
    start = time.process_time()
    trace = []
    try:
        for n in range(21):
            if n:
                train = step(train, .1)
            dev.update(weights=train["weights"], bias=train["bias"])
            a, b = evaluate(**train), evaluate(**dev)
            if time.process_time()-start >= 60:
                raise ValueError("CPU budget reached")
            trace.append(dict(step=n, train=a["mean_nll"], dev=b["mean_nll"],
                              train_accuracy=a["accuracy"], dev_accuracy=b["accuracy"]))
    except (ValueError, OverflowError) as exc:
        return dict(trace=trace, failure=str(exc), passed=False)
    return dict(trace=trace, passed=True)


def worked(data):
    batch = {key: data[key] for key in ("x", "weights", "bias", "labels", "active")}
    if (set(data) != set(batch) | {"version", "tie_break", "expected"}
            or data["version"] != "classification/v1" or data["tie_break"] != "lowest_index"):
        raise ValueError("invalid classification contract")
    result = evaluate(**batch)
    check = check_gradient(batch)
    after = evaluate(**step(batch, .1))["mean_nll"]

    def close(a, b):
        if isinstance(a, list):
            return isinstance(b, list) and len(a) == len(b) and all(close(i, j) for i, j in zip(a, b))
        return abs(a - _number(b, "expected")) <= 1e-12

    keys = {"active_count", "mean_nll", "gradient_weights", "gradient_bias"}
    matches = set(data["expected"]) == keys and all(close(result[k], data["expected"][k]) for k in keys)
    return dict(initial=result, check=check, trace=[result["mean_nll"], after],
                passed=matches and not check["failures"] and after < result["mean_nll"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args(argv)
    try:
        raw = args.fixture.read_bytes()
        data = json.loads(raw, object_pairs_hook=_unique_fields)
        if not isinstance(data, dict):
            raise ValueError("expected an object")
        if data.get("version") == "classification-study/v1":
            if sha256(raw).hexdigest() != "aa1179d830e6427b731a847cb5433ac0ea9e3d1d6937f61826b8651a9e98974c":
                raise ValueError("study fixture changed")
            report = study(data)
        else:
            report = worked(data)
        report.update(version=data["version"], fixture_sha256=sha256(raw).hexdigest(),
                      implementation_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                      python=platform.python_version(), dtype="float64")
        print(json.dumps(report, allow_nan=False, sort_keys=True))
        return int(not report["passed"])
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
