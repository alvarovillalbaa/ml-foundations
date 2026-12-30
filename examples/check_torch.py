"""Optional CPU comparison. Requires the operator's existing PyTorch runtime."""
import argparse
import json
from pathlib import Path
import platform

from ml_foundations.classification import evaluate, step


def compare(torch, batch):
    def tensor(name, grad=False):
        return torch.tensor(batch[name], device="cpu", dtype=torch.float64, requires_grad=grad)

    w, b = tensor("weights", True), tensor("bias", True)
    logits = tensor("x") @ w + b
    active = torch.tensor(batch["active"], dtype=torch.bool, device="cpu")
    labels = torch.tensor(batch["labels"], dtype=torch.long, device="cpu")
    loss = torch.nn.functional.cross_entropy(logits[active], labels[active], reduction="mean")
    loss.backward()
    scalar = evaluate(**batch)
    errors = {"mean_nll": abs(loss.item() - scalar["mean_nll"])}
    for key, observed in (("gradient_weights", w.grad), ("gradient_bias", b.grad)):
        expected = torch.tensor(scalar[key], dtype=torch.float64, device="cpu")
        errors[key] = (observed - expected).abs().max().item()
    return errors


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fixture", type=Path)
    args = cli.parse_args()
    import torch

    torch.set_num_threads(1)
    data = json.loads(args.fixture.read_bytes())
    batch = {key: data[key] for key in ("x", "weights", "bias", "labels", "active")}
    reports = [compare(torch, point) for point in (batch, step(batch, .1))]
    passed = all(value <= 1e-12 for report in reports for value in report.values())
    print(json.dumps(dict(torch=torch.__version__, python=platform.python_version(), dtype="float64",
                          points=reports, passed=passed), allow_nan=False))
    raise SystemExit(int(not passed))
