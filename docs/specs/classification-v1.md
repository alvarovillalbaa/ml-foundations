# Masked multiclass classification

The [worked fixture](../roadmap/classification-v1.json) fixes the input order.
Use nonempty rectangular X of shape N × D, weights D × K, bias K, K ≥ 2,
zero-based integer labels and an exactly boolean mask of length N.
Validate masked rows too. Break prediction ties at the first maximum.

The [second fixture](../../examples/nonseparable-v1.json) freezes the F06
protocol before fitting. Each row gives a unique synthetic family ID, two
coordinates and a class. D01 lies halfway between A02 and A03. If the
class-0 score matches or beats the class-2 score at both endpoints, the
same holds at the midpoint. Under the tie rule D01 then cannot get class 2.
Use the fixed assignments, recorded seed 17, zero initialization and 20
full-batch updates at rate 0.1 within 60 CPU seconds. There is no sampling.
Keep both traces, including step zero and the last finite point on failure.
Report the active mean loss and accuracy independently. Development scores
never influence updates. Test joint permutation of weights, biases and labels.

## Worked derivative and CPU checks

For each row compute z = xW + b and u = z − max(z). The common shift
cancels in softmax. Subtract the target u from log(sum(exp(u))) to
avoid taking the logarithm of a probability rounded to zero. Differentiating
the logarithm gives the normalized exponentials. The subtracted target
contributes −1 in its column. Divide active rows by their count, zero
masked rows, then sum each column for the bias derivative. Weight each
row by the matching input feature before summing for a weight derivative.
At zero logits the first feature therefore contributes (1/3 − 1)/2
to the first class. Its masked value of 100 contributes nothing.

Run the [two CPU commands](../../README.md) from source. On Python 3.12.14,
the hand example matched within 1e-12 and one update at 0.1 lowered mean
loss from 1.09861229 to 1.04944545. A separate scalar objective checked
nine coordinates by central differences at ±1e-5. Maximum absolute error
was 2.19e-12 or less at zero and 5.02e-12 or less for the nonzero
[test](../../tests/unit/test_classification.py). No coordinate exceeded
1e-6. The CLI reports failures by row-major weight index followed by bias.

The [frozen study](../../examples/nonseparable-v1.json) at commit
`885e8df` reached 0.593055 train and 0.329394 development loss at step 20.
Accuracy was 9/10 and 6/6 on these small authored samples. No conclusion
about generalization, scaled training or installed
package behavior follows. The reference targets moderate binary64 inputs
and rejects nonfinite logits and overflowing sums.

## Cross-checks

The optional [PyTorch example](../../examples/check_torch.py) runs on an
existing CPU runtime. The package and unit tests need only Python. The
comparison uses float64 matrix multiplication, masked cross entropy and
autograd at the initial parameters and after one scalar update. On Python
3.11.8 with PyTorch 2.4.0, both points matched loss, weight derivatives and
bias derivatives with maximum absolute error zero at tolerance 1e-12.

```sh
PYTHONPATH=src python3 -B examples/check_torch.py docs/roadmap/classification-v1.json
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -p test_causal_response.py
```

Supply [causal-response/v1](../../examples/causal-response-v1.json) by file
path to the trainer's `model_pretraining.response_loss` command. The SHA-256
is `b683c3be1887fac6f076072e69af9c33a43f3dac324ee204afdb24c39ac8cf7f`.
The token mask selects targets, so position t predicts the token at t+1.
The first row contributes log(4), log(5/2), log(2) at positions 1, 2, 3.
The second contributes log(2), log(5) at positions 0 and 1. Its genuine
EOS shares ID 3 with padding. The final row is fully masked. The global
mean is log(200)/5. The [unit check](../../tests/unit/test_causal_response.py)
evaluates each scored logit as a one-feature classifier. The separate
trainer check matched every position and the mean within 2.23e-16 on
Python 3.12. This validates the tiny fixed example only. No installation,
model training or transfer to a packed kernel was tested.
