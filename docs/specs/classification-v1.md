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
