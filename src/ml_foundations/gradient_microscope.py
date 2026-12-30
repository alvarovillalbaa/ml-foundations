"""Linear Bernoulli policy loss, analytic gradients and scalar-loss differences.

Advantages, masks, reference policies and reduction coefficients are detached
data prepared once for the whole batch. This is an educational objective, not
an implementation of PPO, GRPO, a sequence model or a generic trainer.
"""

from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from itertools import chain
import math
from sys import float_info


@dataclass(frozen=True)
class Token:
    features: tuple[float, ...]
    action: int
    mask: bool = True
    reference_probability: float = 0.5


@dataclass(frozen=True)
class Trajectory:
    tokens: tuple[Token, ...]
    reward: float
    weight: float = 1.0


@dataclass(frozen=True)
class ObjectiveConfig:
    reduction: str = "token_mean"
    reward_normalization: str = "none"
    kl_coefficient: float = 0.0
    normalization_epsilon: float = 1e-8


@dataclass(frozen=True)
class Contribution:
    sequence_index: int
    token_index: int
    features: tuple[float, ...]
    action: int
    reference_probability: float
    advantage: float
    coefficient: float


@dataclass(frozen=True)
class PreparedBatch:
    contributions: tuple[Contribution, ...]
    dimension: int
    sequence_count: int
    config: ObjectiveConfig
    advantages: tuple[float, ...]
    reward_mean: float
    reward_variance: float


def _number(value, name):
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the finite float range") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be a finite number")
    return converted


def _finite(value, name):
    if not math.isfinite(value):
        raise ValueError(f"nonfinite {name}")
    return value


def _sum(values, name):
    try:
        result = math.fsum(values)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"nonfinite {name}") from exc
    return _finite(result, name)


def _validate_config(config):
    if not isinstance(config, ObjectiveConfig):
        raise ValueError("config must be ObjectiveConfig")
    if config.reduction not in ("token_mean", "sequence_mean", "sequence_sum"):
        raise ValueError("unknown reduction")
    if config.reward_normalization not in ("none", "center", "standardize"):
        raise ValueError("unknown reward normalization")
    if _number(config.kl_coefficient, "KL coefficient") < 0:
        raise ValueError("KL coefficient must be nonnegative")
    if _number(config.normalization_epsilon, "normalization epsilon") <= 0:
        raise ValueError("normalization epsilon must be positive")


def prepare_batch(trajectories, config=ObjectiveConfig()):
    """Validate and freeze global advantages and per-token coefficients.

    Every trajectory needs at least one unmasked token, including zero-weight
    trajectories. Masked/zero-weight inputs remain structurally validated but
    contribute no objective weight. Reward moments use positive sequence weights
    once per sequence, independent of valid-token counts. Population variance is
    used; standardization divides by sqrt(variance + epsilon).
    """
    _validate_config(config)
    if not isinstance(trajectories, (tuple, list)) or not trajectories:
        raise ValueError("provide a nonempty list/tuple of trajectories")
    sequences = tuple(trajectories)
    dimension = None
    rewards, weights, counts = [], [], []
    for sequence in sequences:
        if not isinstance(sequence, Trajectory) or type(sequence.tokens) is not tuple or not sequence.tokens:
            raise ValueError("each trajectory needs an immutable nonempty token tuple")
        rewards.append(_number(sequence.reward, "reward"))
        weight = _number(sequence.weight, "sequence weight")
        if weight < 0:
            raise ValueError("sequence weight must be nonnegative")
        weights.append(weight)
        count = 0
        for token in sequence.tokens:
            if not isinstance(token, Token) or type(token.features) is not tuple or not token.features:
                raise ValueError("tokens need immutable nonempty feature tuples")
            if dimension is None:
                dimension = len(token.features)
            if len(token.features) != dimension:
                raise ValueError("feature dimensions must match")
            for feature in token.features:
                _number(feature, "feature")
            if type(token.action) is not int or token.action not in (0, 1):
                raise ValueError("action must be integer 0 or 1")
            if type(token.mask) is not bool:
                raise ValueError("mask must be bool")
            reference = _number(token.reference_probability, "reference probability")
            if not 0 < reference < 1:
                raise ValueError("reference probability must be strictly between zero and one")
            count += int(token.mask)
        if count == 0:
            raise ValueError("each trajectory needs at least one valid token")
        counts.append(count)
    largest_weight = max(weights)
    if largest_weight == 0:
        raise ValueError("at least one positive sequence weight is required")
    # Scaling cancels algebraically and avoids overflowing large weight sums.
    scaled_weights = [weight / largest_weight for weight in weights]
    weight_sum = _sum(scaled_weights, "sequence weight denominator")
    mean = _sum((weight / weight_sum * reward for weight, reward in zip(scaled_weights, rewards) if weight), "reward mean")
    variance_terms = []
    for weight, reward in zip(scaled_weights, rewards):
        if weight:
            difference = _finite(reward - mean, "centered reward")
            variance_terms.append(_finite((weight / weight_sum) * difference * difference, "reward variance"))
    variance = _sum(variance_terms, "reward variance")
    scale = math.sqrt(_sum((variance, config.normalization_epsilon), "normalization variance"))
    advantages = []
    for weight, reward in zip(weights, rewards):
        if weight == 0:
            advantage = 0.0
        elif config.reward_normalization == "none":
            advantage = reward
        elif config.reward_normalization == "center":
            advantage = reward - mean
        else:
            advantage = (reward - mean) / scale
        advantages.append(_finite(advantage, "advantage"))
    token_denominator = _sum((weight * count for weight, count in zip(scaled_weights, counts)), "valid-token weight denominator")
    contributions = []
    for index, (sequence, weight, count, advantage) in enumerate(zip(sequences, scaled_weights, counts, advantages)):
        if weight == 0:
            continue
        if config.reduction == "token_mean":
            coefficient = weight / token_denominator
        elif config.reduction == "sequence_mean":
            coefficient = weight / weight_sum / count
        else:
            coefficient = weight / weight_sum
        for token_index, token in enumerate(sequence.tokens):
            if token.mask:
                contributions.append(Contribution(index, token_index, tuple(float(x) for x in token.features), token.action,
                                                  float(token.reference_probability), advantage, coefficient))
    return PreparedBatch(tuple(contributions), dimension, len(sequences), config, tuple(advantages), mean, variance)


def _parameters(batch, params):
    if not isinstance(batch, PreparedBatch):
        raise ValueError("batch must come from prepare_batch")
    if not isinstance(params, (tuple, list)) or len(params) != batch.dimension:
        raise ValueError("parameter dimension must match the batch")
    return tuple(_number(value, "parameter") for value in params)


def _policy(features, params):
    try:
        logit = _sum((feature * param for feature, param in zip(features, params)), "dot product")
    except ValueError:
        # Products or partial sums can exceed the float range before cancellation.
        exact = sum(Fraction(feature) * Fraction(param) for feature, param in zip(features, params))
        try:
            logit = float(exact)
        except OverflowError as exc:
            raise ValueError("nonfinite dot product") from exc
    if logit >= 0:
        tail = math.exp(-logit)
        p, q = 1.0 / (1.0 + tail), tail / (1.0 + tail)
        log_p = -math.log1p(tail)
        log_q = -logit - math.log1p(tail)
    else:
        tail = math.exp(logit)
        p, q = tail / (1.0 + tail), 1.0 / (1.0 + tail)
        log_p = logit - math.log1p(tail)
        log_q = -math.log1p(tail)
    return logit, p, q, log_p, log_q


def loss(batch, params):
    """Evaluate the scalar frozen objective without using the analytic gradient."""
    params = _parameters(batch, params)
    terms = []
    for token in batch.contributions:
        _, p, q, log_p, log_q = _policy(token.features, params)
        log_action = log_p if token.action else log_q
        reference = token.reference_probability
        kl = _sum((p * (log_p - math.log(reference)), q * (log_q - math.log1p(-reference))), "forward KL")
        token_loss = _sum((-token.advantage * log_action, batch.config.kl_coefficient * kl), "token loss")
        terms.append(_finite(token.coefficient * token_loss, "weighted token loss"))
    return _sum(terms, "objective")


def _saturated_gradient(token, logit, reference_logit, kl_coefficient):
    # Combine the leading terms exactly so their cancellation exposes the tail-squared term.
    advantage = Fraction(token.advantage)
    score = -advantage if token.action else advantage
    leading = score + Fraction(kl_coefficient) * (Fraction(logit) - Fraction(reference_logit))
    with localcontext(Context(prec=80)):
        tail = Decimal(-abs(logit)).exp()
        base_score = Decimal(score.numerator) / score.denominator
        combined = Decimal(leading.numerator) / leading.denominator
        if token.action == (logit >= 0):
            numerator = tail * (combined + base_score * tail)
        else:
            numerator = base_score + tail * combined
        weighted = Decimal(token.coefficient) * numerator / (1 + tail)**2
        return tuple(_finite(float(weighted * Decimal(feature)), "gradient contribution")
                     for feature in token.features)


def _gradient_vectors(tokens, params, kl_coefficient):
    for token in tokens:
        logit, p, q, _, _ = _policy(token.features, params)
        reference_logit = math.log(token.reference_probability) - math.log1p(-token.reference_probability)
        if min(p, q) < float_info.min:
            yield _saturated_gradient(token, logit, reference_logit, kl_coefficient)
            continue
        policy_term = -token.advantage * q if token.action else token.advantage * p
        kl_term = kl_coefficient * p * q * _finite(logit - reference_logit, "KL logit difference")
        derivative = _sum((policy_term, kl_term), "token derivative")
        yield tuple(_finite(token.coefficient * derivative * feature, "gradient contribution")
                    for feature in token.features)


def _reduce_gradient(vectors, dimension):
    columns = [[] for _ in range(dimension)]
    for vector in vectors:
        for column, value in zip(columns, vector, strict=True):
            column.append(value)
    return tuple(_sum(column, "gradient") for column in columns)


def gradient(batch, params):
    """Analytic derivative of the scalar objective with frozen advantages."""
    params = _parameters(batch, params)
    # Validate scalar finiteness too: a derivative alone cannot validate a loss.
    loss(batch, params)
    return _reduce_gradient(_gradient_vectors(batch.contributions, params, batch.config.kl_coefficient), len(params))


def finite_difference(batch, params, step=1e-5):
    """Central differences of scalar loss, with no analytic-gradient calls."""
    params = _parameters(batch, params)
    step = _number(step, "finite-difference step")
    if step <= 0:
        raise ValueError("finite-difference step must be positive")
    result = []
    for index, value in enumerate(params):
        left, right = list(params), list(params)
        left[index], right[index] = value - step, value + step
        span = _finite(right[index] - left[index], "finite-difference span")
        if not left[index] < value < right[index] or span == 0:
            raise ValueError("finite-difference step is not resolvable at the parameter scale")
        difference = loss(batch, right) - loss(batch, left)
        result.append(_finite(difference / span, "finite-difference gradient"))
    return tuple(result)


def compare_gradients(batch, params, step=1e-5, absolute_tolerance=1e-7, relative_tolerance=1e-5):
    """Return coordinate diagnostics; numerical differences are a bounded probe."""
    atol = _number(absolute_tolerance, "absolute tolerance")
    rtol = _number(relative_tolerance, "relative tolerance")
    if atol < 0 or rtol < 0:
        raise ValueError("tolerances must be nonnegative")
    analytic = gradient(batch, params)
    numerical = finite_difference(batch, params, step)
    errors = tuple(abs(a - b) for a, b in zip(analytic, numerical))
    scales = tuple(max(abs(a), abs(b)) for a, b in zip(analytic, numerical))
    relative = tuple(error / scale if scale else 0.0 for error, scale in zip(errors, scales))
    return {"analytic_gradient": analytic, "finite_difference_gradient": numerical,
            "absolute_errors": errors, "relative_errors": relative,
            "max_absolute_error": max(errors), "max_relative_error": max(relative),
            "passed": all(error <= atol + rtol * abs(reference) for error, reference in zip(errors, numerical))}


def accumulated_gradient(batch, params, partitions):
    """Evaluate microbatches with frozen coefficients and reduce the individual terms.

    Every sequence index must appear once, including zero-weight sequences.
    Re-preparing each partition would silently change normalization/reductions.
    """
    params = _parameters(batch, params)
    try:
        groups = tuple(tuple(group) for group in partitions)
    except TypeError as exc:
        raise ValueError("partitions must contain sequence-index iterables") from exc
    indices = tuple(index for group in groups for index in group)
    if any(type(index) is not int or not 0 <= index < batch.sequence_count for index in indices):
        raise ValueError("partition indices must identify batch sequences")
    if len(indices) != batch.sequence_count or len(set(indices)) != len(indices):
        raise ValueError("partitions must cover every sequence exactly once")
    loss(batch, params)
    tokens = [[] for _ in range(batch.sequence_count)]
    for token in batch.contributions:
        tokens[token.sequence_index].append(token)
    # Retain individual vectors in source order so neither subtotal rounding
    # nor a different summation order can depend on the chosen partition.
    vectors = [()] * batch.sequence_count
    for group in groups:
        for index in group:
            vectors[index] = tuple(_gradient_vectors(tokens[index], params, batch.config.kl_coefficient))
    return _reduce_gradient(chain.from_iterable(vectors), len(params))
