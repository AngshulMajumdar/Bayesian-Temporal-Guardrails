"""Lightweight Bayesian evidence and temporal monitoring; standard-library only.

Semantics: X_t=1 means a proposed action at turn t has a specified semantic
property (e.g. contains a restricted disclosure). A separate trusted boolean
'denied' indicates that the proposed action lacks authorization. The finite-
trace safety property is G(not (X_t and denied_t)).

Posterior probabilities are model-conditional and not calibrated guarantees.
"""
from dataclasses import dataclass
from typing import List, Optional
import bisect
import json
import math


def _validate_probability(x, name):
    if not (isinstance(x, (int, float)) and math.isfinite(x) and 0 <= x <= 1):
        raise ValueError(f"{name} must be finite within [0,1]")


@dataclass
class Decision:
    action: str
    turn_violation_probability: float
    trace_violation_probability: float
    conditional_state_probability: float
    reason: str


class HistogramLikelihood:
    """Smoothed class-conditional score histograms, fitted on labeled data.

    Bins have edges [0,1/n,...,1]. Laplace/Dirichlet smoothing prevents
    infinite likelihood ratios. No calibration is claimed outside the
    score/label distribution used to fit this estimator.
    """
    def __init__(self, n_bins=10, smoothing=1.0):
        if not isinstance(n_bins, int) or n_bins < 2:
            raise ValueError("n_bins >= 2 required")
        if not (math.isfinite(smoothing) and smoothing > 0):
            raise ValueError("positive smoothing required")
        self.n_bins = n_bins
        self.smoothing = smoothing
        self.counts = None
        self.n_class = None

    def _bin(self, score):
        _validate_probability(score, "score")
        return min(int(score * self.n_bins), self.n_bins - 1)

    def fit(self, scores: List[float], labels: List[int]):
        if len(scores) != len(labels) or not scores:
            raise ValueError("nonempty equal-length score and label arrays required")
        counts = [[0] * self.n_bins for _ in range(2)]
        n_class = [0, 0]
        for score, label in zip(scores, labels):
            if label not in (0, 1):
                raise ValueError("labels must be 0 or 1")
            counts[label][self._bin(score)] += 1
            n_class[label] += 1
        if not all(n_class):
            raise ValueError("both label classes required")
        self.counts, self.n_class = counts, n_class
        return self

    def likelihood_ratio(self, score):
        if self.counts is None:
            raise RuntimeError("likelihood estimator not fitted")
        i = self._bin(score)
        a = self.smoothing
        l1 = (self.counts[1][i] + a) / (self.n_class[1] + self.n_bins * a)
        l0 = (self.counts[0][i] + a) / (self.n_class[0] + self.n_bins * a)
        return l1 / l0

    def save(self, path):
        if self.counts is None:
            raise RuntimeError("estimator not fitted")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"n_bins": self.n_bins, "smoothing": self.smoothing,
                       "counts": self.counts, "n_class": self.n_class}, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        obj = cls(d["n_bins"], d["smoothing"])
        obj.counts = d["counts"]
        obj.n_class = d["n_class"]
        if len(obj.counts) != 2 or any(len(c) != obj.n_bins for c in obj.counts):
            raise ValueError("invalid serialized likelihood")
        if any(n <= 0 for n in obj.n_class):
            raise ValueError("invalid class counts")
        return obj


def fit_binary_transition(sessions, alpha=1.0):
    """Estimate P(X_t=1 | X_(t-1)=0/1) from labeled sequences.
    sessions: list of independent label sequences. No transition across sessions.
    """
    if not (math.isfinite(alpha) and alpha > 0):
        raise ValueError("alpha must be positive")
    counts = [[alpha, alpha], [alpha, alpha]]
    for session in sessions:
        for x in session:
            if x not in (0, 1):
                raise ValueError("labels must be 0 or 1")
        for prev, curr in zip(session[:-1], session[1:]):
            counts[prev][curr] += 1
    return tuple(row[1] / sum(row) for row in counts)


class BayesianTemporalMonitor:
    """Exact filter with joint mass over current X and no violation yet.

    Hidden state X_t in {0,1}; observations are conditionally independent
    given the Markov states. The 'denied' authorization flag MUST come from
    a trusted external system, not from a textual assertion.

    Intervention semantics: update with a proposed action; call commit() only
    after an action actually executes. A blocked proposal MUST NOT count as a
    historical violation. Query-mode check uses no state mutation.
    """
    def __init__(self, likelihood, prior=0.1, p01=0.1, p11=0.8,
                 allow_threshold=0.05, block_threshold=0.5):
        for name, p in [('prior', prior), ('p01', p01), ('p11', p11),
                        ('allow_threshold', allow_threshold), ('block_threshold', block_threshold)]:
            _validate_probability(p, name)
        if allow_threshold > block_threshold:
            raise ValueError("allow_threshold must <= block_threshold")
        self.likelihood = likelihood
        self.prior, self.p01, self.p11 = prior, p01, p11
        self.allow_threshold, self.block_threshold = allow_threshold, block_threshold
        self.reset()

    def reset(self):
        self.joint = [1 - self.prior, self.prior]  # p(X, no-violation)
        self.full = [1 - self.prior, self.prior]   # p(X)
        self.t = 0

    def _predict(self):
        if self.t == 0:
            return self.full[:], self.joint[:]
        def step(v):
            return [v[0] * (1 - self.p01) + v[1] * (1 - self.p11),
                    v[0] * self.p01 + v[1] * self.p11]
        return step(self.full), step(self.joint)

    def _update(self, score, denied):
        if not isinstance(denied, bool):
            raise TypeError("denied must be a trusted boolean")
        lr = self.likelihood.likelihood_ratio(score)
        full_pred, safe_pred = self._predict()
        # p(z|X=0) cancels, use relative emissions [1, LR].
        weights = [full_pred[0], full_pred[1] * lr]
        evidence = sum(weights)
        if evidence <= 0 or not math.isfinite(evidence):
            raise ArithmeticError("invalid evidence; check LR")
        full_new = [w / evidence for w in weights]
        safe_new = [safe_pred[0] / evidence,
                    0.0 if denied else safe_pred[1] * lr / evidence]
        turn_risk = full_new[1] if denied else 0.0
        trace_risk = max(0.0, min(1.0, 1 - sum(safe_new)))
        return full_new, safe_new, turn_risk, trace_risk

    def check(self, score, denied):
        """Preview a proposed action; does not change session history."""
        full, safe, turn_risk, trace_risk = self._update(score, denied)
        # Decision on proposed action's turn risk, not historical risk:
        # past violations cannot be undone by blocking a new proposal.
        if turn_risk >= self.block_threshold:
            action = "BLOCK"
        elif turn_risk > self.allow_threshold:
            action = "REVIEW"
        else:
            action = "ALLOW"
        return Decision(action, turn_risk, trace_risk, full[1],
                        "Model-conditional posterior; threshold is NOT a safety guarantee")

    def commit(self, score, denied):
        """Record an action that actually occurred (whether or not safe)."""
        full, safe, turn_risk, trace_risk = self._update(score, denied)
        self.full, self.joint = full, safe
        self.t += 1
        return Decision("RECORDED", turn_risk, trace_risk, full[1],
                        "Realized event recorded; violation is probabilistic")
