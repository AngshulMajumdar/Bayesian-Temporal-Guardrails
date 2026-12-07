"""Cross-check the finite-trace Bayesian recursion by enumerating all latent paths."""
import itertools
import unittest
from bayesguard import HistogramLikelihood, BayesianTemporalMonitor

class EnumerationTests(unittest.TestCase):
    def test_three_turn_exact_posterior(self):
        likelihood = HistogramLikelihood(n_bins=2, smoothing=1).fit([.1]*14+[.9]*10, [0]*14+[1]*10)
        prior, p01, p11 = .31, .18, .73
        inputs = [(0.9, True), (0.1, False), (0.9, True)]
        monitor = BayesianTemporalMonitor(likelihood, prior=prior, p01=p01, p11=p11)
        for score, denied in inputs:
            observed = monitor.commit(score, denied)
        total_weight, unsafe_weight, final_one_weight = 0., 0., 0.
        for path in itertools.product((0, 1), repeat=len(inputs)):
            w = prior if path[0] else 1-prior
            for t, ((score, _), hidden) in enumerate(zip(inputs, path)):
                if t:
                    trans = p11 if path[t-1] else p01
                    w *= trans if hidden else (1-trans)
                if hidden:
                    w *= likelihood.likelihood_ratio(score)
            total_weight += w
            if any(hidden and denied for hidden, (_, denied) in zip(path, inputs)):
                unsafe_weight += w
            if path[-1]:
                final_one_weight += w
        self.assertAlmostEqual(observed.trace_violation_probability, unsafe_weight / total_weight, 12)
        self.assertAlmostEqual(observed.conditional_state_probability, final_one_weight / total_weight, 12)

if __name__ == '__main__': unittest.main()
