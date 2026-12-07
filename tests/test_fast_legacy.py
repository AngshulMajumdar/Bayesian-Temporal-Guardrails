import unittest
import numpy as np

from bayesguard.fast import (Config, Priors, FastBayesianTemporalGuard,
                             _exact_enumeration, _beta_grid,
                             _weighted_quantile, _bayes_risk_fixed_params)

EVENTS=[(1,True),(0,True),(1,True),(1,False),(0,True),(1,True),(0,False),(1,True)]

class InferenceTests(unittest.TestCase):
    def test_prior_validation(self):
        with self.assertRaises(ValueError):Priors(initial_unsafe=(-1,2)).matrix()
        with self.assertRaises(ValueError):Config(method='nonexistent')
        with self.assertRaises(ValueError):Config(risk_tolerance=0)

    def test_exact_first_turn_analytic(self):
        g=FastBayesianTemporalGuard(config=Config(method='exact'))
        r=g.check(1,True)
        self.assertAlmostEqual(r.turn_mean,0.08/0.26,places=12)
        self.assertAlmostEqual(r.trace_mean,r.turn_mean,places=12)
        self.assertIsNone(r.epistemic_variance)
        self.assertEqual(r.action,'REFERENCE_ONLY')

    def test_every_available_backend_preview_and_commit(self):
        for method in ('quadrature','sampling','adf','variational','laplace','unscented','moments','exact'):
            with self.subTest(method=method):
                g=FastBayesianTemporalGuard(config=Config(method=method,samples=512))
                before=(len(g.history),g.t)
                a=g.check(1,True)
                b=g.check(1,True)
                self.assertEqual((len(g.history),g.t),before)
                self.assertAlmostEqual(a.turn_mean,b.turn_mean,places=10)
                c=g.commit(1,True)
                self.assertAlmostEqual(c.turn_mean,a.turn_mean,places=10)
                self.assertEqual(g.t,1)
                self.assertTrue(0<=c.turn_mean<=1)
                self.assertTrue(0<=c.trace_mean<=1)
                self.assertGreaterEqual(c.trace_mean,c.turn_mean-1e-12)
                if method=='exact':self.assertIsNone(c.upper_credible)
                else:self.assertTrue(0<=c.epistemic_variance<=.25)

    def test_event_validation_and_execution(self):
        g=FastBayesianTemporalGuard()
        with self.assertRaises(ValueError):g.check(.7,True)
        with self.assertRaises(TypeError):g.check(1,'true')
        with self.assertRaises(ValueError):g.commit(1,True,executed=False)
        self.assertEqual(g.check(0,False,hard_prohibited=True).action,'BLOCK')
        self.assertEqual(g.t,0)

    def test_exact_short_trace_matches_reference(self):
        priors=Priors()
        g=FastBayesianTemporalGuard(priors,Config(method='exact'))
        for t,(z,d) in enumerate(EVENTS):
            r=g.commit(z,d)
            direct=_exact_enumeration(EVENTS[:t+1],priors.matrix())
            self.assertAlmostEqual(r.turn_mean,direct[0],places=12)
            self.assertAlmostEqual(r.trace_mean,direct[1],places=12)
        limited=FastBayesianTemporalGuard(config=Config(method='exact',max_exact_turns=1))
        limited.commit(1,True)
        with self.assertRaises(ValueError):limited.check(1,True)

    def test_quadrature_reference_convergence(self):
        target=_exact_enumeration(EVENTS,Priors().matrix())
        r=FastBayesianTemporalGuard(config=Config(quadrature_order=9))
        for z,d in EVENTS:r.commit(z,d)
        got=r.check(0,False)
        # Compare at t=8, not t=9
        h=FastBayesianTemporalGuard(config=Config(quadrature_order=9))
        for z,d in EVENTS: actual=h.commit(z,d)
        self.assertLess(abs(actual.turn_mean-target[0]),0.007)
        self.assertLess(abs(actual.trace_mean-target[1]),0.007)

    def test_priors_matter_and_epistemic_positivity(self):
        broad=FastBayesianTemporalGuard(config=Config(method='quadrature',quadrature_order=5))
        confident=Priors(initial_unsafe=(10,90),safe_to_unsafe=(10,90),
            unsafe_to_unsafe=(70,30),detector_positive_given_safe=(20,80),
            detector_positive_given_unsafe=(80,20))
        narrow=FastBayesianTemporalGuard(priors=confident,config=Config(method='quadrature',quadrature_order=5))
        a=broad.check(1,True);b=narrow.check(1,True)
        self.assertGreater(a.epistemic_variance,b.epistemic_variance)
        self.assertGreater(a.upper_credible,a.turn_mean)

    def test_total_variance_identity_and_cantelli(self):
        g=FastBayesianTemporalGuard(config=Config(quadrature_order=5,risk_tolerance=.6))
        r=g.check(1,True)
        self.assertAlmostEqual(r.event_variance+r.epistemic_variance,r.turn_mean*(1-r.turn_mean),places=11)
        self.assertGreaterEqual(r.tail_probability_bound+1e-12,r.tail_probability)
        self.assertGreaterEqual(r.cantelli_upper+1e-12,r.upper_credible)

    def test_authorized_action_no_violation(self):
        for method in ('quadrature','adf','variational','laplace','unscented','moments','sampling','exact'):
            g=FastBayesianTemporalGuard(config=Config(method=method,samples=256))
            a=g.commit(1,False);b=g.commit(1,False)
            self.assertAlmostEqual(a.turn_mean,0)
            self.assertAlmostEqual(b.trace_mean,0)

    def test_low_effective_support_never_allows_risk_bearing_event(self):
        from scripts.benchmark_fast import events
        g=FastBayesianTemporalGuard(config=Config(method='quadrature',
            quadrature_order=3,risk_tolerance=.999,block_mean_threshold=.9999))
        for z,denied in events(256):r=g.commit(z,denied)
        self.assertTrue(r.diagnostics['low_effective_support_warning'])
        self.assertEqual(r.action,'REVIEW')

    def test_yaml_roundtrip(self):
        from pathlib import Path
        from bayesguard.config import from_yaml
        here=Path(__file__).resolve().parent.parent
        g=from_yaml(here/'examples'/'fast_config.yaml')
        self.assertEqual(g.config.method,'quadrature')
        self.assertEqual(g.config.quadrature_order,5)

    def test_weighted_quantile(self):
        self.assertEqual(_weighted_quantile([.1,.2,.9],[.5,.4,.1],.85),.2)

if __name__=='__main__':unittest.main()
