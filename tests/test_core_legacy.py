import math
import unittest
from bayesguard import HistogramLikelihood, BayesianTemporalMonitor, fit_binary_transition

class Tests(unittest.TestCase):
    def setUp(self):
        self.cal=HistogramLikelihood(n_bins=2,smoothing=1).fit([0.1]*12+[0.9]*12,[0]*12+[1]*12)
    def test_likelihood_order(self):
        self.assertGreater(self.cal.likelihood_ratio(0.9),1)
        self.assertLess(self.cal.likelihood_ratio(0.1),1)
    def test_filter_matches_bayes(self):
        m=BayesianTemporalMonitor(self.cal,prior=.3)
        lr=self.cal.likelihood_ratio(.9)
        expected=(.3*lr)/(.7+.3*lr)
        d=m.check(.9,True)
        self.assertAlmostEqual(d.conditional_state_probability,expected,12)
        self.assertAlmostEqual(d.turn_violation_probability,expected,12)
        self.assertEqual(m.t,0) # check is nonmutating
    def test_trusted_authorization(self):
        m=BayesianTemporalMonitor(self.cal)
        self.assertEqual(m.check(.9,False).turn_violation_probability,0)
        with self.assertRaises(TypeError):m.check(.9,'false')
    def test_induction_and_trace(self):
        m=BayesianTemporalMonitor(self.cal,prior=.3,p01=.15,p11=.8)
        probs=[]
        for score in [.2,.9,.1,.9]:
            d=m.commit(score,True); probs.append(d.trace_violation_probability)
        self.assertTrue(all(0<=p<=1 for p in probs))
        # Posterior over *past* events may decrease when later observations arrive.
        # It need not be monotone, even though the underlying violation event is absorbing.
        self.assertTrue(all(math.isfinite(p) for p in probs))
    def test_blocked_proposal_not_recorded(self):
        m=BayesianTemporalMonitor(self.cal,prior=.9,block_threshold=.5)
        self.assertEqual(m.check(.9,True).action,'BLOCK')
        self.assertEqual(m.t,0)
        self.assertEqual(m.commit(.1,False).trace_violation_probability,0)
    def test_transition_estimation(self):
        p01,p11=fit_binary_transition([[0,1,1],[1,1],[0,0]],alpha=1)
        self.assertAlmostEqual(p01,1/2)
        self.assertAlmostEqual(p11,3/4)
    def test_validation(self):
        with self.assertRaises(ValueError): HistogramLikelihood().fit([.2],[1])
        with self.assertRaises(ValueError): self.cal.likelihood_ratio(float('nan'))
        with self.assertRaises(ValueError): BayesianTemporalMonitor(self.cal,allow_threshold=.8,block_threshold=.2)

if __name__=='__main__':unittest.main()
