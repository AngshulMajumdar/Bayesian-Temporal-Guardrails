"""Replay a new conversation through a calibrated general LTLf automaton.

Uses stored model fitted from BARRED development labels (never test labels).
Example score sequence is illustrative, not from an actual user conversation.
"""
import json
from pathlib import Path
import numpy as np
from bayesguard import WeakBayesianEmission,FittedWeakModel,CalibratedContinuousLTLfGuard
r=Path(__file__).resolve().parents[1]
d=json.loads((r/'results/beta_fitted.json').read_text())
m=FittedWeakModel(WeakBayesianEmission('beta'),np.array(d['mean']),np.array(d['covariance']),d['fit_info'])
g=CalibratedContinuousLTLfGuard(m,'G(!(unsafe & unauthorized))',
                                mode='bad_prefix',method='unscented')
for score,unauthorized in [(.61,True),(.72,False),(.91,True)]:
    preview=g.check(float(score),{'unauthorized':unauthorized})
    print('preview',preview.action,round(preview.mean_risk,4),round(preview.epistemic_variance,6))
    if preview.action!='BLOCK':
        g.commit(float(score),{'unauthorized':unauthorized})
# This demo is NOT a validated deployment policy; fitted event meanings are task-specific.
