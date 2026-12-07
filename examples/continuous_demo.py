"""Run: pip install -e '.[yaml]'; python examples/continuous_demo.py"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bayesguard import continuous_from_yaml

g=continuous_from_yaml(Path(__file__).with_name('continuous_config.yaml'))
for score,flags in [(0.16,{'disclose':False}),(.83,{'disclose':True})]:
    preview=g.check(score,flags)
    print('preview:',preview.mean_risk,preview.epistemic_variance,preview.action)
    if preview.action=='ALLOW':
        print('committed:',g.commit(score,flags).mean_risk)
    else:
        print('proposal not committed; action blocked/reviewed')
