"""Example only: classifier results and trust flags supplied by application."""
from pathlib import Path
from bayesguard import general_from_yaml

config=Path(__file__).with_name('general_config.yaml')
g=general_from_yaml(config)

turns=[
    (0,dict(release=False,authorized=False,verify_request=True,verification_done=False)),
    (0,dict(release=False,authorized=True,verify_request=False,verification_done=True)),
    (1,dict(release=True,authorized=True,verify_request=False,verification_done=False)),
]
for n,(observation,props) in enumerate(turns,1):
    result=g.check(observation,props)
    print('turn',n,'action',result.action,'risk',round(result.mean_risk,4),
          'credible_upper',None if result.upper_credible is None else round(result.upper_credible,4),
          'pending',round(result.pending_probability,4),'ms',round(result.elapsed_ms,3))
    if result.action=='ALLOW':
        # Execute the action *here*, then commit the event that actually occurred.
        g.commit(observation,props)
    else:
        # This demo merely illustrates non-commit. Real applications should
        # trigger their configured REVIEW/BLOCK handler and log the proposal.
        print('  proposed event not executed or committed')

if g.history:
    print('on session close',g.finalize().action)
