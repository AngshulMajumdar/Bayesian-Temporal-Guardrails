"""Optional human-friendly configuration. YAML requires pip install -e '.[yaml]'."""
from pathlib import Path
from dataclasses import fields
from .fast import Priors, Config, FastBayesianTemporalGuard


def from_yaml(path: str | Path) -> FastBayesianTemporalGuard:
    try:
        import yaml
    except ImportError as e:
        raise ImportError("Install PyYAML with pip install -e '.[yaml]'") from e
    data=yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data,dict):
        raise ValueError('YAML root must be a mapping')
    if set(data)-{'inference','priors'}:
        raise ValueError('unknown YAML root entries')
    opts=data.get('inference',{})
    priors=data.get('priors',{})
    if not isinstance(opts,dict) or not isinstance(priors,dict):
        raise ValueError('inference and priors must be mappings')
    valid_opts={f.name for f in fields(Config)}
    valid_priors={f.name for f in fields(Priors)}
    if set(opts)-valid_opts or set(priors)-valid_priors:
        raise ValueError('unknown inference or prior keys')
    return FastBayesianTemporalGuard(priors=Priors(**{k:tuple(v) for k,v in priors.items()}),
                                     config=Config(**opts))
