import re
from typing import Any, Callable

import omegaconf
from mlflow.utils.name_utils import _generate_random_name
from omegaconf import OmegaConf


def resolve_random_name():
    # a resolver must have an argument, see: https://github.com/omry/omegaconf/issues/1060
    return _generate_random_name()


def _register_resolver(name: str, resolver: Callable[..., Any], **kwargs: Any) -> None:
    """Register a resolver with ``OmegaConf``, whichever API the installed version uses.

    From omegaconf 2.4, ``register_resolver`` is the canonical API and
    ``register_new_resolver`` is deprecated. Before 2.4, ``register_resolver`` is
    the legacy API which does not accept ``use_cache`` nor ``replace``, so
    ``register_new_resolver`` must be used. Remove this helper when omegaconf<2.4
    is no longer supported.
    """
    omegaconf_version = tuple(
        int(part) for part in re.findall(r"\d+", omegaconf.__version__)[:2]
    )
    if omegaconf_version >= (2, 4):
        OmegaConf.register_resolver(name, resolver, **kwargs)
    else:
        OmegaConf.register_new_resolver(name, resolver, **kwargs)
