import re
from typing import Any, Callable

import omegaconf
from mlflow.utils.name_utils import _generate_random_name
from omegaconf import OmegaConf


def resolve_random_name():
    # a resolver must have an argument, see: https://github.com/omry/omegaconf/issues/1060
    return _generate_random_name()


def _make_session_random_name_resolver() -> Callable[[], str]:
    """Create a ``km.random_name`` resolver which always returns the same name.

    OmegaConf's ``use_cache`` only caches the value inside one configuration object,
    but kedro's config loader creates a new one each time ``config_loader["mlflow"]``
    is accessed, so the name changed at each access. The name is generated at the
    first call and then reused: a new resolver is registered for each ``KedroSession``,
    so that each session (and its mlflow run) still gets its own name.
    """
    random_name = None

    def resolve_session_random_name() -> str:
        nonlocal random_name
        if random_name is None:
            random_name = resolve_random_name()
        return random_name

    return resolve_session_random_name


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
