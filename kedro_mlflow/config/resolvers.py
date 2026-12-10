from typing import Callable

from mlflow.utils.name_utils import _generate_random_name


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
