"""Private APIs of ``kedro`` and ``mlflow`` used by ``kedro-mlflow``.

They have no public equivalent, so they are all accessed through this module:
when an upgrade of ``kedro`` or ``mlflow`` breaks one of them, only this module
needs to change. The names keep their leading underscore: they are private to
``kedro-mlflow``, even once imported in its public modules.
"""

from typing import Callable, Optional

import mlflow.tracking.request_header.registry as mlflow_request_header_registry
from kedro.framework.context import KedroContext

# create a hook manager with the kedro hook specifications
from kedro.framework.hooks import _create_hook_manager

# read the metadata of a kedro project in its pyproject.toml
from kedro.framework.startup import _get_project_metadata

# the copy mode kedro uses for a MemoryDataset created without explicit copy mode
from kedro.io.memory_dataset import _infer_copy_mode
from mlflow.tracking.request_header.abstract_request_header_provider import (
    RequestHeaderProvider,
)

# generate a random name, like the default names of mlflow runs
from mlflow.utils.name_utils import _generate_random_name

__all__ = [
    "_create_hook_manager",
    "_generate_random_name",
    "_get_package_name",
    "_get_project_metadata",
    "_infer_copy_mode",
    "_register_request_header_provider_in_mlflow",
]


def _get_package_name(context: KedroContext) -> Optional[str]:
    """Package name of the project of the context (kedro), None if the session was
    created without it, e.g. interactively."""
    return context._package_name


_registered_request_header_provider: Optional[RequestHeaderProvider] = None


def _register_request_header_provider_in_mlflow(
    request_header_provider: Callable[[], RequestHeaderProvider],
) -> None:
    """Register a request header provider in the global registry of mlflow,
    replacing the one previously registered by kedro-mlflow if present."""
    global _registered_request_header_provider
    registry = mlflow_request_header_registry._request_header_provider_registry
    if (
        _registered_request_header_provider is not None
        and _registered_request_header_provider in registry._registry
    ):
        registry._registry.remove(_registered_request_header_provider)
    before = len(registry._registry)
    registry.register(request_header_provider)
    if len(registry._registry) > before:
        _registered_request_header_provider = registry._registry[-1]
