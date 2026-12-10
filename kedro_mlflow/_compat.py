"""Private APIs of ``kedro`` and ``mlflow`` used by ``kedro-mlflow``.

They have no public equivalent, so they are all accessed through this module:
when an upgrade of ``kedro`` or ``mlflow`` breaks one of them, only this module
needs to change.
"""

from typing import Callable, Optional

import mlflow.tracking.request_header.registry as mlflow_request_header_registry
from kedro.framework.context import KedroContext

# create a hook manager with the kedro hook specifications
from kedro.framework.hooks import _create_hook_manager as create_hook_manager

# read the metadata of a kedro project in its pyproject.toml
from kedro.framework.startup import _get_project_metadata as get_project_metadata
from mlflow.tracking.request_header.abstract_request_header_provider import (
    RequestHeaderProvider,
)

# generate a random name, like the default names of mlflow runs
from mlflow.utils.name_utils import _generate_random_name as generate_random_name

__all__ = [
    "create_hook_manager",
    "generate_random_name",
    "get_package_name",
    "get_project_metadata",
    "register_request_header_provider",
]


def get_package_name(context: KedroContext) -> Optional[str]:
    """Package name of the project of the context (kedro), None if the session was
    created without it, e.g. interactively."""
    return context._package_name


def register_request_header_provider(
    request_header_provider: Callable[[], RequestHeaderProvider],
) -> None:
    """Register a request header provider in the global registry of mlflow."""
    mlflow_request_header_registry._request_header_provider_registry.register(
        request_header_provider
    )
