import os
import warnings
from contextlib import contextmanager
from logging import getLogger
from pathlib import Path, PurePath
from typing import Literal, Optional
from urllib.parse import urlparse

import mlflow
from kedro.config import MissingConfigException
from kedro.framework.context import KedroContext
from kedro.utils import load_obj
from mlflow.entities import Experiment
from mlflow.tracking.client import MlflowClient
from mlflow.tracking.request_header.abstract_request_header_provider import (
    RequestHeaderProvider,
)
from pydantic import BaseModel, ConfigDict, PrivateAttr, StrictBool

from kedro_mlflow._compat import _register_request_header_provider_in_mlflow

LOGGER = getLogger(__name__)

# environment variables set from the mlflow credentials by the last call to
# ``KedroMlflowConfig.setup``, with their values before the export (None if unset),
# to remove them when another session (or project) of the same process is set up
_EXPORTED_CREDENTIALS: dict[str, Optional[str]] = {}

# default tracking store, relative to the project root (aligned with mlflow>=3.7 default 'sqlite:///mlflow.db')
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
# default artifact root of local database stores, relative to the project root
# (aligned with mlflow default './mlruns' for database stores without a tracking server)
DEFAULT_ARTIFACT_FOLDER = "mlruns"
_SQLITE_PREFIX = "sqlite:///"


class KedroMlflowConfigError(Exception):
    """Error raised when the mlflow configuration of the project is invalid"""


class RequestHeaderProviderOptions(BaseModel):
    # mutable default is ok for pydantic : https://stackoverflow.com/questions/63793662/how-to-give-a-pydantic-list-field-a-default-value
    type: Optional[str] = None
    pass_context: bool = False
    init_kwargs: dict[str, str] = {}

    # arbitrary types are necessary to check instance of RequestHeaderProvider
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)


class MlflowServerOptions(BaseModel):
    # mutable default is ok for pydantic : https://stackoverflow.com/questions/63793662/how-to-give-a-pydantic-list-field-a-default-value
    mlflow_tracking_uri: Optional[str] = None
    mlflow_registry_uri: Optional[str] = None
    credentials: Optional[str] = None
    request_header_provider: RequestHeaderProviderOptions = (
        RequestHeaderProviderOptions()
    )
    _mlflow_client: MlflowClient = PrivateAttr()

    model_config = ConfigDict(extra="forbid")


class DisableTrackingOptions(BaseModel):
    # mutable default is ok for pydantic : https://stackoverflow.com/questions/63793662/how-to-give-a-pydantic-list-field-a-default-value
    pipelines: list[str] = []
    disable_autologging: bool = True

    model_config = ConfigDict(extra="forbid")


class CreateExperimentOptions(BaseModel):
    artifact_location: Optional[str] = None
    tags: Optional[dict] = None

    model_config = ConfigDict(extra="forbid")


class ExperimentOptions(BaseModel):
    name: str = "Default"
    create_experiment_kwargs: CreateExperimentOptions = CreateExperimentOptions()
    restore_if_deleted: StrictBool = True
    _experiment: Experiment = PrivateAttr()
    # do not create _experiment immediately to avoid creating
    # a database connection when creating the object
    # it will be instantiated on setup() call

    model_config = ConfigDict(extra="forbid")


class RunOptions(BaseModel):
    id: Optional[str] = None
    name: Optional[str] = None
    nested: StrictBool = True

    model_config = ConfigDict(extra="forbid")


class DictParamsOptions(BaseModel):
    flatten: StrictBool = False
    recursive: StrictBool = True
    sep: str = "."

    model_config = ConfigDict(extra="forbid")


class MlflowParamsOptions(BaseModel):
    dict_params: DictParamsOptions = DictParamsOptions()
    long_params_strategy: Literal["fail", "truncate", "tag"] = "fail"

    model_config = ConfigDict(extra="forbid")


class MlflowTrackingOptions(BaseModel):
    # mutable default is ok for pydantic : https://stackoverflow.com/questions/63793662/how-to-give-a-pydantic-list-field-a-default-value
    disable_tracking: DisableTrackingOptions = DisableTrackingOptions()
    experiment: ExperimentOptions = ExperimentOptions()
    run: RunOptions = RunOptions()
    params: MlflowParamsOptions = MlflowParamsOptions()

    model_config = ConfigDict(extra="forbid")


class UiOptions(BaseModel):
    port: str = "5000"
    host: str = "127.0.0.1"

    model_config = ConfigDict(extra="forbid")


class KedroMlflowConfig(BaseModel):
    server: MlflowServerOptions = MlflowServerOptions()
    tracking: MlflowTrackingOptions = MlflowTrackingOptions()
    ui: UiOptions = UiOptions()

    # validate_assignment: force triggering type control when setting value instead of init
    # extra="forbid": raise an error if an unknown key is passed to the constructor
    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    def setup(self, context):
        """Setup all the mlflow configuration"""

        # Manage the tracking uri
        mlflow_tracking_uri = self.server.mlflow_tracking_uri
        if mlflow_tracking_uri is None:
            # do not use mlflow.get_tracking_uri() because if there is no env var,
            # it resolves to 'Path.cwd() / "mlflow.db"'
            # but we want 'project_path / "mlflow.db"'
            mlflow_tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
            if mlflow_tracking_uri is None:
                _check_no_legacy_file_store(project_path=context.project_path)
                mlflow_tracking_uri = DEFAULT_TRACKING_URI

        self.server.mlflow_tracking_uri = _validate_uri(
            project_path=context.project_path, uri=mlflow_tracking_uri
        )

        # Manage the registry uri: if None, it will use the tracking
        if self.server.mlflow_registry_uri is not None:
            self.server.mlflow_registry_uri = _validate_uri(
                project_path=context.project_path, uri=self.server.mlflow_registry_uri
            )

        # init after validating the uri, else mlflow creates a mlruns folder at the root
        # mlflow resolves the default artifact root of database stores ('./mlruns')
        # against the current working directory when the store is created (in MlflowClient.__init__),
        # and caches the store for the whole process. We create it from the project root so that
        # artifacts are stored under the project even if the session is launched from a subfolder
        with _cwd(context.project_path):
            self.server._mlflow_client = MlflowClient(
                tracking_uri=self.server.mlflow_tracking_uri,
                registry_uri=self.server.mlflow_registry_uri,
            )

        self._export_credentials(context)

        self._register_request_header_provider(context)
        # we set the configuration now: it takes priority
        # if it has already be set in export_credentials
        mlflow.set_tracking_uri(self.server.mlflow_tracking_uri)
        mlflow.set_registry_uri(self.server.mlflow_registry_uri)

        # before we set the experiment, ensure it is a valid uri
        if (
            self.tracking.experiment.create_experiment_kwargs.artifact_location
            is not None
        ):
            self.tracking.experiment.create_experiment_kwargs.artifact_location = _validate_uri(
                project_path=context.project_path,
                uri=self.tracking.experiment.create_experiment_kwargs.artifact_location,
            )

        self._set_experiment()

        if self.tracking.disable_tracking.disable_autologging is True:
            # notice that we dont't pass 'self.tracking.disable_tracking.disable_autologging' directly
            # because if it's false we just keep the default behaviour of the platform which is often True by default,
            # except on Databricks
            mlflow.autolog(disable=True)

    def _register_request_header_provider(self, context: KedroContext):
        # this is a specific trick to deal with expiring tokens for authentication, see https://github.com/Galileo-Galilei/kedro-mlflow/issues/357
        if self.server.request_header_provider.type is not None:
            # it type is none, there is nothing to register
            request_header_provider_class = load_obj(
                self.server.request_header_provider.type
            )

            if not issubclass(request_header_provider_class, RequestHeaderProvider):
                raise ValueError(
                    f"request_header_provider.type='{self.server.request_header_provider.type}' should be a sublass of 'mlflow.tracking.request_header.abstract_request_header_provider', got {request_header_provider_class} instead."
                )

            # we allow the user to instantiate the class with parameters, including the kedro context for advanded retrieval of kedro objects
            init_kwargs = (
                {
                    **self.server.request_header_provider.init_kwargs,
                    "kedro_context": context,
                }
                if self.server.request_header_provider.pass_context
                else self.server.request_header_provider.init_kwargs
            )

            # the "register" method because expects a callable class with no arguments so we tricked it with a lambda
            _register_request_header_provider_in_mlflow(
                lambda: request_header_provider_class(**init_kwargs)
            )

    def _export_credentials(self, context: KedroContext):
        # the credentials of a previous session must not leak to this one
        _restore_exported_credentials()
        try:
            conf_creds = context.config_loader["credentials"]
        except MissingConfigException:
            # the project has no credentials file
            conf_creds = {}
        mlflow_creds = conf_creds.get(self.server.credentials, {})
        for key, value in mlflow_creds.items():
            _EXPORTED_CREDENTIALS[key] = os.environ.get(key)
            os.environ[key] = value

    def _set_experiment(self):
        """Best effort to get the experiment associated
        to the configuration

        Returns:
            mlflow.entities.Experiment -- [description]
        """
        # we retrieve the experiment manually to check if it exists
        mlflow_experiment = self.server._mlflow_client.get_experiment_by_name(
            name=self.tracking.experiment.name
        )
        # Deal with two side case when retrieving the experiment
        if mlflow_experiment is None:
            # we create the experiment if it does not exists, with the creation
            # arguments of the configuration (mlflow.set_experiment cannot pass them)
            experiment_id = self.server._mlflow_client.create_experiment(
                name=self.tracking.experiment.name,
                artifact_location=self.tracking.experiment.create_experiment_kwargs.artifact_location,
                tags=self.tracking.experiment.create_experiment_kwargs.tags,
            )
        else:
            experiment_id = mlflow_experiment.experiment_id
            if (
                self.tracking.experiment.restore_if_deleted
                and mlflow_experiment.lifecycle_stage == "deleted"
            ):
                # the experiment was created, then deleted : we have to restore it manually before setting it as the active one
                self.server._mlflow_client.restore_experiment(experiment_id)

        # set the experiment as the active one (global variable of mlflow). We use
        # its id rather than its name to avoid fetching it by name again: mlflow
        # fetches it once by id and returns it, with its up-to-date lifecycle stage
        self.tracking.experiment._experiment = mlflow.set_experiment(
            experiment_id=experiment_id
        )


@contextmanager
def _cwd(path):
    previous_cwd = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous_cwd)


def _has_file_store_data(folder: Path) -> bool:
    """Returns True if the folder contains mlflow file store experiments, i.e. '<id>/meta.yaml' files.
    This mimics mlflow's own check (mlflow.tracking._tracking_service.utils._has_existing_mlruns_data)
    """
    if not folder.is_dir():
        return False
    return any(
        entry.is_dir() and entry.name.isdigit() and (entry / "meta.yaml").exists()
        for entry in folder.iterdir()
    )


def _check_no_legacy_file_store(project_path) -> None:
    """kedro-mlflow<3.0 used '<project_path>/mlruns' (mlflow file store) as default tracking uri.
    The default is now a sqlite database. We refuse to silently switch to an empty database
    when the project already contains runs in the legacy file store."""
    project_path = Path(project_path)
    legacy_folder = project_path / DEFAULT_ARTIFACT_FOLDER
    database_path = project_path / DEFAULT_TRACKING_URI[len(_SQLITE_PREFIX) :]
    if _has_file_store_data(legacy_folder) and not database_path.exists():
        raise KedroMlflowConfigError(
            f"The default tracking store of kedro-mlflow is now a sqlite database ('{database_path}'), "
            f"but your project contains runs in the legacy file store '{legacy_folder}' and no database yet. "
            "To avoid losing track of these runs, choose one of the following options:\n"
            "  1. Migrate your runs to the new default database (recommended, requires mlflow>=3.10):\n"
            f"     mlflow migrate-filestore --source {legacy_folder} --target {_SQLITE_PREFIX}{database_path.as_posix()}\n"
            "  2. Keep the file store: set 'server.mlflow_tracking_uri: mlruns' in your 'mlflow.yml', "
            "and with mlflow>=3.13 also set the environment variable 'MLFLOW_ALLOW_FILE_STORE=true'."
        )


def _restore_exported_credentials() -> None:
    """Restore the environment variables overwritten by the last credentials export."""
    for key, previous_value in _EXPORTED_CREDENTIALS.items():
        if previous_value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous_value
    _EXPORTED_CREDENTIALS.clear()


def _validate_uri(project_path: str, uri: Optional[str]) -> str:
    """Format the uri provided to match mlflow expectations.

    Arguments:
        uri {Union[None, str]} -- A valid filepath for mlflow uri

    Returns:
        str -- A valid mlflow_tracking_uri
    """

    if uri.startswith(_SQLITE_PREFIX):
        # relative sqlite paths are resolved by mlflow against the current working directory:
        # we resolve them against the project root instead
        db_path, sep, query = uri[len(_SQLITE_PREFIX) :].partition("?")
        if db_path in ("", ":memory:") or db_path.startswith("/"):
            return uri
        if PurePath(db_path).is_absolute():  # e.g. windows 'C:/...'
            return uri
        valid_uri = (
            f"{_SQLITE_PREFIX}{(Path(project_path) / db_path).as_posix()}{sep}{query}"
        )
        LOGGER.info(
            f"The sqlite database in mlflow.yml is relative ('{uri}'). It is converted to a valid uri: '{valid_uri}'"
        )
        return valid_uri

    if uri in ("databricks", "databricks-uc"):
        # "databricks" and "databricks-uc" are special reserved keywords for mlflow which should not be converted to a path
        # see: https://mlflow.org/docs/latest/tracking.html#where-runs-are-recorded
        # see: https://docs.databricks.com/en/machine-learning/manage-model-lifecycle.html#configure-mlflow-client-to-access-models-in-unity-catalog
        return uri

    # if no tracking uri is provided, we register the runs locally at the root of the project
    # Path and not PurePath: PurePath.as_uri() is deprecated since python 3.14
    pathlib_uri = Path(uri)

    if pathlib_uri.is_absolute():
        valid_uri = pathlib_uri.as_uri()
    else:
        parsed = urlparse(uri)
        if parsed.scheme == "":
            # if it is a local relative path, make it absolute
            # .resolve() does not work well on windows
            # .absolute is undocumented and have known bugs
            # Path.cwd() / uri is the recommend way by core developpers.
            # See : https://discuss.python.org/t/pathlib-absolute-vs-resolve/2573/6
            valid_uri = (Path(project_path) / uri).as_uri()
            LOGGER.info(
                f"The 'tracking_uri' key in mlflow.yml is relative ('server.mlflow_(tracking|registry)_uri = {uri}'). It is converted to a valid uri: '{valid_uri}'"
            )
        else:
            # else assume it is an uri
            valid_uri = uri

    return valid_uri


def __getattr__(name: str):
    # deprecated aliases of renamed objects
    if name == "dictParamsOptions":
        warnings.warn(
            "'dictParamsOptions' is deprecated and will be removed in a future release: "
            "use 'DictParamsOptions' instead.",
            FutureWarning,
            stacklevel=2,
        )
        return DictParamsOptions
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
