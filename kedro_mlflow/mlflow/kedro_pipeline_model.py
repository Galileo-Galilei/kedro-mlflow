import logging
import threading
from contextlib import AbstractContextManager, nullcontext
from copy import deepcopy
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Optional, Union
from urllib.parse import urlparse
from urllib.request import url2pathname

from kedro.io import DataCatalog, MemoryDataset
from kedro.io.core import DatasetNotFoundError, parse_dataset_definition
from kedro.pipeline import Pipeline
from kedro.runner import AbstractRunner, SequentialRunner
from kedro.utils import load_obj
from mlflow.pyfunc import PythonModel

from kedro_mlflow._compat import _create_hook_manager, _infer_copy_mode
from kedro_mlflow.io.artifacts import MlflowArtifactDataset
from kedro_mlflow.pipeline.pipeline_ml import PipelineML


def _artifact_uri_to_path(uri: str) -> Path:
    """Convert a local path or a "file:///" uri to a path.

    ``Path.from_uri`` does the same but needs python>=3.13. Percent-encoded
    characters (e.g. spaces) are decoded, and the drive of a Windows uri
    ("file:///C:/...") is handled by ``url2pathname``.
    """
    parsed_uri = urlparse(uri)
    if parsed_uri.scheme != "file":
        # a local path (a Windows drive like "C:" is parsed as a scheme)
        return Path(uri)
    return Path(url2pathname(parsed_uri.path))


class KedroPipelineModel(PythonModel):
    def __init__(
        self,
        pipeline: Pipeline,
        catalog: DataCatalog,
        input_name: str,
        runner: Optional[AbstractRunner] = None,
        copy_mode: Optional[Union[dict[str, str], str]] = "assign",
        max_concurrency: Optional[int] = None,
    ):
        """A mlflow ``PythonModel`` which runs a kedro ``Pipeline`` for prediction.

        Args:
            pipeline (Pipeline): A Kedro Pipeline object to
            store as a Mlflow Model. Also works with kedro_mlflow PipelineML objects.

            catalog (DataCatalog): The DataCatalog associated
            to the PipelineMl

            input_name (str): The name of the input of the pipeline
            which receives the data to predict on.

            runner (Optional[AbstractRunner], optional): The kedro
            AbstractRunner to use. Defaults to SequentialRunner if
            None.

            copy_mode (Optional[Union[dict[str,str], str]]):
            The copy_mode of each dataset of the catalog
            when reconstructing the DataCatalog in memory.
            The default is "assign".
            You can pass either:
                - None to use Kedro default mode for each dataset
                - a single string ("deepcopy", "copy" and "assign")
                to apply to all datasets
                - a dictionary with (dataset name, copy_mode) key/values
                pairs. The associated mode must be a valid kedro mode
                ("deepcopy", "copy" and "assign") for each. Defaults to None.

            max_concurrency (Optional[int]): The maximum number of predictions
            which run at the same time, e.g. in a multi-threaded web server.
            The other ones wait for their turn. Use 1 when the inference pipeline
            is not thread-safe. Defaults to None (no limit). It can be overridden
            when the model is loaded, with the "max_concurrency" key of the
            mlflow ``model_config``.
        """

        self.pipeline = (
            pipeline.inference if isinstance(pipeline, PipelineML) else pipeline
        )
        self.input_name = input_name
        self.initial_catalog = self._extract_pipeline_catalog(catalog)

        nb_outputs = len(self.pipeline.outputs())
        if nb_outputs != 1:
            outputs_list_str = "\n - ".join(self.pipeline.outputs())
            raise ValueError(
                f"Pipeline must have one and only one output, got '{nb_outputs}' outputs: \n - {outputs_list_str}"
            )
        self.output_name = list(self.pipeline.outputs())[0]
        self.runner = runner or SequentialRunner()
        self.copy_mode = copy_mode or {}
        # copy mode has been converted because it is a property
        self.max_concurrency = _validate_max_concurrency(max_concurrency)
        self._preloaded_datasets = {}
        self._concurrency_limiter = nullcontext()

    @property
    def _logger(self) -> logging.Logger:
        return logging.getLogger(__name__)

    def __getstate__(self) -> dict:
        # The kedro ``DataCatalog`` objects are not pickled: their private attributes
        # change between kedro versions, which makes the model unloadable after
        # a kedro upgrade. Datasets are stored as configuration (with builtin types only)
        # and rebuilt with the installed kedro version when the model is loaded.
        # See https://github.com/Galileo-Galilei/kedro-mlflow/issues/694
        state = self.__dict__.copy()
        initial_catalog = state.pop("initial_catalog")
        # runtime state, filled in ``load_context``
        state.pop("_preloaded_datasets", None)
        state.pop("_concurrency_limiter", None)
        state.pop("loaded_catalog", None)  # models logged with kedro-mlflow<2.1.0
        state.pop("_logged_with_versions", None)
        dataset_configs = state.pop("_dataset_configs", {})

        catalog_config = {}
        pickled_datasets = {}
        params = {}
        for name, dataset in initial_catalog.items():
            if name == self.input_name:
                continue
            if name.startswith("params:"):
                params[name] = dataset.load()
            else:
                if name in dataset_configs:
                    config = dataset_configs[name]
                else:
                    # e.g. a model loaded from a legacy pickle, then logged again
                    config = _get_dataset_config(initial_catalog, name, dataset)
                if config is not None:
                    catalog_config[name] = config
                else:
                    pickled_datasets[name] = dataset

        state.update(
            {
                "kedro_mlflow_format_version": KEDRO_MLFLOW_FORMAT_VERSION,
                "kedro_version": _get_package_version("kedro"),
                "kedro_datasets_version": _get_package_version("kedro-datasets"),
                "catalog_config": catalog_config,
                "pickled_datasets": pickled_datasets,
                "params": params,
            }
        )
        return state

    def __setstate__(self, state: dict) -> None:
        state = dict(state)
        format_version = state.pop("kedro_mlflow_format_version", None)
        # runtime state, created again in ``load_context``
        self._concurrency_limiter = nullcontext()
        # models logged before this option existed have no limit
        state.setdefault("max_concurrency", None)

        if format_version is None:
            # Models logged with kedro-mlflow<2.1.0 pickled the kedro ``DataCatalog``
            # objects. When kedro adds or renames a private attribute of ``DataCatalog``
            # (e.g. ``validation_enabled`` in kedro==1.6.0, ``_inject_validated``
            # in kedro==1.8.0), a catalog pickled with an older kedro version is
            # unpickled with a stale ``__dict__`` and fails at prediction time.
            # We rebuild fresh catalogs with the installed kedro version from the
            # pickled datasets to keep these models usable across kedro upgrades.
            state["initial_catalog"] = _rebuild_catalog(state["initial_catalog"])
            # runtime state of kedro-mlflow<2.1.0, replaced by ``_preloaded_datasets``
            state.pop("loaded_catalog", None)
            self.__dict__.update(state)
            self._preloaded_datasets = {}
            return

        if format_version > KEDRO_MLFLOW_FORMAT_VERSION:
            raise KedroPipelineModelError(
                f"This model was logged with a more recent version of kedro-mlflow "
                f"(serialisation format '{format_version}', while the installed "
                f"kedro-mlflow supports up to '{KEDRO_MLFLOW_FORMAT_VERSION}'). "
                "Please upgrade kedro-mlflow to load it."
            )

        catalog_config = state.pop("catalog_config")
        pickled_datasets = state.pop("pickled_datasets")
        params = state.pop("params")
        # metadata, kept for debugging purpose
        self._logged_with_versions = {
            "kedro": state.pop("kedro_version", None),
            "kedro-datasets": state.pop("kedro_datasets_version", None),
        }
        self.__dict__.update(state)

        initial_catalog = DataCatalog.from_config(catalog_config)
        for name, dataset in pickled_datasets.items():
            initial_catalog[name] = dataset
        for name, value in params.items():
            initial_catalog[name] = MemoryDataset(data=value)
        initial_catalog[self.input_name] = MemoryDataset()

        self.initial_catalog = initial_catalog
        self._preloaded_datasets = {}
        self._dataset_configs = {
            **catalog_config,
            **{name: None for name in pickled_datasets},
        }

    @property
    def copy_mode(self):
        return self._copy_mode

    @copy_mode.setter
    def copy_mode(self, copy_mode):
        if isinstance(copy_mode, str) or copy_mode is None:
            # if it is a string, we must create manually the dictionary
            # of all catalog entries with this copy_mode
            self._copy_mode = {
                name: copy_mode
                for name in self.pipeline.datasets()
                if name != self.output_name
            }
        elif isinstance(copy_mode, dict):
            # if it is a dict we will retrieve the copy mode when necessary
            # it does not matter if this dict does not contain all the catalog entries
            # the others will be returned as None when accessing with dict.get()
            self._copy_mode = {
                name: None
                for name in self.pipeline.datasets()
                if name != self.output_name
            }
            self._copy_mode.update(copy_mode)
        else:
            raise TypeError(
                f"'copy_mode' must be a 'str' or a 'dict', not '{type(copy_mode)}'"
            )

    def _extract_pipeline_catalog(self, catalog: DataCatalog) -> DataCatalog:
        sub_catalog = DataCatalog()
        self._dataset_configs = {}
        for dataset_name in self.pipeline.inputs():
            if dataset_name == self.input_name:
                # there is no obligation that this dataset is persisted
                # and even if it is, we keep only an empty memory dataset to avoid
                # extra uneccessary dependencies: this dataset will be replaced at
                # inference time and we do not need to know the original type, see
                # https://github.com/Galileo-Galilei/kedro-mlflow/issues/273
                sub_catalog[dataset_name] = MemoryDataset()
            else:
                try:
                    dataset = catalog[dataset_name]
                    if isinstance(
                        dataset, MemoryDataset
                    ) and not dataset_name.startswith("params:"):
                        raise _unpersisted_dataset_error(dataset_name)
                    self._logger.info(
                        f"The dataset '{dataset_name}' is added to the Pipeline catalog."
                    )
                    sub_catalog[dataset_name] = dataset
                    if not dataset_name.startswith("params:"):
                        self._dataset_configs[dataset_name] = _get_dataset_config(
                            catalog, dataset_name, dataset
                        )
                except KeyError:
                    raise KedroPipelineModelError(
                        f"The provided catalog must contains '{dataset_name}' dataset "
                        "since it is the input of the pipeline."
                    )

        return sub_catalog

    def extract_pipeline_artifacts(self) -> dict[str, str]:
        """Return the mlflow artifacts of the model, i.e. the uris of the persisted
        inputs of the inference pipeline. Parameters are not artifacts: they are
        stored in the model itself.
        """
        artifacts = {}
        for name, dataset in self.initial_catalog.items():
            if name != self.input_name and not name.startswith("params:"):
                # In this case, we know it cannot be a MemoryDataset
                # weird bug when directly converting PurePosixPath to windows: it is considered as relative
                artifacts[name] = Path(dataset._filepath.as_posix()).resolve().as_uri()

        return artifacts

    def load_context(self, context):
        # a consistency check is made when loading the model
        # it would be better to check when saving the model
        # but we rely on a mlflow function for saving, and it is unaware of kedro
        # pipeline structure
        # parameters are stored in the model itself. Models logged with
        # kedro-mlflow<2.1.0 also logged them as (unused) pickle artifacts: ignore them.
        mlflow_artifacts_keys = {
            name for name in context.artifacts if not name.startswith("params:")
        }
        kedro_artifacts_keys = {
            name
            for name in self.pipeline.inputs() - {self.input_name}
            if not name.startswith("params:")
        }
        if mlflow_artifacts_keys != kedro_artifacts_keys:
            in_artifacts_but_not_inference = (
                mlflow_artifacts_keys - kedro_artifacts_keys
            )
            in_inference_but_not_artifacts = (
                kedro_artifacts_keys - mlflow_artifacts_keys
            )
            raise ValueError(
                "Provided artifacts do not match catalog entries:"
                f"\n    - 'artifacts - inference.inputs()' = : {in_artifacts_but_not_inference}"
                f"\n    - 'inference.inputs() - artifacts' = : {in_inference_but_not_artifacts}"
            )

        # The inputs of the inference pipeline (artifacts and parameters) are loaded
        # once, and shared by all the predictions, including concurrent ones (e.g. in
        # a multi-threaded web server): ``predict`` never writes to these datasets.
        # See https://github.com/Galileo-Galilei/kedro-mlflow/issues/753
        preloaded_datasets = {
            name: MemoryDataset(copy_mode=self.copy_mode.get(name))
            for name in self.pipeline.inputs() - {self.input_name}
        }
        for name, dataset in preloaded_datasets.items():
            if name.startswith("params:"):
                dataset.save(self.initial_catalog.load(name))

        updated_catalog = deepcopy(self.initial_catalog)
        for name, uri in context.artifacts.items():
            if name.startswith("params:"):
                continue
            # mlflow gives local paths when the model is loaded, but the original
            # "file://" uris when it validates the input example at logging time
            path_uri = _artifact_uri_to_path(uri)

            updated_catalog[name]._filepath = path_uri
            data = updated_catalog.load(name)
            preloaded_datasets[name].save(data)
            copy_mode = self.copy_mode.get(name) or _infer_copy_mode(data)
            if copy_mode == "deepcopy":
                self._logger.warning(
                    f"The artifact '{name}' is deep copied each time a prediction loads it "
                    "(copy_mode='deepcopy'), so its memory usage is multiplied by the "
                    "number of concurrent predictions. If the inference pipeline does not "
                    "modify it, log the model with the 'assign' copy mode, e.g. with "
                    "pipeline_ml_factory(..., kpm_kwargs={'copy_mode': 'assign'}) or "
                    "'kedro mlflow modelify --copy-mode assign'."
                )

        self._preloaded_datasets = preloaded_datasets

        # the "max_concurrency" key of the mlflow ``model_config`` overrides the value
        # given when the model was logged, e.g. with
        # ``mlflow.pyfunc.load_model(model_uri, model_config={"max_concurrency": 1})``
        model_config = context.model_config or {}
        max_concurrency = _validate_max_concurrency(
            model_config.get("max_concurrency", self.max_concurrency)
        )
        self._concurrency_limiter = _create_concurrency_limiter(max_concurrency)

    def predict(self, context, model_input, params=None):
        # we create an empty hook manager but do NOT register hooks
        # because we want this model be executable outside of a kedro project

        # params can pass
        # TODO globals
        # TODO runtime
        # TODO parameters -> I'd prefer not have them, but it would require catalog to be able to not be fully resolved if we want to pass runtime and globals
        # TODO hooks
        # TODO runner

        # copy the params to avoid mutating the dict of the caller
        params = dict(params or {})

        runner_class = params.pop("runner", "SequentialRunner")

        # we don't want to recreate the runner object on each predict
        # because reimporting comes with a performance penalty in a serving setup
        # so if it is the default we just use the existing runner
        runner = (
            self.runner
            if runner_class == type(self.runner).__name__
            else load_obj(
                runner_class, "kedro.runner"
            )()  # do not forget to instantiate the class with ending ()
        )

        hook_manager = _create_hook_manager()
        # _register_hooks(hook_manager, predict_params.hooks)

        # the whole prediction waits for its turn when the number of concurrent
        # predictions is limited (``max_concurrency``)
        with self._concurrency_limiter:
            runtime_catalog = self._build_runtime_catalog(model_input, params)

            run_output = runner.run(
                pipeline=self.pipeline,
                catalog=runtime_catalog,
                hook_manager=hook_manager,
            )

            # unpack the result to avoid messing the json
            # file with the name of the Kedro dataset
            unpacked_output = run_output[self.output_name].load()

        return unpacked_output

    def _build_runtime_catalog(self, model_input: Any, params: dict) -> DataCatalog:
        """Create the catalog of one prediction.

        The preloaded inputs of the pipeline (artifacts and parameters) are shared with
        the other predictions and never written to. The input, the intermediate datasets
        and the runtime parameters get new datasets, so concurrent predictions never see
        each other's data. The runner adds the other datasets (e.g. the output) to this
        catalog only.
        """
        datasets = dict(self._preloaded_datasets)
        for name, value in params.items():
            param = f"params:{name}"
            if param not in datasets:
                # mlflow already checks the params against the signature of the model
                raise DatasetNotFoundError(
                    f"'{param}' is not a parameter of the inference pipeline."
                )
            self._logger.info(f"Using {param}={value} for the prediction")
            datasets[param] = MemoryDataset(
                data=value, copy_mode=self.copy_mode.get(param)
            )
        for name in (
            self.pipeline.datasets() - self.pipeline.inputs() - {self.output_name}
        ):
            datasets[name] = MemoryDataset(copy_mode=self.copy_mode.get(name))
        datasets[self.input_name] = MemoryDataset(
            copy_mode=self.copy_mode.get(self.input_name)
        )

        runtime_catalog = DataCatalog(datasets=datasets)
        runtime_catalog[self.input_name].save(model_input)
        return runtime_catalog


# Version of the layout of the state of a pickled ``KedroPipelineModel``.
# Increase it when this layout changes, and handle the migration in ``__setstate__``.
# Models logged with kedro-mlflow<2.1.0 have no version (raw pickled ``DataCatalog``).
KEDRO_MLFLOW_FORMAT_VERSION = 1


def _validate_max_concurrency(max_concurrency: Any) -> Optional[int]:
    if max_concurrency is None or (
        isinstance(max_concurrency, int)
        and not isinstance(max_concurrency, bool)
        and max_concurrency >= 1
    ):
        return max_concurrency
    raise KedroPipelineModelError(
        "'max_concurrency' must be None (no limit) or a positive integer, "
        f"got '{max_concurrency}'."
    )


def _create_concurrency_limiter(
    max_concurrency: Optional[int],
) -> AbstractContextManager:
    if max_concurrency is None:
        return nullcontext()
    return threading.BoundedSemaphore(max_concurrency)


def _get_package_version(package: str) -> Optional[str]:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _is_builtin_config(value: Any) -> bool:
    """Check that a dataset configuration only contains builtin types,
    which can be pickled and unpickled independently of any library version."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_builtin_config(v) for v in value)
    if isinstance(value, dict):
        return all(
            isinstance(k, str) and _is_builtin_config(v) for k, v in value.items()
        )
    return False


def _get_user_config(catalog: DataCatalog, name: str) -> Optional[dict]:
    """Retrieve the configuration of a dataset as written by the user (in the
    ``catalog.yml`` or through a dataset factory), if it exists.

    The catalog may be a custom catalog (any ``CatalogProtocol`` implementation,
    see ``DATA_CATALOG_CLASS`` in kedro settings) without a kedro-like
    ``config_resolver``: we then fall back to the resolved configuration."""
    try:
        config_resolver = catalog.config_resolver
        config = config_resolver.config.get(name)
        if config is None and config_resolver.match_dataset_pattern(name):
            config = config_resolver.resolve_pattern(name)
    except Exception:  # noqa: BLE001
        return None
    return deepcopy(config) if isinstance(config, dict) and config else None


def _get_resolved_config(name: str, dataset: Any) -> Optional[dict]:
    """Retrieve the configuration of a dataset from its init arguments."""
    try:
        config, *_ = DataCatalog(datasets={name: dataset}).to_config()
    except Exception:  # noqa: BLE001  # any dataset may fail, we fall back to pickle
        return None
    return config.get(name)


def _unwrap_mlflow_artifact_dataset(config: dict) -> dict:
    """``MlflowArtifactDataset`` only adds mlflow logging when the data is saved:
    the model only loads the data, so we store the configuration of the wrapped dataset.
    """
    try:
        dataset_class, _ = parse_dataset_definition(deepcopy(config))
    except Exception:  # noqa: BLE001
        return config
    if dataset_class is MlflowArtifactDataset:
        wrapped = config["dataset"]
        return {"type": wrapped} if isinstance(wrapped, str) else deepcopy(wrapped)
    return config


def _config_matches_dataset(config: dict, dataset: Any) -> bool:
    """Check that the configuration recreates a dataset of the same class
    (e.g. a dataset may have been overridden by a hook after the catalog creation,
    or the class may not be importable)."""
    expected_class = type(dataset)
    if (
        expected_class.__module__ == MlflowArtifactDataset.__module__
        and expected_class is not MlflowArtifactDataset
    ):
        # dynamic subclass of the wrapped dataset created by MlflowArtifactDataset
        expected_class = expected_class.__bases__[0]
    try:
        dataset_class, _ = parse_dataset_definition(deepcopy(config))
    except Exception:  # noqa: BLE001
        return False
    return dataset_class is expected_class


def _get_dataset_config(
    catalog: DataCatalog, name: str, dataset: Any
) -> Optional[dict]:
    """Return a configuration to recreate the dataset with ``DataCatalog.from_config``,
    or None if it cannot be described with builtin types only (it is pickled then).

    The configuration written by the user is preferred over the resolved one, because it
    references the public dataset type (e.g. ``pickle.PickleDataset`` instead of
    ``kedro_datasets.pickle.pickle_dataset.PickleDataset``) and only contains the
    arguments set by the user, which makes it more robust to kedro-datasets changes.
    """
    config = None
    user_config = _get_user_config(catalog, name)
    if user_config is not None:
        user_config = _unwrap_mlflow_artifact_dataset(user_config)
        if _config_matches_dataset(user_config, dataset):
            config = user_config
    if config is None:
        resolved_config = _get_resolved_config(name, dataset)
        if resolved_config is not None and _config_matches_dataset(
            resolved_config, dataset
        ):
            config = resolved_config

    if config is not None:
        # credentials are never stored in the model: inference datasets
        # are local mlflow artifacts which do not need them
        if config.pop("credentials", None):
            logging.getLogger(__name__).warning(
                f"The credentials of the dataset '{name}' are not stored in the model."
            )
        if not _is_builtin_config(config):
            config = None

    if config is None:
        logging.getLogger(__name__).warning(
            f"The dataset '{name}' cannot be described with a configuration "
            "made of builtin types only, so it is pickled in the model. The model may "
            "not be loadable with other versions of kedro or of the dataset library. "
            "To avoid it, declare the dataset in the 'catalog.yml' with builtin "
            "arguments only (str, int, float, bool, None, list, dict)."
        )
    return config


def _unpersisted_dataset_error(name: str) -> "KedroPipelineModelError":
    return KedroPipelineModelError(
        "The datasets of the training pipeline must be persisted locally to be used "
        "by the inference pipeline. You must enforce them as non 'MemoryDataset' in "
        f"the 'catalog.yml'. Dataset '{name}' is not persisted currently."
    )


def _check_inference_datasets(
    pipeline: Pipeline, catalog: DataCatalog, input_name: str
) -> None:
    """Check, before the training pipeline runs, that the inputs of the inference
    pipeline can be stored in the model which is logged at the end of the run:

    - raise if a dataset is not persisted, since the model could not be logged,
    - warn if a dataset will be pickled in the model or loses its credentials.

    Apart from the first case, this check never raises: the model is checked
    again when it is created at the end of the run.
    """
    logger = logging.getLogger(__name__)
    for name in sorted(pipeline.inputs()):
        if name == input_name or name.startswith("params:"):
            continue
        try:
            dataset = catalog[name]
        except DatasetNotFoundError:
            # a dataset which is not declared in the catalog is created
            # as a MemoryDataset when the pipeline runs
            dataset = None
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                f"The dataset '{name}' cannot be checked before the run: {exc}"
            )
            continue
        if dataset is None or isinstance(dataset, MemoryDataset):
            raise _unpersisted_dataset_error(name)
        try:
            _get_dataset_config(catalog, name, dataset)
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                f"The dataset '{name}' cannot be checked before the run: {exc}"
            )


def _rebuild_catalog(catalog: DataCatalog) -> DataCatalog:
    """Create a new ``DataCatalog`` with the installed kedro version
    from the datasets of a (possibly stale) unpickled catalog.
    """
    if not isinstance(catalog, DataCatalog):
        return catalog
    try:
        # read the raw __dict__ to avoid calling any method or property
        # of the stale object which may rely on missing attributes
        datasets = vars(catalog)["_datasets"]
    except KeyError as exc:
        raise KedroPipelineModelError(
            "The catalog of this model was serialised with a kedro version "
            "which is not compatible with the installed one, and it cannot be "
            "rebuilt automatically. Please retrain the model with the installed "
            "kedro version."
        ) from exc
    return DataCatalog(datasets=dict(datasets))


class KedroPipelineModelError(Exception):
    """Error raised when the KedroPipelineModel construction fails"""
