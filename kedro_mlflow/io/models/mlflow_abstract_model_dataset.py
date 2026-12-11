import warnings
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Optional

from kedro.io import AbstractVersionedDataset, Version
from kedro.io.core import DatasetError

from kedro_mlflow.io._logging_activation import LoggingActivationMixin


class MlflowAbstractModelDataset(LoggingActivationMixin, AbstractVersionedDataset):
    """
    Abstract mother class for model datasets.
    """

    def __init__(
        self,
        filepath: str,
        flavor: str,
        pyfunc_workflow: Optional[str] = None,
        load_args: dict[str, Any] = None,
        save_args: dict[str, Any] = None,
        version: Version = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """Initialize the Kedro MlflowAbstractModelDataset.

        Parameters are passed from the Data Catalog.

        During save, the model is first logged to MLflow.
        During load, the model is pulled from MLflow run with `run_id`.

        Args:
            filepath (str): Path to store the dataset locally.
            flavor (str): Built-in or custom MLflow model flavor module.
                Must be Python-importable.
            pyfunc_workflow (str, optional): Either `python_model` or `loader_module`.
                See https://www.mlflow.org/docs/latest/python_api/mlflow.pyfunc.html#workflows.
            load_args (dict[str, Any], optional): Arguments to `load_model`
                function from specified `flavor`. Defaults to {}.
            save_args (dict[str, Any], optional): Arguments to `log_model`
                function from specified `flavor`. Defaults to {}.
            version (Version, optional): Specific version to load.
            metadata: Any arbitrary metadata.
                This is ignored by Kedro, but may be consumed by users or external plugins.

        Raises:
            DatasetError: When passed `flavor` does not exist.
        """

        super().__init__(Path(filepath), version)

        self._flavor = flavor
        self._pyfunc_workflow = pyfunc_workflow

        if flavor == "mlflow.pyfunc" and pyfunc_workflow not in (
            "python_model",
            "loader_module",
        ):
            raise DatasetError(
                "PyFunc models require specifying `pyfunc_workflow` "
                "(set to either `python_model` or `loader_module`)"
                f" got {pyfunc_workflow=} instead."
            )

        self._load_args = load_args or {}
        self._save_args = save_args or {}
        self.metadata = metadata

        try:
            self._mlflow_model_module
        except ImportError as err:
            raise DatasetError(err)

    # IMPORTANT:  _mlflow_model_module is a property to avoid STORING
    # the module as an attribute but rather store a string and load on the fly
    # The goal is to make this dataset deepcopiable for compatibility with
    # KedroPipelineModel, e.g we can't just do :
    # self._mlflow_model_module = self._import_module(self._flavor)

    @property
    def _mlflow_model_module(self):  # pragma: no cover
        pass

    @_mlflow_model_module.getter
    def _mlflow_model_module(self):
        return self._import_module(self._flavor)

    @staticmethod
    def _import_module(import_path: str) -> Any:
        exists = find_spec(import_path)

        if not exists:
            raise ImportError(
                f"'{import_path}' module not found. Check valid flavor in mlflow documentation: https://www.mlflow.org/docs/latest/python_api/index.html"
            )

        return import_module(import_path)


def __getattr__(name: str):
    # deprecated aliases of renamed objects
    if name == "MlflowAbstractModelDataSet":
        warnings.warn(
            "'MlflowAbstractModelDataSet' is deprecated and will be removed in a future release: "
            "use 'MlflowAbstractModelDataset' instead.",
            FutureWarning,
            stacklevel=2,
        )
        return MlflowAbstractModelDataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
