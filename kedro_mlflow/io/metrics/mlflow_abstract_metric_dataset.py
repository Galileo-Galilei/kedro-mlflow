from typing import Any, Optional, Union

import mlflow
from kedro.io import AbstractDataset
from mlflow.tracking import MlflowClient

from kedro_mlflow.io._logging_activation import LoggingActivationMixin


class MlflowAbstractMetricDataset(LoggingActivationMixin, AbstractDataset):
    def __init__(
        self,
        key: str = None,
        run_id: str = None,
        load_args: dict[str, Any] = None,
        save_args: dict[str, Any] = None,
        metadata: Optional[dict[str, Any]] = None,
    ):
        """Initialise MlflowMetricsHistoryDataset.

        Args:
            run_id (str): The ID of the mlflow run where the metric should be logged
        """

        self.key = key
        self.run_id = run_id
        self._load_args = load_args or {}
        self._save_args = save_args or {}
        self.metadata = metadata

    @property
    def run_id(self) -> Union[str, None]:
        """Get run id."""

        run = mlflow.active_run()
        if (self._run_id is None) and (run is not None):
            # if no run_id is specified, we try to retrieve the current run
            # this is useful because during a kedro run, we want to be able to retrieve
            # the metric from the active run to be able to reload a metric
            # without specifying the (unknown) run id
            return run.info.run_id

        # else we return the _run_id which can eventually be None.
        # In this case, saving will work (a new run will be created)
        # but loading will fail,
        # according to mlflow's behaviour
        return self._run_id

    @run_id.setter
    def run_id(self, run_id: str):
        self._run_id = run_id

    def _validate_run_id(self):
        if self.run_id is None:
            raise ValueError(
                "You must either specify a run_id or have a mlflow active run opened. Use mlflow.start_run() if necessary."
            )

    def _exists(self) -> bool:
        """Check if the metric exists in remote mlflow storage exists.

        Returns:
            bool: Does the metric name exist in the given run_id?
        """
        mlflow_client = MlflowClient()
        run_id = self.run_id  # will get the active run if nothing is specified
        run = mlflow_client.get_run(run_id) if run_id else mlflow.active_run()

        flag_exist = self.key in run.data.metrics.keys() if run else False
        return flag_exist

    def _describe(self) -> dict[str, Any]:
        """Describe MLflow metrics dataset.

        Returns:
            dict[str, Any]: dictionary with MLflow metrics dataset description.
        """
        return {
            "key": self.key,
            "run_id": self.run_id,
        }
