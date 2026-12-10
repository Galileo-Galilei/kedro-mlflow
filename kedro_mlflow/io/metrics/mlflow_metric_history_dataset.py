from typing import Any, Optional, Union

from mlflow.entities import Metric
from kedro.io import DatasetError
from mlflow.tracking import MlflowClient
from mlflow.utils.time import get_current_time_millis

from kedro_mlflow.io.metrics.mlflow_abstract_metric_dataset import (
    MlflowAbstractMetricDataset,
)


class MlflowMetricHistoryDataset(MlflowAbstractMetricDataset):
    SUPPORTED_MODES = ("list", "dict", "history")

    def __init__(
        self,
        key: str = None,
        run_id: str = None,
        load_args: dict[str, Any] = None,
        save_args: dict[str, Any] = None,
        metadata: Optional[dict[str, Any]] = None,
    ):
        """Initialise MlflowMetricDataset.
        Args:
            run_id (str): The ID of the mlflow run where the metric should be logged
        """

        super().__init__(key, run_id, load_args, save_args, metadata)

        for args_name, args in (
            ("load_args", self._load_args),
            ("save_args", self._save_args),
        ):
            mode = args.get("mode", "list")
            if mode not in self.SUPPORTED_MODES:
                raise DatasetError(
                    f"{args_name}['mode'] must be one of {self.SUPPORTED_MODES}, got '{mode}' instead."
                )

    def _load(self):
        self._validate_run_id()
        mode = self._load_args.get("mode", "list")
        mlflow_client = MlflowClient()

        metric_history = mlflow_client.get_metric_history(self.run_id, key=self.key)

        if mode == "list":
            simplified_history = [metric.value for metric in metric_history]
        elif mode == "dict":
            simplified_history = {
                metric.step: metric.value for metric in metric_history
            }
        elif mode == "history":
            # history is a list of dict whom keys are "log_metric" arguments. The following is equivalent to dict mode:
            # [{"step": 0, "value": 0.1}, {"step": 1, "value": 0.2}, {"step": 2, "value": 0.3}]
            simplified_history = [
                {
                    "step": metric.step,
                    "value": metric.value,
                    "timestamp": metric.timestamp,
                }
                for metric in metric_history
            ]
        return simplified_history

    def _save(
        self,
        data: Union[list[int], dict[int, float], list[dict[str, Union[float, str]]]],
    ):
        if self._logging_activated:
            self._validate_run_id()
            run_id = self.run_id

            mode = self._save_args.get("mode", "list")
            # all the points are logged with a single request instead of one per point
            timestamp = get_current_time_millis()
            metrics = []
            if mode == "list":
                # list is a list of value in sequential order:
                # [0.1,0.2,0.3]
                metrics = [
                    Metric(self.key, value, timestamp, step)
                    for step, value in enumerate(data)
                ]
            elif mode == "dict":
                # dict is a {step: value} mapping:
                # [{0: 0.1}, {1: 0.2}, {2: 0.3}]
                metrics = [
                    Metric(self.key, value, timestamp, step)
                    for step, value in data.items()
                ]
            elif mode == "history":
                # history is a list of dict whom keys are "log_metric" arguments. The following is equivalent to dict mode:
                # [{"step": 0, "value": 0.1}, {"step": 1, "value": 0.2}, {"step": 2, "value": 0.3}]
                metrics = [
                    Metric(
                        self.key,
                        log_kwargs["value"],
                        log_kwargs.get("timestamp", timestamp),
                        log_kwargs.get("step", 0),
                    )
                    for log_kwargs in data
                ]
            MlflowClient().log_batch(run_id=run_id, metrics=metrics)
