import mlflow
import pytest
from kedro.io.core import DatasetError
from mlflow.tracking import MlflowClient

from kedro_mlflow.io.metrics import MlflowMetricDataset


@pytest.fixture
def mlflow_tracking_uri(tmp_path):
    tracking_uri = "sqlite:///" + (tmp_path / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(tracking_uri)
    return tracking_uri


@pytest.fixture
def mlflow_client(mlflow_tracking_uri):
    mlflow_client = MlflowClient(mlflow_tracking_uri)
    return mlflow_client


def test_mlflow_wrong_save_mode():
    with pytest.raises(DatasetError, match=r"save_args\['mode'\] must be one of"):
        metric_ds = MlflowMetricDataset(key="my_metric", save_args={"mode": "bad_mode"})
        with mlflow.start_run():
            metric_ds.save(0.3)


def test_mlflow_metric_dataset_save_without_active_run_or_run_id():
    metric_ds = MlflowMetricDataset(key="my_metric")
    with pytest.raises(
        DatasetError,
        match="You must either specify a run_id or have a mlflow active run opened",
    ):
        metric_ds.save(0.3)


@pytest.mark.parametrize(
    "save_args",
    [
        (None),
        ({}),
        ({"mode": "append"}),
        ({"mode": "overwrite"}),
        ({"step": 2}),
        ({"step": 2, "mode": "append"}),
    ],
)
def test_mlflow_metric_dataset_save_with_active_run(mlflow_client, save_args):
    metric_ds = MlflowMetricDataset(key="my_metric", save_args=save_args)
    with mlflow.start_run():
        metric_ds.save(0.3)
        run_id = mlflow.active_run().info.run_id
        metric_history = mlflow_client.get_metric_history(run_id, "my_metric")

        step = 0 if save_args is None else save_args.get("step", 0)
        assert [
            (metric.key, metric.step, metric.value) for metric in metric_history
        ] == [("my_metric", step, 0.3)]


@pytest.mark.parametrize(
    "save_args",
    [
        (None),
        ({}),
        ({"mode": "append"}),
        ({"mode": "overwrite"}),
        ({"step": 2}),
        ({"step": 2, "mode": "append"}),
    ],
)
def test_mlflow_metric_dataset_save_with_run_id(mlflow_client, save_args):
    # this time, the run is created first and closed
    # the MlflowMetricDataset should reopen it to interact
    with mlflow.start_run():
        run_id = mlflow.active_run().info.run_id

    metric_ds = MlflowMetricDataset(run_id=run_id, key="my_metric", save_args=save_args)
    metric_ds.save(0.3)
    metric_history = mlflow_client.get_metric_history(run_id, "my_metric")
    step = 0 if save_args is None else save_args.get("step", 0)
    assert [(metric.key, metric.step, metric.value) for metric in metric_history] == [
        ("my_metric", step, 0.3)
    ]
    assert mlflow.active_run() is None  # no run should be opened


def test_mlflow_metric_dataset_save_append_mode(mlflow_client):
    with mlflow.start_run():
        run_id = mlflow.active_run().info.run_id

    metric_ds = MlflowMetricDataset(
        run_id=run_id, key="my_metric", save_args={"mode": "append"}
    )

    metric_ds.save(0.3)
    metric_ds.save(1)
    metric_history = mlflow_client.get_metric_history(run_id, "my_metric")
    assert [(metric.key, metric.step, metric.value) for metric in metric_history] == [
        ("my_metric", 0, 0.3),
        ("my_metric", 1, 1),
    ]


def test_mlflow_metric_dataset_save_overwrite_mode(mlflow_client):
    with mlflow.start_run():
        run_id = mlflow.active_run().info.run_id

    # overwrite is the default mode
    metric_ds = MlflowMetricDataset(run_id=run_id, key="my_metric")

    metric_ds.save(0.3)
    metric_ds.save(1)
    metric_history = mlflow_client.get_metric_history(run_id, "my_metric")
    assert [(metric.key, metric.step, metric.value) for metric in metric_history] == [
        ("my_metric", 0, 0.3),
        ("my_metric", 0, 1),  # same step
    ]


def test_mlflow_metric_dataset_load():
    with mlflow.start_run():
        run_id = mlflow.active_run().info.run_id
        mlflow.log_metric(key="awesome_metric", value=0.1)

    # overwrite is the default mode
    metric_ds = MlflowMetricDataset(run_id=run_id, key="awesome_metric")

    assert metric_ds.load() == 0.1  # noqa: PLR2004


def test_mlflow_metric_dataset_load_last_logged_by_default_if_unordered():
    with mlflow.start_run():
        run_id = mlflow.active_run().info.run_id
        mlflow.log_metric(key="awesome_metric", value=0.4, step=3)
        mlflow.log_metric(key="awesome_metric", value=0.3, step=2)
        mlflow.log_metric(key="awesome_metric", value=0.2, step=1)
        mlflow.log_metric(key="awesome_metric", value=0.1, step=0)

    # overwrite is the default mode
    metric_ds = MlflowMetricDataset(run_id=run_id, key="awesome_metric")

    assert (
        metric_ds.load() == 0.1  # noqa: PLR2004
    )  # the last value is retrieved even if it has a smaller step


def test_mlflow_metric_dataset_load_given_step():
    with mlflow.start_run():
        run_id = mlflow.active_run().info.run_id
        mlflow.log_metric(key="awesome_metric", value=0.1, step=0)
        mlflow.log_metric(key="awesome_metric", value=0.2, step=1)
        mlflow.log_metric(key="awesome_metric", value=0.3, step=2)
        mlflow.log_metric(key="awesome_metric", value=0.4, step=3)

    # overwrite is the default mode
    metric_ds = MlflowMetricDataset(
        run_id=run_id, key="awesome_metric", load_args={"step": 2}
    )

    assert metric_ds.load() == 0.3  # noqa: PLR2004


def test_mlflow_metric_dataset_load_last_given_step_if_duplicated():
    with mlflow.start_run():
        run_id = mlflow.active_run().info.run_id
        mlflow.log_metric(key="awesome_metric", value=0.1, step=0)
        mlflow.log_metric(key="awesome_metric", value=0.2, step=1)
        mlflow.log_metric(key="awesome_metric", value=0.3, step=2)
        mlflow.log_metric(key="awesome_metric", value=0.31, step=2)
        mlflow.log_metric(key="awesome_metric", value=0.32, step=2)
        mlflow.log_metric(key="awesome_metric", value=0.4, step=3)

    # overwrite is the default mode
    metric_ds = MlflowMetricDataset(
        run_id=run_id, key="awesome_metric", load_args={"step": 2}
    )

    assert metric_ds.load() == 0.32  # noqa: PLR2004


def test_mlflow_metric_dataset_logging_deactivation(mlflow_tracking_uri):
    metric_ds = MlflowMetricDataset(key="inactive_metric")
    metric_ds._logging_activated = False
    with mlflow.start_run():
        metric_ds.save(1)
        assert metric_ds._exists() is False


def test_mlflow_metric_logging_deactivation_is_bool():
    mlflow_metric_dataset = MlflowMetricDataset(key="hello")

    with pytest.raises(ValueError, match="_logging_activated must be a boolean"):
        mlflow_metric_dataset._logging_activated = "hello"


@pytest.mark.parametrize(
    "metadata",
    (
        None,
        {"description": "My awsome dataset"},
        {"string": "bbb", "int": 0},
    ),
)
def test_metric_dataset_with_metadata(tmp_path, metadata):
    mlflow_metric_dataset = MlflowMetricDataset(
        key="hello",
        metadata=metadata,
    )

    assert mlflow_metric_dataset.metadata == metadata

    # Metadata should not show in _describe
    assert "metadata" not in mlflow_metric_dataset._describe()


@pytest.mark.parametrize("mode", ["overwrite", "append"])
def test_mlflow_metric_dataset_save_fetches_the_history_once(
    mocker, mlflow_client, mode
):
    # the step is computed from the metric history: it must be fetched
    # with a single request, without checking the existence of the metric before
    get_run_spy = mocker.spy(MlflowClient, "get_run")
    get_metric_history_spy = mocker.spy(MlflowClient, "get_metric_history")
    metric_ds = MlflowMetricDataset(key="my_metric", save_args={"mode": mode})
    with mlflow.start_run():
        run_id = mlflow.active_run().info.run_id
        metric_ds.save(0.1)  # the metric does not exist yet
        metric_ds.save(0.2)

    assert get_run_spy.call_count == 0
    assert get_metric_history_spy.call_count == 2

    metric_history = mlflow_client.get_metric_history(run_id, "my_metric")
    expected_steps = [0, 0] if mode == "overwrite" else [0, 1]
    assert [(metric.step, metric.value) for metric in metric_history] == list(
        zip(expected_steps, [0.1, 0.2])
    )
