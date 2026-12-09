import mlflow
import pytest
from kedro.framework.project import _ProjectPipelines
from kedro.framework.session import KedroSession
from kedro.framework.startup import bootstrap_project
from kedro.pipeline import Pipeline, node
from kedro.runner import SequentialRunner, ThreadRunner
from mlflow.entities import RunStatus
from mlflow.tracking import MlflowClient


def _open_nested_run_and_fail(x):
    # a run opened by the user inside the node must be closed by the hook too
    mlflow.start_run(nested=True)
    raise ValueError("Let's make this pipeline fail")


def _close_all_runs_and_fail(x):
    # leaves no active run in the thread of the node:
    # with SequentialRunner, it is the thread where on_pipeline_error is called
    while mlflow.active_run():
        mlflow.end_run()
    raise ValueError("Let's make this pipeline fail")


@pytest.fixture
def mock_failing_pipeline(mocker, request):
    failing_func = request.param

    def useless_node():
        return "nothing"

    def mocked_register_pipelines():
        # several independent nodes before the failing one,
        # so that ThreadRunner actually runs nodes in different threads
        failing_pipeline = Pipeline(
            [
                node(func=useless_node, inputs=None, outputs="fake_output1"),
                node(func=useless_node, inputs=None, outputs="fake_output2"),
                node(func=useless_node, inputs=None, outputs="fake_output3"),
                node(func=failing_func, inputs="fake_output3", outputs="fake_output"),
            ]
        )
        return {"__default__": failing_pipeline}

    mocker.patch.object(
        _ProjectPipelines,
        "_get_pipelines_registry_callable",
        return_value=mocked_register_pipelines,
    )


@pytest.mark.parametrize(
    "mock_failing_pipeline",
    [_open_nested_run_and_fail, _close_all_runs_and_fail],
    indirect=True,
)
@pytest.mark.parametrize("runner", [SequentialRunner, ThreadRunner])
def test_on_pipeline_error_marks_run_as_failed(
    kedro_project_with_mlflow_conf, mock_failing_pipeline, runner
):
    tracking_uri = (
        "sqlite:///" + (kedro_project_with_mlflow_conf / "mlflow.db").as_posix()
    )

    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()
        # the original error must be raised, not an error from the hook (#645)
        with pytest.raises(ValueError, match="Let's make this pipeline fail"):
            session.run(runner=runner())

    mlflow_client = MlflowClient(tracking_uri)
    experiment = mlflow_client.get_experiment_by_name(
        context.mlflow.tracking.experiment.name
    )
    # the nested run opened in a node is a child: keep only the pipeline run
    pipeline_runs = [
        run
        for run in mlflow_client.search_runs(experiment.experiment_id)
        if "mlflow.parentRunId" not in run.data.tags
    ]

    assert mlflow.active_run() is None  # the run must have been closed
    assert len(pipeline_runs) == 1
    assert pipeline_runs[0].info.status == RunStatus.to_string(RunStatus.FAILED)


@pytest.mark.parametrize(
    "mock_failing_pipeline",
    [_open_nested_run_and_fail, _close_all_runs_and_fail],
    indirect=True,
)
@pytest.mark.parametrize("runner", [SequentialRunner, ThreadRunner])
def test_on_pipeline_error_does_not_close_already_active_run(
    kedro_project_with_mlflow_conf, mock_failing_pipeline, runner
):
    # e.g. a run opened by an orchestrator in the same process before "kedro run"
    tracking_uri = (
        "sqlite:///" + (kedro_project_with_mlflow_conf / "mlflow.db").as_posix()
    )
    mlflow.set_tracking_uri(tracking_uri)
    already_active_run_id = mlflow.start_run().info.run_id

    try:
        bootstrap_project(kedro_project_with_mlflow_conf)
        with KedroSession.create(
            project_path=kedro_project_with_mlflow_conf
        ) as session:
            # the original error must be raised, not an error from the hook
            with pytest.raises(ValueError, match="Let's make this pipeline fail"):
                session.run(runner=runner())

        run_status = (
            MlflowClient(tracking_uri).get_run(already_active_run_id).info.status
        )
        # the run is owned by the caller: kedro-mlflow must not terminate it
        assert run_status != RunStatus.to_string(RunStatus.FAILED)
    finally:
        while mlflow.active_run():
            mlflow.end_run()
