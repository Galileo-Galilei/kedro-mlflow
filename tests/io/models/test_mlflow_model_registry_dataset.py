import warnings

import mlflow
import pytest
from kedro.io.core import DatasetError
from mlflow import MlflowClient
from sklearn.tree import DecisionTreeClassifier

from kedro_mlflow.io.models import MlflowModelRegistryDataset


def test_mlflow_model_registry_save_not_implemented(tmp_path):
    ml_ds = MlflowModelRegistryDataset(model_name="demo_model")
    with pytest.raises(
        DatasetError,
        match=r"The 'save' method is not implemented for MlflowModelRegistryDataset",
    ):
        ml_ds.save(DecisionTreeClassifier())


def test_mlflow_model_registry_alias_and_stage_or_version_fails(tmp_path):
    with pytest.raises(
        DatasetError,
        match=r"You cannot specify 'alias' and 'stage_or_version' simultaneously",
    ):
        MlflowModelRegistryDataset(
            model_name="demo_model", alias="my_alias", stage_or_version="my_stage"
        )


@pytest.mark.parametrize("stage", ["Production", "staging", "Archived", "None"])
def test_mlflow_model_registry_stage_is_deprecated(stage):
    with pytest.warns(FutureWarning, match="Loading a registered model by stage"):
        MlflowModelRegistryDataset(model_name="demo_model", stage_or_version=stage)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(stage_or_version=1),
        dict(stage_or_version="2"),
        dict(stage_or_version="latest"),
        dict(alias="champion"),
    ],
)
def test_mlflow_model_registry_version_or_alias_is_not_deprecated(kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        MlflowModelRegistryDataset(model_name="demo_model", **kwargs)


def test_mlflow_model_registry_logs_run_id(caplog, tmp_path, monkeypatch):
    # we must change the working directory because when
    # using mlflow with a local database tracking, the artifacts
    # are stored in a relative mlruns/ folder so we need to have
    # the same working directory that the one of the tracking uri
    monkeypatch.chdir(tmp_path)
    tracking_and_registry_uri = r"sqlite:///" + (tmp_path / "mlruns3.db").as_posix()
    mlflow.set_tracking_uri(tracking_and_registry_uri)
    mlflow.set_registry_uri(tracking_and_registry_uri)

    # setup: we train 2 version of a model under a single
    #  registered model and stage the 2nd one
    run_ids = {}
    for i in range(2):
        with mlflow.start_run():
            model = DecisionTreeClassifier()
            mlflow.sklearn.log_model(
                model, artifact_path="demo_model", registered_model_name="demo_model"
            )
            run_ids[i + 1] = mlflow.active_run().info.run_id

    # case 1: no version is provided, we take the last one

    ml_ds = MlflowModelRegistryDataset(model_name="demo_model", stage_or_version=1)
    ml_ds.load()

    # caplog.text, caplog.messages, caplog.records are all empty ???, but th stderr will show them
    assert run_ids[1] in caplog.text

    # case 2: a stage is provided, we take the last model with this stage
    ml_ds = MlflowModelRegistryDataset(
        model_name="demo_model", stage_or_version="latest"
    )
    ml_ds._load()

    assert run_ids[2] in caplog.text


def test_mlflow_model_registry_load_given_stage_or_version(tmp_path, monkeypatch):
    # we must change the working directory because when
    # using mlflow with a local database tracking, the artifacts
    # are stored in a relative mlruns/ folder so we need to have
    # the same working directory that the one of the tracking uri
    monkeypatch.chdir(tmp_path)
    tracking_and_registry_uri = r"sqlite:///" + (tmp_path / "mlruns3.db").as_posix()
    mlflow.set_tracking_uri(tracking_and_registry_uri)
    mlflow.set_registry_uri(tracking_and_registry_uri)

    # setup: we train 3 version of a model under a single
    #  registered model and stage the 2nd one
    runs = {}
    for i in range(3):
        with mlflow.start_run():
            model = DecisionTreeClassifier()
            mlflow.sklearn.log_model(
                model, artifact_path="demo_model", registered_model_name="demo_model"
            )
            runs[i + 1] = mlflow.active_run().info.run_id

    client = MlflowClient(
        tracking_uri=tracking_and_registry_uri, registry_uri=tracking_and_registry_uri
    )
    client.transition_model_version_stage(name="demo_model", version=2, stage="Staging")

    # case 1: no version is provided, we take the last one
    ml_ds = MlflowModelRegistryDataset(model_name="demo_model")
    loaded_model = ml_ds.load()
    assert loaded_model.metadata.run_id == runs[3]

    # case 2: a stage is provided, we take the last model with this stage
    with pytest.warns(FutureWarning, match="Loading a registered model by stage"):
        ml_ds = MlflowModelRegistryDataset(
            model_name="demo_model", stage_or_version="staging"
        )
    loaded_model = ml_ds.load()
    assert loaded_model.metadata.run_id == runs[2]

    # case 3: a version is provided, we take the associated model
    ml_ds = MlflowModelRegistryDataset(model_name="demo_model", stage_or_version="1")
    loaded_model = ml_ds.load()
    assert loaded_model.metadata.run_id == runs[1]


def test_mlflow_model_registry_load_given_alias(tmp_path, monkeypatch):
    # we must change the working directory because when
    # using mlflow with a local database tracking, the artifacts
    # are stored in a relative mlruns/ folder so we need to have
    # the same working directory that the one of the tracking uri
    monkeypatch.chdir(tmp_path)
    tracking_and_registry_uri = r"sqlite:///" + (tmp_path / "mlruns4.db").as_posix()
    mlflow.set_tracking_uri(tracking_and_registry_uri)
    mlflow.set_registry_uri(tracking_and_registry_uri)

    # setup: we train 3 version of a model under a single
    #  registered model and alias the 2nd one
    runs = {}
    for i in range(2):
        with mlflow.start_run():
            model = DecisionTreeClassifier()
            mlflow.sklearn.log_model(
                model, artifact_path="demo_model", registered_model_name="demo_model"
            )
            runs[i + 1] = mlflow.active_run().info.run_id

    client = MlflowClient(
        tracking_uri=tracking_and_registry_uri, registry_uri=tracking_and_registry_uri
    )
    client.set_registered_model_alias(name="demo_model", alias="champion", version=1)

    # case 2: an alias is provided, we take the last model with this stage
    ml_ds = MlflowModelRegistryDataset(model_name="demo_model", alias="champion")
    loaded_model = ml_ds.load()
    assert loaded_model.metadata.run_id == runs[1]


@pytest.mark.parametrize(
    "metadata",
    (
        None,
        {"description": "My awsome dataset"},
        {"string": "bbb", "int": 0},
    ),
)
def test_metrics_history_dataset_with_metadata(tmp_path, metadata):
    mlflow_model_ds = MlflowModelRegistryDataset(
        model_name="demo_model",
        metadata=metadata,
    )

    assert mlflow_model_ds.metadata == metadata

    # Metadata should not show in _describe
    assert "metadata" not in mlflow_model_ds._describe()
