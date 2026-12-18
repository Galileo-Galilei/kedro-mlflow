from pathlib import Path
from tempfile import TemporaryDirectory

import logging
import pickle
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import PurePosixPath
from types import SimpleNamespace

import cloudpickle
import kedro
import mlflow
import numpy as np
import pandas as pd
import pytest
from kedro.io import AbstractDataset, DataCatalog, DatasetNotFoundError, MemoryDataset
from kedro.pipeline import Pipeline, node
from kedro_datasets.pandas import CSVDataset
from kedro_datasets.pickle import PickleDataset
from pytest_lazy_fixtures import lf
from sklearn.linear_model import LinearRegression

from kedro_mlflow.io.models import MlflowModelLocalFileSystemDataset
from kedro_mlflow.mlflow import KedroPipelineModel
from kedro_mlflow.mlflow.kedro_pipeline_model import (
    KEDRO_MLFLOW_FORMAT_VERSION,
    KedroPipelineModelError,
    _check_inference_datasets,
    _config_matches_dataset,
    _get_package_version,
    _get_resolved_config,
    _get_user_config,
    _is_builtin_config,
    _rebuild_catalog,
    _unwrap_mlflow_artifact_dataset,
)
from kedro_mlflow.pipeline import pipeline_ml_factory


@pytest.fixture
def tmp_folder():
    tmp_folder = TemporaryDirectory()
    return tmp_folder


def preprocess_fun(data):
    return data


def fit_encoder_fun(data):
    return 4


def apply_encoder_fun(encoder, data):
    return data * encoder


def train_fun(data):
    return 2


def train_fun_hyperparam(data, hyperparam):
    return 2


def predict_fun(model, data):
    return data * model


def predict_fun_with_metric(model, data):
    return data * model, "super_metric"


def predict_fun_return_nothing(model, data):
    pass


def remove_stopwords(data, stopwords):
    return data


def convert_probs_to_pred(data, threshold):
    return (data > threshold) * 1


@pytest.fixture
def pipeline_inference_dummy():
    pipeline_inference_dummy = Pipeline(
        [
            node(
                func=preprocess_fun,
                inputs="raw_data",
                outputs="data",
                tags=["training", "inference"],
            ),
            node(func=predict_fun, inputs=["model", "data"], outputs="predictions"),
        ]
    )
    return pipeline_inference_dummy


@pytest.fixture
def pipeline_inference_with_intermediary_artifacts():
    pipeline_inference_with_intermediary_artifacts = Pipeline(
        [
            node(
                func=preprocess_fun,
                inputs="raw_data",
                outputs="data",
                tags=["training", "inference"],
            ),
            node(
                func=apply_encoder_fun,
                inputs=["encoder", "data"],
                outputs="encoded_data",
                tags=["training", "inference"],
            ),
            node(
                func=predict_fun,
                inputs=["model", "encoded_data"],
                outputs="predictions",
                tags=["inference"],
            ),
        ]
    )
    return pipeline_inference_with_intermediary_artifacts


@pytest.fixture
def pipeline_inference_with_inputs_artifacts():
    pipeline_inference_with_inputs_artifacts = Pipeline(
        [
            node(
                func=remove_stopwords,
                inputs=dict(data="data", stopwords="stopwords_from_nltk"),
                outputs="cleaned_data",
                tags=["training", "inference"],
            ),
            node(
                func=predict_fun,
                inputs=["model", "cleaned_data"],
                outputs="predictions",
                tags=["inference"],
            ),
        ]
    )
    return pipeline_inference_with_inputs_artifacts


@pytest.fixture
def pipeline_inference_with_parameters():
    pipeline_inference_with_parameters = Pipeline(
        [
            # almost the same that previsously but stopwords are parameters
            # this is a shared parameter between inference and training
            node(
                func=remove_stopwords,
                inputs=dict(data="data", stopwords="params:stopwords"),
                outputs="cleaned_data",
                tags=["training", "inference"],
            ),
            node(
                func=predict_fun,
                inputs=["model", "cleaned_data"],
                outputs="predicted_probs",
                tags=["inference"],
            ),
            # this time, there is a parameter only for the inference pipeline
            node(
                func=convert_probs_to_pred,
                inputs=["predicted_probs", "params:threshold"],
                outputs="predictions",
                tags=["inference"],
            ),
        ]
    )

    return pipeline_inference_with_parameters


@pytest.fixture
def catalog_with_encoder(tmp_path):
    catalog_with_encoder = DataCatalog(
        {
            "raw_data": MemoryDataset(),
            "data": MemoryDataset(),
            "encoder": PickleDataset(
                filepath=(tmp_path / "encoder.pkl").resolve().as_posix()
            ),
            "model": PickleDataset(
                filepath=(tmp_path / "model.pkl").resolve().as_posix()
            ),
        }
    )
    return catalog_with_encoder


@pytest.fixture
def catalog_with_stopwords(tmp_path):
    catalog_with_stopwords = DataCatalog(
        {
            "data": MemoryDataset(),
            "cleaned_data": MemoryDataset(),
            "stopwords_from_nltk": PickleDataset(
                filepath=(tmp_path / "stopwords.pkl").resolve().as_posix()
            ),
            "model": PickleDataset(
                filepath=(tmp_path / "model.pkl").resolve().as_posix()
            ),
        }
    )
    return catalog_with_stopwords


@pytest.fixture
def catalog_with_parameters(tmp_path):
    catalog_with_parameters = DataCatalog(
        {
            "data": MemoryDataset(),
            "cleaned_data": MemoryDataset(),
            "params:stopwords": MemoryDataset(["Hello", "Hi"]),
            "params:penalty": MemoryDataset(0),
            "model": PickleDataset(
                filepath=(tmp_path / "model.pkl").resolve().as_posix()
            ),
            "params:threshold": MemoryDataset(0.5),
        }
    )
    return catalog_with_parameters


@pytest.fixture
def pipeline_ml_obj():
    def preprocess_fun(data):
        return data

    def fit_fun(data):
        return 2

    def predict_fun(model, data):
        return data * model

    full_pipeline = Pipeline(
        [
            node(
                func=preprocess_fun,
                inputs="raw_data",
                outputs="data",
                tags=["inference", "training"],
            ),
            node(func=fit_fun, inputs="data", outputs="model", tags=["training"]),
            node(
                func=predict_fun,
                inputs=["data", "model"],
                outputs="predictions",
                tags=["inference"],
            ),
        ]
    )

    pipeline_ml_obj = pipeline_ml_factory(
        training=full_pipeline.only_nodes_with_tags("training"),
        inference=full_pipeline.only_nodes_with_tags("inference"),
        input_name="raw_data",
    )

    return pipeline_ml_obj


@pytest.fixture
def dummy_catalog(tmp_path):
    dummy_catalog = DataCatalog(
        {
            "raw_data": MemoryDataset(),
            "data": MemoryDataset(),
            "model": PickleDataset(
                filepath=(tmp_path / "model.pkl").resolve().as_posix()
            ),
        }
    )
    return dummy_catalog


@pytest.mark.parametrize(
    "folder_name", ["folder", "folder with spaces", "folder_with_accent_é"]
)
def test_kedro_pipeline_model_logged_with_input_example_infers_signature(
    tmp_path, tracking_uri, pipeline_inference_dummy, folder_name
):
    # mlflow validates the input example at logging time with the "file://" uris
    # of the artifacts, where spaces and non-ascii characters are percent-encoded
    catalog = DataCatalog(
        {
            "raw_data": MemoryDataset(),
            "data": MemoryDataset(),
            "model": PickleDataset(
                filepath=(tmp_path / folder_name / "model.pkl").as_posix()
            ),
        }
    )
    catalog["model"].save(2)  # emulate model fitting
    kedro_model = KedroPipelineModel(
        pipeline=pipeline_inference_dummy, catalog=catalog, input_name="raw_data"
    )

    mlflow.set_tracking_uri(tracking_uri)
    with mlflow.start_run():
        model_info = mlflow.pyfunc.log_model(
            name="model",
            python_model=kedro_model,
            artifacts=kedro_model.extract_pipeline_artifacts(),
            input_example=pd.DataFrame({"a": [1, 2]}),
        )

    assert model_info.signature is not None
    loaded_model = mlflow.pyfunc.load_model(model_info.model_uri)
    assert loaded_model.predict(pd.DataFrame({"a": [1, 2]})).equals(
        pd.DataFrame({"a": [2, 4]})
    )


@pytest.mark.parametrize(
    "copy_mode,expected",
    [
        (None, {"raw_data": None, "data": None, "model": None}),
        ("assign", {"raw_data": "assign", "data": "assign", "model": "assign"}),
        ("deepcopy", {"raw_data": "deepcopy", "data": "deepcopy", "model": "deepcopy"}),
        ({"model": "assign"}, {"raw_data": None, "data": None, "model": "assign"}),
    ],
)
def test_model_packaging_with_copy_mode(
    tmp_path,
    tracking_uri,
    tmp_folder,
    pipeline_inference_dummy,
    dummy_catalog,
    copy_mode,
    expected,
):
    dummy_catalog["model"].save(2)  # emulate model fitting

    kedro_model = KedroPipelineModel(
        pipeline=pipeline_inference_dummy,
        catalog=dummy_catalog,
        copy_mode=copy_mode,
        input_name="raw_data",
    )

    artifacts = kedro_model.extract_pipeline_artifacts()

    mlflow.set_tracking_uri(tracking_uri)
    with mlflow.start_run():
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=kedro_model,
            artifacts=artifacts,
            conda_env={"python": "3.10.0", "dependencies": ["kedro==0.18.11"]},
        )
        run_id = mlflow.active_run().info.run_id

    loaded_model = mlflow.pyfunc.load_model(model_uri=f"runs:/{run_id}/model")

    # first assertion: prediction works
    assert loaded_model.predict(1) == 2  # noqa: PLR2004

    # second assertion: copy_mode works

    python_model = loaded_model._model_impl.python_model
    assert python_model.copy_mode == expected
    # the preloaded artifacts use the copy mode of the model
    assert python_model._preloaded_datasets["model"]._copy_mode == expected["model"]


def test_kedro_pipeline_model_with_wrong_copy_mode_type(
    pipeline_inference_dummy, dummy_catalog
):
    with pytest.raises(TypeError, match="'copy_mode' must be a 'str' or a 'dict'"):
        KedroPipelineModel(
            pipeline=pipeline_inference_dummy,
            catalog=dummy_catalog,
            copy_mode=1346,
            input_name="raw_data",
        )


# should very likely add tests to see what happens when the artifacts
# are incorrect
# incomplete
# contains no input_name
# some memory datasets inside the catalog are persisted?


def test_model_packaging_too_many_artifacts(
    tmp_path, tracking_uri, pipeline_inference_dummy
):
    catalog = DataCatalog(
        {
            "raw_data": PickleDataset(
                filepath=(tmp_path / "raw_data.pkl").resolve().as_posix()
            ),
            "data": MemoryDataset(),
            "model": PickleDataset(
                filepath=(tmp_path / "model.pkl").resolve().as_posix()
            ),
        }
    )

    catalog["raw_data"].save(1)  # emulate input on disk
    catalog["model"].save(2)  # emulate model fitting

    # the input is persisted
    artifacts = {
        name: Path(dataset._filepath.as_posix())
        .resolve()
        .as_uri()  # weird bug when directly converting PurePosixPath to windows: it is considered as relative
        for name, dataset in catalog.items()
        if not isinstance(dataset, MemoryDataset)
    }

    kedro_model = KedroPipelineModel(
        pipeline=pipeline_inference_dummy, catalog=catalog, input_name="raw_data"
    )

    mlflow.set_tracking_uri(tracking_uri)

    with pytest.raises(
        ValueError, match="Provided artifacts do not match catalog entries"
    ):
        # before mlflow 2.21, this block could be outside the pytest.raises context manager
        # but for mlflow>=2.21, there is a check of the example made at logging time, so
        # the error is raised at logging time instead of loading time
        with mlflow.start_run():
            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=kedro_model,
                artifacts=artifacts,
                conda_env={"python": "3.10.0", "dependencies": ["kedro==0.18.11"]},
            )
            run_id = mlflow.active_run().info.run_id
        mlflow.pyfunc.load_model(
            model_uri=(Path(r"runs:/") / run_id / "model").as_posix()
        )


def test_model_packaging_missing_artifacts(
    tmp_path, tracking_uri, pipeline_inference_dummy
):
    catalog = DataCatalog(
        {
            "raw_data": MemoryDataset(),
            "data": MemoryDataset(),
            "model": PickleDataset(
                filepath=(tmp_path / "model.pkl").resolve().as_posix()
            ),
        }
    )

    catalog["model"].save(2)  # emulate model fitting

    kedro_model = KedroPipelineModel(
        pipeline=pipeline_inference_dummy, catalog=catalog, input_name="raw_data"
    )

    mlflow.set_tracking_uri(tracking_uri)

    with pytest.raises(
        ValueError, match="Provided artifacts do not match catalog entries"
    ):
        # before mlflow 2.21, this block could be outside the pytest.raises context manager
        # but for mlflow>=2.21, there is a check of the example made at logging time, so
        # the error is raised at logging time instead of loading time
        with mlflow.start_run():
            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=kedro_model,
                artifacts={
                    "bad_model_name": Path(catalog["model"]._filepath.as_posix())
                    .resolve()
                    .as_uri()
                },  # correct path, but wrong catalog name
                conda_env={"python": "3.10.0", "dependencies": ["kedro==0.18.11"]},
            )
            run_id = mlflow.active_run().info.run_id
        mlflow.pyfunc.load_model(
            model_uri=(Path(r"runs:/") / run_id / "model").as_posix()
        )


def test_kedro_pipeline_ml_loading_deepcopiable_catalog(
    tmp_path, tracking_uri, tmp_folder
):
    # create pipelien and catalog. The training will not be triggered
    def fit_fun(data):
        pass

    def predict_fun(model, data):
        return model.predict(data)

    training_pipeline = Pipeline([node(func=fit_fun, inputs="data", outputs="model")])

    inference_pipeline = Pipeline(
        [
            node(func=predict_fun, inputs=["model", "data"], outputs="predictions"),
        ]
    )

    ml_pipeline = pipeline_ml_factory(
        training=training_pipeline,
        inference=inference_pipeline,
        input_name="data",
    )

    # emulate training by creating the model manually
    model_dataset = MlflowModelLocalFileSystemDataset(
        filepath=(tmp_path / "model.pkl").resolve().as_posix(), flavor="mlflow.sklearn"
    )

    data = pd.DataFrame(
        data=[
            [1, 2],
            [3, 4],
        ],
        columns=["a", "b"],
    )
    labels = [4, 6]
    linreg = LinearRegression()
    linreg.fit(data, labels)
    model_dataset.save(linreg)

    # check that mlflow loading is ok
    catalog = DataCatalog({"data": MemoryDataset(), "model": model_dataset})

    kedro_model = KedroPipelineModel(
        pipeline=ml_pipeline, catalog=catalog, input_name=ml_pipeline.input_name
    )
    artifacts = kedro_model.extract_pipeline_artifacts()

    mlflow.set_tracking_uri(tracking_uri)

    with mlflow.start_run():
        mlflow.pyfunc.log_model(
            artifact_path="model", python_model=kedro_model, artifacts=artifacts
        )
        run_id = mlflow.active_run().info.run_id

    loaded_model = mlflow.pyfunc.load_model(
        model_uri=(Path(r"runs:/") / run_id / "model").as_posix()
    )
    loaded_model.predict(data) == [4.0, 6.0]


# filtering that remove the degree of freedom constraints should fail
@pytest.mark.parametrize(
    "pipeline,catalog,input_name,result",
    [
        (
            lf("pipeline_inference_dummy"),
            lf("dummy_catalog"),
            "raw_data",
            {"raw_data", "model"},
        ),
        (
            lf("pipeline_inference_with_intermediary_artifacts"),
            lf("catalog_with_encoder"),
            "raw_data",
            {"raw_data", "model", "encoder"},
        ),
        (
            lf("pipeline_inference_with_inputs_artifacts"),
            lf("catalog_with_stopwords"),
            "data",
            {"data", "model", "stopwords_from_nltk"},
        ),
        (
            lf("pipeline_inference_with_parameters"),
            lf("catalog_with_parameters"),
            "data",
            {
                "data",
                "model",
                "params:stopwords",
                "params:threshold",
            },
        ),
    ],
)
def test_catalog_extraction(pipeline, catalog, input_name, result):
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=pipeline, catalog=catalog, input_name=input_name
    )
    filtered_catalog = kedro_pipeline_model.initial_catalog
    assert set(filtered_catalog.keys()) == result


def test_catalog_extraction_missing_inference_input(pipeline_inference_dummy):
    catalog = DataCatalog({"raw_data": MemoryDataset(), "data": MemoryDataset()})
    # "model" is missing in the catalog
    with pytest.raises(
        DatasetNotFoundError,
        match="Dataset 'model' not found in the catalog",
    ):
        KedroPipelineModel(
            pipeline=pipeline_inference_dummy,
            catalog=catalog,
            input_name="raw_data",
        )


def test_catalog_extraction_unpersisted_inference_input(pipeline_inference_dummy):
    catalog = DataCatalog(
        {"raw_data": MemoryDataset(), "data": MemoryDataset(), "model": MemoryDataset()}
    )

    # "model" is a MemoryDataset in the catalog
    with pytest.raises(
        KedroPipelineModelError,
        match="The datasets of the training pipeline must be persisted locally",
    ):
        KedroPipelineModel(
            pipeline=pipeline_inference_dummy,
            catalog=catalog,
            input_name="raw_data",
        )


@pytest.mark.parametrize(
    "pipeline,catalog,input_name,result",
    [
        (
            lf("pipeline_inference_dummy"),
            lf("dummy_catalog"),
            "raw_data",
            pd.DataFrame([1, 2, 3]),
        ),
        (
            lf("pipeline_inference_with_intermediary_artifacts"),
            lf("catalog_with_encoder"),
            "raw_data",
            pd.DataFrame([1, 2, 3]),
        ),
        (
            lf("pipeline_inference_with_inputs_artifacts"),
            lf("catalog_with_stopwords"),
            "data",
            pd.DataFrame([1, 2, 3]),
        ),
        (
            lf("pipeline_inference_with_parameters"),
            lf("catalog_with_parameters"),
            "data",
            pd.DataFrame([0, 1, 1]),
        ),
    ],
)
def test_kedro_pipeline_model_save_and_load(
    tmp_path, pipeline, catalog, input_name, result
):
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=pipeline, catalog=catalog, input_name=input_name
    )
    # emulate artifacts persistence
    for ds in catalog.values():
        if hasattr(ds, "_filepath") is not None:
            ds.save(1)

    artifacts = kedro_pipeline_model.extract_pipeline_artifacts()

    with mlflow.start_run():
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=kedro_pipeline_model,
            artifacts=artifacts,
        )
        run_id = mlflow.active_run().info.run_id

    loaded_model = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")

    data = pd.DataFrame([1, 2, 3])

    assert (loaded_model.predict(data) == result).all(axis=None)


def test_kedro_pipeline_model_too_many_outputs():
    catalog = DataCatalog(
        {
            "data": MemoryDataset(),
            "predictions": MemoryDataset(),
            "metrics": MemoryDataset(),
        }
    )

    def predict_and_evaluate(data):
        return 1, 1

    pipeline = Pipeline(
        [
            node(
                func=predict_and_evaluate,
                inputs={"data": "data"},
                outputs=["predictions", "metrics"],
            ),
        ]
    )

    with pytest.raises(ValueError, match="Pipeline must have one and only one output"):
        KedroPipelineModel(pipeline, catalog, input_name="data")


def _make_catalog_stale(catalog):
    # emulate a catalog pickled with an older kedro version:
    # private attributes added in newer kedro versions (e.g. "validation_enabled"
    # in kedro==1.6.0, "_inject_validated" in kedro==1.8.0) are missing
    # from the pickled __dict__, see https://github.com/Galileo-Galilei/kedro-mlflow/issues/694
    for attr in list(vars(catalog)):
        if attr != "_datasets":
            delattr(catalog, attr)


def _legacy_loaded_catalog(kedro_pipeline_model):
    # the runtime catalog that kedro-mlflow<2.1.0 pickled with the model
    return DataCatalog(
        {
            name: MemoryDataset(copy_mode=copy_mode)
            for name, copy_mode in kedro_pipeline_model.copy_mode.items()
        }
    )


def _legacy_state(kedro_pipeline_model):
    state = kedro_pipeline_model.__dict__.copy()
    # these attributes did not exist in kedro-mlflow<2.1.0
    state.pop("_preloaded_datasets", None)
    state.pop("max_concurrency", None)
    state.pop("_concurrency_limiter", None)
    state.setdefault("loaded_catalog", _legacy_loaded_catalog(kedro_pipeline_model))
    return state


@contextmanager
def legacy_pickling():
    """Pickle KedroPipelineModel like kedro-mlflow<2.1.0 did, i.e. with its raw
    ``__dict__`` (including the kedro ``DataCatalog`` objects)."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(KedroPipelineModel, "__getstate__", _legacy_state)
        yield


@pytest.mark.parametrize(
    "pipeline,catalog,input_name,result",
    [
        (
            lf("pipeline_inference_dummy"),
            lf("dummy_catalog"),
            "raw_data",
            pd.DataFrame([1, 2, 3]),
        ),
        (
            lf("pipeline_inference_with_parameters"),
            lf("catalog_with_parameters"),
            "data",
            pd.DataFrame([0, 1, 1]),
        ),
    ],
)
def test_kedro_pipeline_model_load_legacy_model_pickled_with_older_kedro(
    tmp_path, pipeline, catalog, input_name, result
):
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=pipeline, catalog=catalog, input_name=input_name
    )
    # emulate artifacts persistence
    for ds in catalog.values():
        if hasattr(ds, "_filepath") is not None:
            ds.save(1)

    artifacts = kedro_pipeline_model.extract_pipeline_artifacts()
    # models logged with kedro-mlflow<2.1.0 also logged parameters as pickle artifacts
    for name in pipeline.inputs():
        if name.startswith("params:"):
            param_path = tmp_path / f"params_{name[7:]}.pkl"
            PickleDataset(filepath=param_path.as_posix()).save(catalog.load(name))
            artifacts[name] = param_path.as_uri()

    _make_catalog_stale(kedro_pipeline_model.initial_catalog)
    kedro_pipeline_model.loaded_catalog = _legacy_loaded_catalog(kedro_pipeline_model)
    _make_catalog_stale(kedro_pipeline_model.loaded_catalog)

    model_path = (tmp_path / "model").as_posix()
    with legacy_pickling():
        mlflow.pyfunc.save_model(
            path=model_path,
            python_model=kedro_pipeline_model,
            artifacts=artifacts,
        )

    loaded_model = mlflow.pyfunc.load_model(model_path)

    data = pd.DataFrame([1, 2, 3])

    assert (loaded_model.predict(data) == result).all(axis=None)


def test_kedro_pipeline_model_legacy_unpickling_rebuilds_catalogs(
    pipeline_inference_dummy, dummy_catalog
):
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=pipeline_inference_dummy,
        catalog=dummy_catalog,
        input_name="raw_data",
    )
    _make_catalog_stale(kedro_pipeline_model.initial_catalog)
    # this attribute did not exist in kedro-mlflow<2.1.0
    del kedro_pipeline_model._dataset_configs

    with legacy_pickling():
        pickled_model = cloudpickle.dumps(kedro_pipeline_model)
    unpickled_model = cloudpickle.loads(pickled_model)

    # the rebuilt catalog is a fully functional DataCatalog of the installed kedro version
    for attr in vars(DataCatalog()):
        assert hasattr(unpickled_model.initial_catalog, attr)
    assert set(unpickled_model.initial_catalog.keys()) == {"raw_data", "model"}
    # the legacy runtime catalog is dropped, the artifacts are loaded in load_context
    assert "loaded_catalog" not in vars(unpickled_model)
    assert unpickled_model._preloaded_datasets == {}

    # a legacy model can be pickled again with the new format
    repickled_model = cloudpickle.loads(cloudpickle.dumps(unpickled_model))
    assert set(repickled_model.initial_catalog.keys()) == {"raw_data", "model"}
    assert "model" in repickled_model._dataset_configs


def test_kedro_pipeline_model_legacy_unpickling_unrecoverable_catalog(
    pipeline_inference_dummy, dummy_catalog
):
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=pipeline_inference_dummy,
        catalog=dummy_catalog,
        input_name="raw_data",
    )
    delattr(kedro_pipeline_model.initial_catalog, "_datasets")
    with legacy_pickling():
        pickled_model = cloudpickle.dumps(kedro_pipeline_model)

    with pytest.raises(KedroPipelineModelError, match="retrain the model"):
        cloudpickle.loads(pickled_model)


@pytest.mark.parametrize("not_a_catalog", [None, {"a": MemoryDataset()}])
def test_rebuild_catalog_returns_non_catalog_objects_unchanged(not_a_catalog):
    assert _rebuild_catalog(not_a_catalog) is not_a_catalog


def _pickled_state(kedro_pipeline_model):
    # the state actually stored in the mlflow model
    return pickle.loads(pickle.dumps(kedro_pipeline_model.__getstate__()))


def _contains_kedro_catalog(obj):
    if isinstance(obj, DataCatalog):
        return True
    if isinstance(obj, dict):
        return any(_contains_kedro_catalog(v) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return any(_contains_kedro_catalog(v) for v in obj)
    return False


def test_kedro_pipeline_model_state_contains_no_catalog(
    pipeline_inference_with_parameters, catalog_with_parameters
):
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=pipeline_inference_with_parameters,
        catalog=catalog_with_parameters,
        input_name="data",
    )
    state = kedro_pipeline_model.__getstate__()

    assert not _contains_kedro_catalog(state)
    assert "initial_catalog" not in state
    assert "loaded_catalog" not in state
    assert "_preloaded_datasets" not in state
    assert state["kedro_mlflow_format_version"] == KEDRO_MLFLOW_FORMAT_VERSION
    assert state["kedro_version"] == kedro.__version__
    assert state["kedro_datasets_version"] is not None
    assert state["params"] == {
        "params:stopwords": ["Hello", "Hi"],
        "params:threshold": 0.5,
    }
    assert state["pickled_datasets"] == {}
    assert state["catalog_config"]["model"]["type"] == (
        "kedro_datasets.pickle.pickle_dataset.PickleDataset"
    )


def test_kedro_pipeline_model_params_keep_exact_types(tmp_path):
    catalog = DataCatalog(
        {
            "data": MemoryDataset(),
            "params:my_tuple": MemoryDataset((1, 2)),
            "params:my_array": MemoryDataset(np.array([1.0, 2.0])),
        }
    )
    pipeline = Pipeline(
        [
            node(
                func=lambda data, my_tuple, my_array: data,
                inputs=["data", "params:my_tuple", "params:my_array"],
                outputs="predictions",
            )
        ]
    )
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=pipeline, catalog=catalog, input_name="data"
    )
    unpickled_model = cloudpickle.loads(cloudpickle.dumps(kedro_pipeline_model))

    assert unpickled_model.initial_catalog.load("params:my_tuple") == (1, 2)
    my_array = unpickled_model.initial_catalog.load("params:my_array")
    assert isinstance(my_array, np.ndarray)
    assert (my_array == np.array([1.0, 2.0])).all()


def test_kedro_pipeline_model_no_params_artifacts(
    tmp_path, pipeline_inference_with_parameters, catalog_with_parameters
):
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=pipeline_inference_with_parameters,
        catalog=catalog_with_parameters,
        input_name="data",
    )
    artifacts = kedro_pipeline_model.extract_pipeline_artifacts()
    assert set(artifacts.keys()) == {"model"}
    assert list(tmp_path.rglob("params_*.pkl")) == []


def test_kedro_pipeline_model_uses_user_config(tmp_path):
    model_path = (tmp_path / "model.pkl").as_posix()
    catalog = DataCatalog.from_config(
        {
            "model": {"type": "pickle.PickleDataset", "filepath": model_path},
            "{name}_encoder": {
                "type": "pickle.PickleDataset",
                "filepath": (tmp_path / "{name}.pkl").as_posix(),
                "backend": "pickle",
            },
        }
    )
    catalog["data"] = MemoryDataset()
    pipeline = Pipeline(
        [
            node(
                func=lambda model, encoder, data: data,
                inputs=["model", "my_encoder", "data"],
                outputs="predictions",
            )
        ]
    )
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=pipeline, catalog=catalog, input_name="data"
    )
    state = kedro_pipeline_model.__getstate__()

    # the configuration as written by the user, not the resolved one
    assert state["catalog_config"]["model"] == {
        "type": "pickle.PickleDataset",
        "filepath": model_path,
    }
    # dataset factories are resolved
    assert state["catalog_config"]["my_encoder"] == {
        "type": "pickle.PickleDataset",
        "filepath": (tmp_path / "my.pkl").as_posix(),
        "backend": "pickle",
    }


def test_kedro_pipeline_model_user_config_overridden_by_another_class(tmp_path):
    catalog = DataCatalog.from_config(
        {"model": {"type": "pickle.PickleDataset", "filepath": "model.pkl"}}
    )
    # e.g. a hook which replaces the dataset after the catalog creation
    catalog["model"] = CSVDataset(filepath=(tmp_path / "model.csv").as_posix())
    catalog["data"] = MemoryDataset()
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=Pipeline(
            [node(predict_fun, inputs=["model", "data"], outputs="predictions")]
        ),
        catalog=catalog,
        input_name="data",
    )
    config = kedro_pipeline_model.__getstate__()["catalog_config"]["model"]
    assert config["type"] == "kedro_datasets.pandas.csv_dataset.CSVDataset"


def test_kedro_pipeline_model_unwraps_mlflow_artifact_dataset(tmp_path, mlflow_client):
    model_path = (tmp_path / "model.pkl").as_posix()
    catalog = DataCatalog.from_config(
        {
            "model": {
                "type": "kedro_mlflow.io.artifacts.MlflowArtifactDataset",
                "dataset": {"type": "pickle.PickleDataset", "filepath": model_path},
            },
        }
    )
    catalog["data"] = MemoryDataset()
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=Pipeline(
            [node(predict_fun, inputs=["model", "data"], outputs="predictions")]
        ),
        catalog=catalog,
        input_name="data",
    )
    # the wrapper only logs on save: the model only needs the wrapped dataset
    state = kedro_pipeline_model.__getstate__()
    assert state["catalog_config"]["model"] == {
        "type": "pickle.PickleDataset",
        "filepath": model_path,
    }
    assert state["pickled_datasets"] == {}

    with mlflow.start_run():  # MlflowArtifactDataset logs the model in a run
        catalog.save("model", 2)
    mlflow_model_path = (tmp_path / "mlflow_model").as_posix()
    mlflow.pyfunc.save_model(
        path=mlflow_model_path,
        python_model=kedro_pipeline_model,
        artifacts=kedro_pipeline_model.extract_pipeline_artifacts(),
    )
    loaded_model = mlflow.pyfunc.load_model(mlflow_model_path)
    assert (loaded_model.predict(pd.DataFrame([1, 2])) == pd.DataFrame([2, 4])).all(
        axis=None
    )


def test_kedro_pipeline_model_credentials_are_not_stored(tmp_path, caplog):
    catalog = DataCatalog.from_config(
        {
            "model": {
                "type": "pickle.PickleDataset",
                "filepath": (tmp_path / "model.pkl").as_posix(),
                "credentials": "my_creds",
            }
        },
        credentials={"my_creds": {"anon": True}},
    )
    catalog["data"] = MemoryDataset()
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=Pipeline(
            [node(predict_fun, inputs=["model", "data"], outputs="predictions")]
        ),
        catalog=catalog,
        input_name="data",
    )
    state = kedro_pipeline_model.__getstate__()
    assert "credentials" not in state["catalog_config"]["model"]
    assert "The credentials of the dataset 'model' are not stored" in caplog.text


class DatasetWithObject(AbstractDataset):
    def __init__(self, filepath, obj=None):
        self._filepath = PurePosixPath(filepath)
        self.obj = obj

    def load(self):
        with open(self._filepath) as f:
            return int(f.read())

    def save(self, data):
        with open(self._filepath, "w") as f:
            f.write(str(data))

    def _describe(self):
        return {"filepath": self._filepath}


class NotABuiltin:
    pass


def test_kedro_pipeline_model_custom_dataset_config(tmp_path):
    dataset = DatasetWithObject(filepath=(tmp_path / "model.txt").as_posix())
    catalog = DataCatalog({"model": dataset, "data": MemoryDataset()})
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=Pipeline(
            [node(predict_fun, inputs=["model", "data"], outputs="predictions")]
        ),
        catalog=catalog,
        input_name="data",
    )
    state = kedro_pipeline_model.__getstate__()
    # custom datasets do not need to implement anything to be serialised as config
    assert state["catalog_config"]["model"]["type"].endswith(".DatasetWithObject")
    assert state["pickled_datasets"] == {}


def test_kedro_pipeline_model_pickle_fallback(tmp_path, caplog):
    dataset = DatasetWithObject(
        filepath=(tmp_path / "model.txt").as_posix(), obj=NotABuiltin()
    )
    dataset.save(2)
    catalog = DataCatalog({"model": dataset, "data": MemoryDataset()})
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=Pipeline(
            [node(predict_fun, inputs=["model", "data"], outputs="predictions")]
        ),
        catalog=catalog,
        input_name="data",
    )
    assert "The dataset 'model' cannot be described" in caplog.text

    state = kedro_pipeline_model.__getstate__()
    assert "model" not in state["catalog_config"]
    assert set(state["pickled_datasets"].keys()) == {"model"}

    model_path = (tmp_path / "mlflow_model").as_posix()
    mlflow.pyfunc.save_model(
        path=model_path,
        python_model=kedro_pipeline_model,
        artifacts=kedro_pipeline_model.extract_pipeline_artifacts(),
    )
    loaded_model = mlflow.pyfunc.load_model(model_path)
    assert (loaded_model.predict(pd.DataFrame([1, 2])) == pd.DataFrame([2, 4])).all(
        axis=None
    )


def test_kedro_pipeline_model_survives_catalog_internal_changes(
    tmp_path, monkeypatch, pipeline_inference_with_parameters, catalog_with_parameters
):
    # emulate a kedro upgrade between logging and loading: the private
    # attributes of the pickled DataCatalog would not match the new class
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=pipeline_inference_with_parameters,
        catalog=catalog_with_parameters,
        input_name="data",
    )
    catalog_with_parameters.save("model", 1)
    model_path = (tmp_path / "mlflow_model").as_posix()
    mlflow.pyfunc.save_model(
        path=model_path,
        python_model=kedro_pipeline_model,
        artifacts=kedro_pipeline_model.extract_pipeline_artifacts(),
    )

    original_init = DataCatalog.__init__

    def new_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._a_new_private_attribute = True

    monkeypatch.setattr(DataCatalog, "__init__", new_init)
    monkeypatch.setattr(
        DataCatalog,
        "__getitem__",
        lambda self, key: (self._a_new_private_attribute, self.get(key))[1],
    )

    loaded_model = mlflow.pyfunc.load_model(model_path)
    # model=1, threshold=0.5
    assert (
        loaded_model.predict(pd.DataFrame([0, 1, 2])) == pd.DataFrame([0, 1, 1])
    ).all(axis=None)


def test_kedro_pipeline_model_logged_with_a_newer_format(
    pipeline_inference_dummy, dummy_catalog
):
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=pipeline_inference_dummy,
        catalog=dummy_catalog,
        input_name="raw_data",
    )
    state = kedro_pipeline_model.__getstate__()
    state["kedro_mlflow_format_version"] = KEDRO_MLFLOW_FORMAT_VERSION + 1

    with pytest.raises(KedroPipelineModelError, match="upgrade kedro-mlflow"):
        KedroPipelineModel.__new__(KedroPipelineModel).__setstate__(state)


def test_kedro_pipeline_model_repickling_keeps_format(
    pipeline_inference_with_parameters, catalog_with_parameters
):
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=pipeline_inference_with_parameters,
        catalog=catalog_with_parameters,
        input_name="data",
    )
    once = cloudpickle.loads(cloudpickle.dumps(kedro_pipeline_model))
    twice = cloudpickle.loads(cloudpickle.dumps(once))
    assert (
        _pickled_state(twice)["catalog_config"]
        == (_pickled_state(kedro_pipeline_model)["catalog_config"])
    )
    assert twice._logged_with_versions["kedro"] == kedro.__version__


def test_get_package_version_of_missing_package():
    assert _get_package_version("not-an-installed-package-for-sure") is None


@pytest.mark.parametrize(
    "value,expected",
    [
        ({"a": [1, 2.0, (True, None)], "b": {"c": "d"}}, True),
        ({"a": [1, NotABuiltin()]}, False),
        ({1: "non string key"}, False),
        (NotABuiltin(), False),
    ],
)
def test_is_builtin_config(value, expected):
    assert _is_builtin_config(value) is expected


class CustomCatalog(DataCatalog):
    """A custom catalog (DATA_CATALOG_CLASS) with its own config_resolver"""

    @property
    def config_resolver(self):
        raise NotImplementedError("No config resolver in this custom catalog")


@pytest.mark.parametrize(
    "catalog",
    [object(), CustomCatalog({"model": MemoryDataset()})],
)
def test_get_user_config_without_kedro_config_resolver(catalog):
    assert _get_user_config(catalog, "model") is None


def test_kedro_pipeline_model_with_custom_catalog(tmp_path):
    catalog = CustomCatalog(
        {
            "model": PickleDataset(filepath=(tmp_path / "model.pkl").as_posix()),
            "data": MemoryDataset(),
        }
    )
    catalog.save("model", 2)
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=Pipeline(
            [node(predict_fun, inputs=["model", "data"], outputs="predictions")]
        ),
        catalog=catalog,
        input_name="data",
    )
    # the resolved config is used, and the model catalog is a kedro DataCatalog
    state = kedro_pipeline_model.__getstate__()
    assert state["catalog_config"]["model"]["type"] == (
        "kedro_datasets.pickle.pickle_dataset.PickleDataset"
    )
    mlflow_model_path = (tmp_path / "mlflow_model").as_posix()
    mlflow.pyfunc.save_model(
        path=mlflow_model_path,
        python_model=kedro_pipeline_model,
        artifacts=kedro_pipeline_model.extract_pipeline_artifacts(),
    )
    loaded_model = mlflow.pyfunc.load_model(mlflow_model_path)
    assert type(loaded_model.unwrap_python_model().initial_catalog) is DataCatalog
    assert (loaded_model.predict(pd.DataFrame([1, 2])) == pd.DataFrame([2, 4])).all(
        axis=None
    )


def test_get_resolved_config_of_a_non_dataset():
    assert _get_resolved_config("model", object()) is None


def test_unwrap_unknown_dataset_type():
    config = {"type": "not_a_module.NotADataset"}
    assert _unwrap_mlflow_artifact_dataset(config) is config


def test_config_matches_dataset_unknown_type():
    assert not _config_matches_dataset(
        {"type": "not_a_module.NotADataset"}, MemoryDataset()
    )


def predict_fun_with_threshold(model, data, threshold):
    return data * model > threshold


@pytest.mark.parametrize("declare_model_as_memory_dataset", [False, True])
def test_check_inference_datasets_unpersisted_dataset(declare_model_as_memory_dataset):
    # an undeclared dataset becomes a MemoryDataset when the pipeline runs
    catalog = DataCatalog({"data": MemoryDataset()})
    if declare_model_as_memory_dataset:
        catalog["model"] = MemoryDataset()
    with pytest.raises(
        KedroPipelineModelError, match="Dataset 'model' is not persisted currently"
    ):
        _check_inference_datasets(
            pipeline=Pipeline(
                [node(predict_fun, inputs=["model", "data"], outputs="predictions")]
            ),
            catalog=catalog,
            input_name="data",
        )


def test_check_inference_datasets_valid_catalog(tmp_path, caplog):
    # the input and the parameters do not need to be persisted,
    # and the datasets factories are resolved
    catalog = DataCatalog.from_config(
        {
            "{name}_model": {
                "type": "pickle.PickleDataset",
                "filepath": (tmp_path / "{name}.pkl").as_posix(),
            }
        }
    )
    _check_inference_datasets(
        pipeline=Pipeline(
            [
                node(
                    predict_fun_with_threshold,
                    inputs=["my_model", "data", "params:threshold"],
                    outputs="predictions",
                )
            ]
        ),
        catalog=catalog,
        input_name="data",
    )
    assert not [
        record for record in caplog.records if record.levelno >= logging.WARNING
    ]


def test_check_inference_datasets_warnings(tmp_path, caplog):
    catalog = DataCatalog.from_config(
        {
            "model": {
                "type": "pickle.PickleDataset",
                "filepath": (tmp_path / "model.pkl").as_posix(),
                "credentials": "my_creds",
            }
        },
        credentials={"my_creds": {"anon": True}},
    )
    catalog["other_model"] = DatasetWithObject(
        filepath=(tmp_path / "other_model.txt").as_posix(), obj=NotABuiltin()
    )
    _check_inference_datasets(
        pipeline=Pipeline(
            [
                node(
                    predict_fun_with_threshold,
                    inputs=["model", "data", "other_model"],
                    outputs="predictions",
                )
            ]
        ),
        catalog=catalog,
        input_name="data",
    )
    assert "The credentials of the dataset 'model' are not stored" in caplog.text
    assert "The dataset 'other_model' cannot be described" in caplog.text
    assert (
        "declare the dataset in the 'catalog.yml' with builtin arguments only"
        in caplog.text
    )


class FailingCatalog(DataCatalog):
    def __getitem__(self, key):
        raise RuntimeError("Unexpected error")


def test_check_inference_datasets_never_fails_on_unexpected_errors(
    tmp_path, mocker, caplog
):
    pipeline = Pipeline(
        [node(predict_fun, inputs=["model", "data"], outputs="predictions")]
    )
    caplog.set_level(logging.DEBUG, logger="kedro_mlflow.mlflow.kedro_pipeline_model")

    # the dataset cannot be retrieved
    _check_inference_datasets(
        pipeline=pipeline,
        catalog=FailingCatalog({"model": MemoryDataset()}),
        input_name="data",
    )
    assert "Unexpected error" in caplog.text
    caplog.clear()

    # the dataset configuration cannot be computed
    mocker.patch(
        "kedro_mlflow.mlflow.kedro_pipeline_model._get_dataset_config",
        side_effect=RuntimeError("Another unexpected error"),
    )
    _check_inference_datasets(
        pipeline=pipeline,
        catalog=DataCatalog(
            {"model": PickleDataset(filepath=(tmp_path / "model.pkl").as_posix())}
        ),
        input_name="data",
    )
    assert "Another unexpected error" in caplog.text


# Predictions share the preloaded artifacts and are isolated from each other
# https://github.com/Galileo-Galilei/kedro-mlflow/issues/753


def _loaded_kedro_pipeline_model(
    pipeline, catalog, input_name, model_config=None, **kwargs
):
    # what mlflow does when it loads the model, without logging it
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=pipeline, catalog=catalog, input_name=input_name, **kwargs
    )
    kedro_pipeline_model.load_context(
        SimpleNamespace(
            artifacts=kedro_pipeline_model.extract_pipeline_artifacts(),
            model_config=model_config,
        )
    )
    return kedro_pipeline_model


def add_threshold(data, threshold):
    return data.assign(threshold=threshold)


@pytest.fixture
def model_with_runtime_param():
    catalog = DataCatalog(
        {"data": MemoryDataset(), "params:threshold": MemoryDataset(0.5)}
    )
    pipeline = Pipeline(
        [node(add_threshold, inputs=["data", "params:threshold"], outputs="output")]
    )
    return _loaded_kedro_pipeline_model(pipeline, catalog, input_name="data")


def test_kedro_pipeline_model_runtime_params_are_not_persisted(
    model_with_runtime_param,
):
    data = pd.DataFrame({"a": [1]})
    predictions = model_with_runtime_param.predict(
        context=None, model_input=data, params={"threshold": 0.9}
    )
    assert predictions["threshold"].tolist() == [0.9]

    # the next call without params uses the default value again
    predictions = model_with_runtime_param.predict(context=None, model_input=data)
    assert predictions["threshold"].tolist() == [0.5]
    preloaded_datasets = model_with_runtime_param._preloaded_datasets
    assert set(preloaded_datasets) == {"params:threshold"}
    assert preloaded_datasets["params:threshold"].load() == 0.5  # noqa: PLR2004


def test_kedro_pipeline_model_predict_does_not_mutate_params(
    model_with_runtime_param,
):
    params = {"threshold": 0.9, "runner": "SequentialRunner"}
    model_with_runtime_param.predict(
        context=None, model_input=pd.DataFrame({"a": [1]}), params=params
    )
    assert params == {"threshold": 0.9, "runner": "SequentialRunner"}


def test_kedro_pipeline_model_unknown_runtime_param(model_with_runtime_param):
    with pytest.raises(
        DatasetNotFoundError, match="'params:unknown' is not a parameter"
    ):
        model_with_runtime_param.predict(
            context=None, model_input=pd.DataFrame({"a": [1]}), params={"unknown": 1}
        )


def test_kedro_pipeline_model_concurrent_predictions_are_isolated():
    # e.g. a FastAPI app which runs sync endpoints in a pool of 40 threads:
    # all the predictions wait for each other inside the pipeline, so they run
    # at the same time with their own input, intermediate dataset and parameter
    nb_predictions = 8
    barrier = threading.Barrier(nb_predictions, timeout=10)

    def wait_for_other_predictions(data):
        barrier.wait()
        return data

    catalog = DataCatalog(
        {"data": MemoryDataset(), "params:threshold": MemoryDataset(0.5)}
    )
    pipeline = Pipeline(
        [
            node(add_threshold, inputs=["data", "params:threshold"], outputs="inter"),
            node(wait_for_other_predictions, inputs="inter", outputs="output"),
        ]
    )
    kedro_pipeline_model = _loaded_kedro_pipeline_model(
        pipeline, catalog, input_name="data"
    )

    def predict(i):
        return kedro_pipeline_model.predict(
            context=None,
            model_input=pd.DataFrame({"a": [i]}),
            params={"threshold": i / 10},
        )

    with ThreadPoolExecutor(nb_predictions) as executor:
        predictions = list(executor.map(predict, range(nb_predictions)))

    for i, prediction in enumerate(predictions):
        assert prediction.to_dict("list") == {"a": [i], "threshold": [i / 10]}


def return_model(model, data):
    return model


def append_to_model(model, data):
    model.append(data)
    return len(model)


@pytest.fixture
def catalog_with_list_model(tmp_path):
    catalog = DataCatalog(
        {
            "data": MemoryDataset(),
            "model": PickleDataset(filepath=(tmp_path / "model.pkl").as_posix()),
        }
    )
    catalog.save("model", [0])
    return catalog


def test_kedro_pipeline_model_shares_artifacts_between_predictions(
    catalog_with_list_model,
):
    models_seen_by_the_node = []

    def record_model(model, data):
        models_seen_by_the_node.append(model)
        return data

    kedro_pipeline_model = _loaded_kedro_pipeline_model(
        Pipeline([node(record_model, inputs=["model", "data"], outputs="output")]),
        catalog_with_list_model,
        input_name="data",
    )
    kedro_pipeline_model.predict(context=None, model_input=1)
    kedro_pipeline_model.predict(context=None, model_input=2)

    preloaded_model = kedro_pipeline_model._preloaded_datasets["model"].load()
    assert preloaded_model == [0]
    assert all(model is preloaded_model for model in models_seen_by_the_node)


@pytest.mark.parametrize(
    "copy_mode,expected_lengths",
    [
        # the artifact is shared: a modification is visible to the next predictions
        ("assign", [2, 3]),
        # each prediction works on its own copy of the artifact
        ("deepcopy", [2, 2]),
    ],
)
def test_kedro_pipeline_model_artifact_modified_by_a_node(
    catalog_with_list_model, copy_mode, expected_lengths
):
    kedro_pipeline_model = _loaded_kedro_pipeline_model(
        Pipeline([node(append_to_model, inputs=["model", "data"], outputs="output")]),
        catalog_with_list_model,
        input_name="data",
        copy_mode={"model": copy_mode},
    )
    lengths = [
        kedro_pipeline_model.predict(context=None, model_input=i) for i in range(2)
    ]
    assert lengths == expected_lengths


def first_weight(model, data):
    return model[0] + data


def test_kedro_pipeline_model_predict_does_not_copy_artifacts(tmp_path):
    big_array = np.ones(50 * 2**20 // 8)  # 50 MB
    catalog = DataCatalog(
        {
            "data": MemoryDataset(),
            "model": PickleDataset(filepath=(tmp_path / "model.pkl").as_posix()),
        }
    )
    catalog.save("model", big_array)
    kedro_pipeline_model = _loaded_kedro_pipeline_model(
        Pipeline([node(first_weight, inputs=["model", "data"], outputs="output")]),
        catalog,
        input_name="data",
    )

    tracemalloc.start()
    try:
        kedro_pipeline_model.predict(context=None, model_input=0)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # a copy of the artifact would allocate 50 MB
    assert peak < 5 * 2**20


@pytest.mark.parametrize(
    "copy_mode,warns",
    [("assign", False), ("deepcopy", True), (None, True)],
)
def test_kedro_pipeline_model_warns_when_artifacts_are_deep_copied(
    catalog_with_list_model, caplog, copy_mode, warns
):
    # with copy_mode=None, kedro infers "deepcopy" for a list
    with caplog.at_level(logging.WARNING):
        _loaded_kedro_pipeline_model(
            Pipeline([node(return_model, inputs=["model", "data"], outputs="output")]),
            catalog_with_list_model,
            input_name="data",
            copy_mode=copy_mode,
        )
    warned = "The artifact 'model' is deep copied each time" in caplog.text
    assert warned is warns
    if warns:
        assert "kpm_kwargs={'copy_mode': 'assign'}" in caplog.text


# Option to limit the number of concurrent predictions, e.g. for an inference
# pipeline which is not thread-safe, see
# https://github.com/Galileo-Galilei/kedro-mlflow/issues/753


def timed_prediction(data):
    start = time.perf_counter()
    time.sleep(0.05)
    return pd.DataFrame({"start": [start], "end": [time.perf_counter()]})


@pytest.fixture
def timed_pipeline():
    return Pipeline([node(timed_prediction, inputs="data", outputs="output")])


def _max_concurrent_predictions(predict, nb_predictions=16):
    def run(i):
        return predict(pd.DataFrame({"a": [i]}))

    with ThreadPoolExecutor(nb_predictions) as executor:
        predictions = pd.concat(executor.map(run, range(nb_predictions)))

    events = sorted(
        [(end, -1) for end in predictions["end"]]
        + [(start, 1) for start in predictions["start"]]
    )
    running, max_running = 0, 0
    for _, change in events:
        running += change
        max_running = max(max_running, running)
    return max_running


@pytest.mark.parametrize("max_concurrency", [1, 3])
def test_kedro_pipeline_model_max_concurrency(timed_pipeline, max_concurrency):
    kedro_pipeline_model = _loaded_kedro_pipeline_model(
        timed_pipeline,
        DataCatalog({"data": MemoryDataset()}),
        input_name="data",
        max_concurrency=max_concurrency,
    )

    max_running = _max_concurrent_predictions(
        lambda data: kedro_pipeline_model.predict(context=None, model_input=data)
    )
    assert 1 <= max_running <= max_concurrency


@pytest.mark.parametrize(
    "logged_max_concurrency,logged_model_config,loaded_model_config",
    [
        # the value given to the model is saved with it
        (1, None, None),
        # the value of the mlflow model_config overrides it when the model is loaded
        (None, {"max_concurrency": None}, {"max_concurrency": 1}),
    ],
)
def test_kedro_pipeline_model_max_concurrency_save_and_load(
    tmp_path,
    timed_pipeline,
    logged_max_concurrency,
    logged_model_config,
    loaded_model_config,
):
    kedro_pipeline_model = KedroPipelineModel(
        pipeline=timed_pipeline,
        catalog=DataCatalog({"data": MemoryDataset()}),
        input_name="data",
        max_concurrency=logged_max_concurrency,
    )
    mlflow.pyfunc.save_model(
        tmp_path / "model",
        python_model=kedro_pipeline_model,
        artifacts=kedro_pipeline_model.extract_pipeline_artifacts(),
        model_config=logged_model_config,
    )
    loaded_model = mlflow.pyfunc.load_model(
        tmp_path / "model", model_config=loaded_model_config
    )

    assert _max_concurrent_predictions(loaded_model.predict) == 1


def test_kedro_pipeline_model_with_max_concurrency_can_be_logged_again(
    tmp_path, timed_pipeline
):
    # e.g. a model loaded from the registry, then logged in another experiment
    loaded_model = _loaded_kedro_pipeline_model(
        timed_pipeline,
        DataCatalog({"data": MemoryDataset()}),
        input_name="data",
        max_concurrency=1,
    )
    mlflow.pyfunc.save_model(tmp_path / "model", python_model=loaded_model)

    reloaded_model = mlflow.pyfunc.load_model(tmp_path / "model")
    assert _max_concurrent_predictions(reloaded_model.predict) == 1


@pytest.mark.parametrize(
    "max_concurrency,model_config",
    [
        (0, None),
        (None, {"max_concurrency": "1"}),
    ],
)
def test_kedro_pipeline_model_invalid_max_concurrency(
    timed_pipeline, max_concurrency, model_config
):
    with pytest.raises(KedroPipelineModelError, match="'max_concurrency' must be None"):
        _loaded_kedro_pipeline_model(
            timed_pipeline,
            DataCatalog({"data": MemoryDataset()}),
            input_name="data",
            max_concurrency=max_concurrency,
            model_config=model_config,
        )
