import sys

import mlflow
import pandas as pd
import pytest
from kedro.framework.hooks import _create_hook_manager
from kedro.framework.hooks.manager import _register_hooks
from kedro.framework.session import KedroSession
from kedro.framework.startup import bootstrap_project
from kedro.io import DataCatalog, MemoryDataset
from kedro.pipeline import Pipeline, node, pipeline
from kedro.runner import SequentialRunner
from kedro_datasets.pickle import PickleDataset
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from pytest_lazy_fixtures import lf

from kedro_mlflow.framework.hooks.mlflow_hook import MlflowHook
from kedro_mlflow.mlflow.kedro_pipeline_model import KedroPipelineModelError
from kedro_mlflow.pipeline import pipeline_ml_factory
from kedro_mlflow.pipeline.pipeline_ml import PipelineML


@pytest.fixture
def env_from_dict():
    python_version = ".".join(
        [
            str(sys.version_info.major),
            str(sys.version_info.minor),
            str(sys.version_info.micro),
        ]
    )
    env_from_dict = dict(python=python_version, dependencies=["pandas>=1.0.0,<2.0.0"])
    return env_from_dict


@pytest.fixture(autouse=True)
def mocked_logging(mocker):
    # Disable logging.config.dictConfig in KedroSession._setup_logging as
    # it changes logging.config and affects other unit tests
    return mocker.patch("logging.config.dictConfig")


@pytest.fixture
def dummy_pipeline():
    def preprocess_fun(data):
        return data

    def train_fun(data, param):
        return 1

    def predict_fun(model, data):
        return data * model

    dummy_pipeline = Pipeline(
        [
            node(
                func=preprocess_fun,
                inputs="raw_data",
                outputs="data",
                tags=["training", "inference"],
            ),
            node(
                func=train_fun,
                inputs=["data", "params:unused_param"],
                outputs="model",
                tags=["training"],
            ),
            node(
                func=predict_fun,
                inputs=["model", "data"],
                outputs="predictions",
                tags=["inference"],
            ),
        ]
    )
    return dummy_pipeline


@pytest.fixture
def dummy_pipeline_ml(dummy_pipeline, env_from_dict):
    dummy_pipeline_ml = pipeline_ml_factory(
        training=dummy_pipeline.only_nodes_with_tags("training"),
        inference=dummy_pipeline.only_nodes_with_tags("inference"),
        input_name="raw_data",
        log_model_kwargs={"conda_env": env_from_dict, "name": "model"},
    )
    return dummy_pipeline_ml


@pytest.fixture
def dummy_catalog(tmp_path):
    dummy_catalog = DataCatalog(
        {
            "raw_data": MemoryDataset(pd.DataFrame(data=[1], columns=["a"])),
            "params:unused_param": MemoryDataset("blah"),
            "data": MemoryDataset(),
            "model": PickleDataset(filepath=(tmp_path / "model.csv").as_posix()),
        }
    )
    return dummy_catalog


@pytest.fixture
def pipeline_ml_with_parameters():
    def remove_stopwords(data, stopwords):
        return data

    def train_fun_hyperparam(data, hyperparam):
        return 1

    def predict_fun(model, data):
        return data * model

    def convert_probs_to_pred(data, threshold):
        return (data > threshold) * 1

    full_pipeline = Pipeline(
        [
            # almost the same that previsously but stopwords are parameters
            # this is a shared parameter between inference and training22
            node(
                func=remove_stopwords,
                inputs=dict(data="data", stopwords="params:stopwords"),
                outputs="cleaned_data",
                tags=["training", "inference"],
            ),
            # parameters in training pipeline, should not be persisted
            node(
                func=train_fun_hyperparam,
                inputs=["cleaned_data", "params:penalty"],
                outputs="model",
                tags=["training"],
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
    pipeline_ml_with_parameters = pipeline_ml_factory(
        training=full_pipeline.only_nodes_with_tags("training"),
        inference=full_pipeline.only_nodes_with_tags("inference"),
        input_name="data",
        log_model_kwargs=dict(
            conda_env=dict(python="3.10.0", dependencies=["kedro==0.18.11"])
        ),
    )
    return pipeline_ml_with_parameters


@pytest.fixture
def catalog_with_parameters(kedro_project_with_mlflow_conf):
    catalog_with_parameters = DataCatalog(
        {
            "data": MemoryDataset(pd.DataFrame(data=[0.5], columns=["a"])),
            "cleaned_data": MemoryDataset(),
            "params:stopwords": MemoryDataset(["Hello", "Hi"]),
            "params:penalty": MemoryDataset(0.1),
            "model": PickleDataset(
                filepath=(
                    kedro_project_with_mlflow_conf / "data" / "model.csv"
                ).as_posix()
            ),
            "params:threshold": MemoryDataset(0.5),
        }
    )
    return catalog_with_parameters


@pytest.fixture
def dummy_signature(dummy_catalog, dummy_pipeline_ml):
    input_data = dummy_catalog.load(dummy_pipeline_ml.input_name)
    params_dict = {
        key: dummy_catalog.load(key)
        for key in dummy_pipeline_ml.inference.inputs()
        if key.startswith("params:")
    }
    dummy_signature = infer_signature(
        model_input=input_data, params={**params_dict, "runner": "SequentialRunner"}
    )
    return dummy_signature


@pytest.fixture
def dummy_run_params(tmp_path):
    dummy_run_params = {
        "project_path": tmp_path.as_posix(),
        "env": "local",
        "kedro_version": "0.16.0",
        "tags": [],
        "from_nodes": [],
        "to_nodes": [],
        "node_names": [],
        "from_inputs": [],
        "load_versions": [],
        "pipeline_name": "my_cool_pipeline",
        "extra_params": [],
    }
    return dummy_run_params


@pytest.fixture
def dummy_pipeline_dataset_factory():
    def create_data():
        return pd.DataFrame(data=[1], columns=["a"])

    def train_fun(data):
        return data * 2

    def predict_fun(model, data):
        return data * model

    dummy_pipeline = Pipeline(
        [
            node(
                func=create_data,
                inputs=None,
                outputs="data",
                tags=["training"],
            ),
            node(
                func=train_fun,
                inputs="data",
                outputs="model",
                tags=["training"],
            ),
            node(
                func=predict_fun,
                inputs=["model", "data"],
                outputs="predictions",
                tags=["inference"],
            ),
        ]
    )
    return dummy_pipeline


@pytest.fixture
def dummy_catalog_dataset_factory(tmp_path):
    dummy_catalog_ds_factory = DataCatalog.from_config(
        {
            "{namespace}.data": {
                "type": "pandas.CSVDataset",
                "filepath": (tmp_path / "data.csv").as_posix(),
            },
            "{namespace}.model": {
                "type": "pandas.CSVDataset",
                "filepath": (tmp_path / "model.csv").as_posix(),
            },
        }
    )
    return dummy_catalog_ds_factory


@pytest.mark.parametrize(
    "pipeline_to_run",
    [
        (lf("dummy_pipeline")),
        (lf("dummy_pipeline_ml")),
    ],
)
def test_mlflow_hook_save_pipeline_ml_as_model(
    kedro_project_with_mlflow_conf,
    pipeline_to_run,
    dummy_catalog,
    dummy_run_params,
):
    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()  # triggers conf setup

        # config_with_base_mlflow_conf is a conftest fixture
        mlflow_hook = MlflowHook()
        mlflow_hook.after_context_created(context)  # setup mlflow config
        runner = SequentialRunner()
        mlflow_hook.after_catalog_created(
            catalog=dummy_catalog,
            # `after_catalog_created` is not using any of below arguments,
            # so we are setting them to empty values.
            conf_catalog={},
            conf_creds={},
            parameters={},
            save_version="",
            load_versions="",
        )
        mlflow_hook.before_pipeline_run(
            run_params=dummy_run_params, pipeline=pipeline_to_run, catalog=dummy_catalog
        )
        run_id = mlflow.active_run().info.run_id

        hook_manager = _create_hook_manager()
        _register_hooks(hook_manager, (mlflow_hook,))
        runner.run(pipeline_to_run, dummy_catalog, hook_manager)
        mlflow_hook.after_pipeline_run(
            run_params=dummy_run_params, pipeline=pipeline_to_run, catalog=dummy_catalog
        )

        # test : parameters should have been logged
        mlflow_client = MlflowClient(context.mlflow.server.mlflow_tracking_uri)
        loaded_run = mlflow_client.get_run(run_id)

        # all run_params are recorded as tags
        for k, v in dummy_run_params.items():
            if v:
                assert loaded_run.data.tags[k] == str(v)

        # params are not recorded because we don't have MlflowHook here
        # and the model should not be logged when it is not a PipelineML
        # in mlflow 3, models are no longer artifacts of the run but either inputs or puputs
        if isinstance(pipeline_to_run, PipelineML):
            assert len(loaded_run.outputs.model_outputs) == 1
        else:
            assert len(loaded_run.outputs.model_outputs) == 0

        if isinstance(pipeline_to_run, PipelineML):
            trained_model = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")

            assert trained_model.metadata.signature.to_dict() == {
                "inputs": '[{"type": "long", "name": "a", "required": true}]',
                "outputs": None,
                "params": '[{"name": "runner", "default": "SequentialRunner", "shape": null, "type": "string"}]',
            }


@pytest.mark.parametrize(
    "copy_mode,expected",
    [
        (None, {"raw_data": None, "data": None, "model": None}),
        ("assign", {"raw_data": "assign", "data": "assign", "model": "assign"}),
        ("deepcopy", {"raw_data": "deepcopy", "data": "deepcopy", "model": "deepcopy"}),
        ({"model": "assign"}, {"raw_data": None, "data": None, "model": "assign"}),
    ],
)
def test_mlflow_hook_save_pipeline_ml_with_copy_mode(
    kedro_project_with_mlflow_conf,
    dummy_pipeline_ml,
    dummy_catalog,
    dummy_run_params,
    copy_mode,
    expected,
):
    # config_with_base_mlflow_conf is a conftest fixture
    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()
        mlflow_hook = MlflowHook()
        runner = SequentialRunner()
        mlflow_hook.after_context_created(context)
        mlflow_hook.after_catalog_created(
            catalog=dummy_catalog,
            # `after_catalog_created` is not using any of arguments bellow,
            # so we are setting them to empty values.
            conf_catalog={},
            conf_creds={},
            parameters={},
            save_version="",
            load_versions="",
        )

        pipeline_to_run = pipeline_ml_factory(
            training=dummy_pipeline_ml.training,
            inference=dummy_pipeline_ml.inference,
            input_name=dummy_pipeline_ml.input_name,
            log_model_kwargs={
                "name": dummy_pipeline_ml.log_model_kwargs["name"],
                "conda_env": {"python": "3.10.0", "dependencies": ["kedro==0.18.11"]},
            },
            kpm_kwargs={
                "copy_mode": copy_mode,
            },
        )
        mlflow_hook.before_pipeline_run(
            run_params=dummy_run_params, pipeline=pipeline_to_run, catalog=dummy_catalog
        )
        run_id = mlflow.active_run().info.run_id
        hook_manager = _create_hook_manager()
        _register_hooks(hook_manager, (mlflow_hook,))
        runner.run(pipeline_to_run, dummy_catalog, hook_manager)
        mlflow_hook.after_pipeline_run(
            run_params=dummy_run_params, pipeline=pipeline_to_run, catalog=dummy_catalog
        )

        mlflow_tracking_uri = (
            "sqlite:///" + (kedro_project_with_mlflow_conf / "mlflow.db").as_posix()
        )
        mlflow.set_tracking_uri(mlflow_tracking_uri)

        loaded_model = mlflow.pyfunc.load_model(model_uri=f"runs:/{run_id}/model")

        assert loaded_model._model_impl.python_model.copy_mode == expected


@pytest.mark.parametrize(
    "kpm_kwargs,model_config,expected",
    [
        # always logged, so that it can be overridden when the model is loaded
        ({}, None, {"max_concurrency": None}),
        ({"max_concurrency": 1}, None, {"max_concurrency": 1}),
        # the model_config of the user is kept
        ({}, {"temperature": 0}, {"max_concurrency": None, "temperature": 0}),
        ({"max_concurrency": 1}, {"max_concurrency": 2}, {"max_concurrency": 2}),
    ],
)
def test_mlflow_hook_save_pipeline_ml_with_max_concurrency(
    kedro_project_with_mlflow_conf,
    dummy_pipeline_ml,
    dummy_catalog,
    dummy_run_params,
    kpm_kwargs,
    model_config,
    expected,
):
    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()
        mlflow_hook = MlflowHook()
        runner = SequentialRunner()
        mlflow_hook.after_context_created(context)
        mlflow_hook.after_catalog_created(
            catalog=dummy_catalog,
            conf_catalog={},
            conf_creds={},
            parameters={},
            save_version="",
            load_versions="",
        )

        log_model_kwargs = {
            "name": dummy_pipeline_ml.log_model_kwargs["name"],
            "conda_env": {"python": "3.10.0", "dependencies": ["kedro==0.18.11"]},
        }
        if model_config is not None:
            log_model_kwargs["model_config"] = model_config
        pipeline_to_run = pipeline_ml_factory(
            training=dummy_pipeline_ml.training,
            inference=dummy_pipeline_ml.inference,
            input_name=dummy_pipeline_ml.input_name,
            log_model_kwargs=log_model_kwargs,
            kpm_kwargs=kpm_kwargs,
        )
        mlflow_hook.before_pipeline_run(
            run_params=dummy_run_params, pipeline=pipeline_to_run, catalog=dummy_catalog
        )
        run_id = mlflow.active_run().info.run_id
        hook_manager = _create_hook_manager()
        _register_hooks(hook_manager, (mlflow_hook,))
        runner.run(pipeline_to_run, dummy_catalog, hook_manager)
        mlflow_hook.after_pipeline_run(
            run_params=dummy_run_params, pipeline=pipeline_to_run, catalog=dummy_catalog
        )

        mlflow.set_tracking_uri(
            "sqlite:///" + (kedro_project_with_mlflow_conf / "mlflow.db").as_posix()
        )
        loaded_model = mlflow.pyfunc.load_model(model_uri=f"runs:/{run_id}/model")

        assert loaded_model.model_config == expected


def test_mlflow_hook_save_pipeline_ml_with_default_copy_mode_assign(
    kedro_project_with_mlflow_conf,
    dummy_pipeline_ml,
    dummy_catalog,
    dummy_run_params,
):
    # config_with_base_mlflow_conf is a conftest fixture
    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()
        mlflow_hook = MlflowHook()
        runner = SequentialRunner()
        mlflow_hook.after_context_created(context)
        mlflow_hook.after_catalog_created(
            catalog=dummy_catalog,
            # `after_catalog_created` is not using any of arguments bellow,
            # so we are setting them to empty values.
            conf_catalog={},
            conf_creds={},
            parameters={},
            save_version="",
            load_versions="",
        )

        pipeline_to_run = pipeline_ml_factory(
            training=dummy_pipeline_ml.training,
            inference=dummy_pipeline_ml.inference,
            input_name=dummy_pipeline_ml.input_name,
            log_model_kwargs={
                "name": dummy_pipeline_ml.log_model_kwargs["name"],
                "conda_env": {"python": "3.10.0", "dependencies": ["kedro==0.18.11"]},
            },
        )
        mlflow_hook.before_pipeline_run(
            run_params=dummy_run_params, pipeline=pipeline_to_run, catalog=dummy_catalog
        )
        run_id = mlflow.active_run().info.run_id
        hook_manager = _create_hook_manager()
        _register_hooks(hook_manager, (mlflow_hook,))
        runner.run(pipeline_to_run, dummy_catalog, hook_manager)
        mlflow_hook.after_pipeline_run(
            run_params=dummy_run_params, pipeline=pipeline_to_run, catalog=dummy_catalog
        )

        mlflow_tracking_uri = (
            "sqlite:///" + (kedro_project_with_mlflow_conf / "mlflow.db").as_posix()
        )
        mlflow.set_tracking_uri(mlflow_tracking_uri)

        loaded_model = mlflow.pyfunc.load_model(model_uri=f"runs:/{run_id}/model")

        python_model = loaded_model._model_impl.python_model
        assert all(mode == "assign" for mode in python_model.copy_mode.values())
        assert all(
            ds._copy_mode == "assign"
            for ds in python_model._preloaded_datasets.values()
        )


def test_mlflow_hook_save_pipeline_ml_with_parameters(
    kedro_project_with_mlflow_conf,  # a fixture to be in a kedro project
    pipeline_ml_with_parameters,
    catalog_with_parameters,
    dummy_run_params,
):
    # config_with_base_mlflow_conf is a conftest fixture
    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()

        mlflow_hook = MlflowHook()
        mlflow_hook.after_context_created(context)

        runner = SequentialRunner()
        mlflow_hook.after_catalog_created(
            catalog=catalog_with_parameters,
            # `after_catalog_created` is not using any of arguments bellow,
            # so we are setting them to empty values.
            conf_catalog={},
            conf_creds={},
            parameters={},
            save_version="",
            load_versions="",
        )
        mlflow_hook.before_pipeline_run(
            run_params=dummy_run_params,
            pipeline=pipeline_ml_with_parameters,
            catalog=catalog_with_parameters,
        )
        hook_manager = _create_hook_manager()
        _register_hooks(hook_manager, (mlflow_hook,))
        runner.run(pipeline_ml_with_parameters, catalog_with_parameters, hook_manager)

        current_run_id = mlflow.active_run().info.run_id

        # This is what we want to test: model must be saved with the parameters
        mlflow_hook.after_pipeline_run(
            run_params=dummy_run_params,
            pipeline=pipeline_ml_with_parameters,
            catalog=catalog_with_parameters,
        )

        # the 2 parameters which are inputs of inference pipeline are stored
        # inside the model itself, not as pickled artifacts
        model = mlflow.pyfunc.load_model(f"runs:/{current_run_id}/model")
        assert set(
            model.metadata.to_dict()["flavors"]["python_function"]["artifacts"].keys()
        ) == {"model"}
        assert set(model.unwrap_python_model().initial_catalog.keys()) == {
            "model",
            "params:stopwords",
            "params:threshold",
            "data",
        }

        # the model should be loadable and predict() should work (this tests KedroPipelineModel)
        assert model.predict(pd.DataFrame(data=[1], columns=["a"])).values[0][0] == 1


@pytest.mark.parametrize(
    "model_signature,expected_signature",
    (
        [None, None],
        ["auto", lf("dummy_signature")],
        [
            lf("dummy_signature"),
            lf("dummy_signature"),
        ],
    ),
)
def test_mlflow_hook_save_pipeline_ml_with_signature(
    kedro_project_with_mlflow_conf,
    env_from_dict,
    dummy_pipeline,
    dummy_catalog,
    dummy_run_params,
    model_signature,
    expected_signature,
):
    # config_with_base_mlflow_conf is a conftest fixture
    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        mlflow_hook = MlflowHook()
        runner = SequentialRunner()

        pipeline_to_run = pipeline_ml_factory(
            training=dummy_pipeline.only_nodes_with_tags("training"),
            inference=dummy_pipeline.only_nodes_with_tags("inference"),
            input_name="raw_data",
            log_model_kwargs={
                "conda_env": env_from_dict,
                "signature": model_signature,
            },
        )

        context = session.load_context()
        mlflow_hook.after_context_created(context)
        mlflow_hook.after_catalog_created(
            catalog=dummy_catalog,
            # `after_catalog_created` is not using any of arguments bellow,
            # so we are setting them to empty values.
            conf_catalog={},
            conf_creds={},
            parameters={},
            save_version="",
            load_versions="",
        )
        mlflow_hook.before_pipeline_run(
            run_params=dummy_run_params, pipeline=pipeline_to_run, catalog=dummy_catalog
        )
        run_id = mlflow.active_run().info.run_id
        hook_manager = _create_hook_manager()
        _register_hooks(hook_manager, (mlflow_hook,))
        runner.run(pipeline_to_run, dummy_catalog, hook_manager)
        mlflow_hook.after_pipeline_run(
            run_params=dummy_run_params, pipeline=pipeline_to_run, catalog=dummy_catalog
        )

        # test : parameters should have been logged
        trained_model = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
        assert trained_model.metadata.signature == expected_signature


@pytest.mark.parametrize(
    "name,expected_name",
    ([None, "model"], ["my_custom_model", "my_custom_model"]),
)
def test_mlflow_hook_save_pipeline_ml_with_name(
    kedro_project_with_mlflow_conf,
    env_from_dict,
    dummy_pipeline,
    dummy_catalog,
    dummy_run_params,
    name,
    expected_name,
):
    # config_with_base_mlflow_conf is a conftest fixture
    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        mlflow_hook = MlflowHook()
        runner = SequentialRunner()

        log_model_kwargs = {
            "conda_env": env_from_dict,
        }
        if name is not None:
            # we need to test what happens if the key is NOT present
            log_model_kwargs["name"] = name

        pipeline_to_run = pipeline_ml_factory(
            training=dummy_pipeline.only_nodes_with_tags("training"),
            inference=dummy_pipeline.only_nodes_with_tags("inference"),
            input_name="raw_data",
            log_model_kwargs=log_model_kwargs,
        )

        context = session.load_context()
        mlflow_hook.after_context_created(context)
        mlflow_hook.after_catalog_created(
            catalog=dummy_catalog,
            # `after_catalog_created` is not using any of arguments bellow,
            # so we are setting them to empty values.
            conf_catalog={},
            conf_creds={},
            parameters={},
            save_version="",
            load_versions="",
        )
        mlflow_hook.before_pipeline_run(
            run_params=dummy_run_params, pipeline=pipeline_to_run, catalog=dummy_catalog
        )
        run_id = mlflow.active_run().info.run_id
        hook_manager = _create_hook_manager()
        _register_hooks(hook_manager, (mlflow_hook,))
        runner.run(pipeline_to_run, dummy_catalog, hook_manager)
        mlflow_hook.after_pipeline_run(
            run_params=dummy_run_params, pipeline=pipeline_to_run, catalog=dummy_catalog
        )

        # test : parameters should have been logged
        trained_model = mlflow.pyfunc.load_model(f"runs:/{run_id}/{expected_name}")
        # the real test is that the model is loaded without error
        assert trained_model is not None


def test_mlflow_hook_save_pipeline_ml_with_dataset_factory(
    kedro_project_with_mlflow_conf,
    env_from_dict,
    dummy_pipeline_dataset_factory,
    dummy_catalog_dataset_factory,
    dummy_run_params,
):
    """
    Test for PipelineML factory where the input catalog has data factories.
    """

    # config_with_base_mlflow_conf is a conftest fixture
    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        mlflow_hook = MlflowHook()
        runner = SequentialRunner()

        log_model_kwargs = {
            "conda_env": env_from_dict,
        }

        namespace = "a"
        log_model_kwargs["name"] = "artifacts"
        dummy_pipeline_with_namespace = pipeline(
            nodes=dummy_pipeline_dataset_factory, namespace=namespace
        )
        pipeline_to_run = pipeline_ml_factory(
            training=dummy_pipeline_with_namespace.only_nodes_with_tags("training"),
            inference=dummy_pipeline_with_namespace.only_nodes_with_tags("inference"),
            input_name=f"{namespace}.data",
            log_model_kwargs=log_model_kwargs,
        )

        context = session.load_context()
        mlflow_hook.after_context_created(context)
        mlflow_hook.after_catalog_created(
            catalog=dummy_catalog_dataset_factory,
            # `after_catalog_created` is not using any of arguments bellow,
            # so we are setting them to empty values.
            conf_catalog={},
            conf_creds={},
            parameters={},
            save_version="",
            load_versions="",
        )
        mlflow_hook.before_pipeline_run(
            run_params=dummy_run_params,
            pipeline=pipeline_to_run,
            catalog=dummy_catalog_dataset_factory,
        )
        run_id = mlflow.active_run().info.run_id
        hook_manager = _create_hook_manager()
        _register_hooks(hook_manager, (mlflow_hook,))
        runner.run(pipeline_to_run, dummy_catalog_dataset_factory, hook_manager)
        mlflow_hook.after_pipeline_run(
            run_params=dummy_run_params,
            pipeline=pipeline_to_run,
            catalog=dummy_catalog_dataset_factory,
        )

        # test : parameters should have been logged
        trained_model = mlflow.pyfunc.load_model(f"runs:/{run_id}/artifacts")
        # the real test is that the model is loaded without error
        assert trained_model is not None


def test_mlflow_hook_save_and_load_pipeline_ml_with_inference_parameters(
    kedro_project_with_mlflow_conf,  # a fixture to be in a kedro project
    pipeline_ml_with_parameters,
    catalog_with_parameters,
    dummy_run_params,
):
    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()

        mlflow_hook = MlflowHook()
        mlflow_hook.after_context_created(context)

        runner = SequentialRunner()
        mlflow_hook.after_catalog_created(
            catalog=catalog_with_parameters,
            # `after_catalog_created` is not using any of arguments bellow,
            # so we are setting them to empty values.
            conf_catalog={},
            conf_creds={},
            parameters={},
            save_version="",
            load_versions="",
        )
        mlflow_hook.before_pipeline_run(
            run_params=dummy_run_params,
            pipeline=pipeline_ml_with_parameters,
            catalog=catalog_with_parameters,
        )
        current_run_id = mlflow.active_run().info.run_id
        hook_manager = _create_hook_manager()
        _register_hooks(hook_manager, (mlflow_hook,))
        runner.run(pipeline_ml_with_parameters, catalog_with_parameters, hook_manager)

        # This is what we want to test: parameters should be passed by defautl to the signature
        mlflow_hook.after_pipeline_run(
            run_params=dummy_run_params,
            pipeline=pipeline_ml_with_parameters,
            catalog=catalog_with_parameters,
        )

        # test 1 : parameters should have been logged
        trained_model = mlflow.pyfunc.load_model(f"runs:/{current_run_id}/model")

        # The "threshold" parameter of the inference pipeline should be in the signature
        # {
        #     key: dummy_catalog.load(key)
        #     for key in dummy_pipeline_ml.inference.inputs()
        #     if key.startswith("params:")
        # }

        assert (
            '{"name": "threshold", "default": 0.5, "shape": null, "type": "double"}'
            in trained_model.metadata.signature.to_dict()["params"]
        )

        # test 2 : we get different results when passing parameters

        inference_data = pd.DataFrame(data=[0.2, 0.6, 0.9], columns=["a"])

        assert all(
            trained_model.predict(inference_data)
            == pd.DataFrame([0, 1, 1]).values  # no param = 0.5, the default
        )

        assert all(
            trained_model.predict(
                inference_data,
                params={"threshold": 0.8},
            )
            == pd.DataFrame([0, 0, 1]).values  # 0.6 is now below threshold
        )


def test_mlflow_hook_save_and_load_pipeline_ml_specify_runner(
    kedro_project_with_mlflow_conf,  # a fixture to be in a kedro project
    pipeline_ml_with_parameters,
    catalog_with_parameters,
    dummy_run_params,
):
    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()

        mlflow_hook = MlflowHook()
        mlflow_hook.after_context_created(context)

        runner = SequentialRunner()
        mlflow_hook.after_catalog_created(
            catalog=catalog_with_parameters,
            # `after_catalog_created` is not using any of arguments bellow,
            # so we are setting them to empty values.
            conf_catalog={},
            conf_creds={},
            parameters={},
            save_version="",
            load_versions="",
        )
        mlflow_hook.before_pipeline_run(
            run_params=dummy_run_params,
            pipeline=pipeline_ml_with_parameters,
            catalog=catalog_with_parameters,
        )
        current_run_id = mlflow.active_run().info.run_id
        hook_manager = _create_hook_manager()
        _register_hooks(hook_manager, (mlflow_hook,))
        runner.run(pipeline_ml_with_parameters, catalog_with_parameters, hook_manager)

        # This is what we want to test: parameters should be passed by defautl to the signature
        mlflow_hook.after_pipeline_run(
            run_params=dummy_run_params,
            pipeline=pipeline_ml_with_parameters,
            catalog=catalog_with_parameters,
        )

        # test : parameters should have been logged
        trained_model = mlflow.pyfunc.load_model(f"runs:/{current_run_id}/model")

        # test 1 : the parameters in the signature should have the runner with a default "SequentialRunner"
        assert (
            '{"name": "runner", "default": "SequentialRunner", "shape": null, "type": "string"}'
            in trained_model.metadata.signature.to_dict()["params"]
        )

        inference_data = pd.DataFrame(data=[0.2, 0.6, 0.9], columns=["a"])

        # raise an error with a non existing runner
        with pytest.raises(
            AttributeError,
            match="module 'kedro.runner' has no attribute 'non_existing_runner'",
        ):
            trained_model.predict(
                inference_data, params={"runner": "non_existing_runner"}
            )

        # second test : run with another runner (iI should test that it is indeed the other one which is picked)
        # the log clearly shows it
        assert all(
            trained_model.predict(inference_data, params={"runner": "ThreadRunner"})
            == pd.DataFrame([0, 1, 1]).values  # no param = 0.5, the default
        )


@pytest.fixture
def catalog_with_unpersisted_model():
    return DataCatalog(
        {
            "raw_data": MemoryDataset(pd.DataFrame(data=[1], columns=["a"])),
            "params:unused_param": MemoryDataset("blah"),
            "data": MemoryDataset(),
            # "model" is not declared, so it will be a MemoryDataset during the run
        }
    )


def test_mlflow_hook_pipeline_ml_unpersisted_input_fails_before_run(
    kedro_project_with_mlflow_conf,
    dummy_pipeline_ml,
    catalog_with_unpersisted_model,
    dummy_run_params,
):
    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()
        mlflow_hook = MlflowHook()
        mlflow_hook.after_context_created(context)
        with pytest.raises(
            KedroPipelineModelError, match="Dataset 'model' is not persisted currently"
        ):
            mlflow_hook.before_pipeline_run(
                run_params=dummy_run_params,
                pipeline=dummy_pipeline_ml,
                catalog=catalog_with_unpersisted_model,
            )
        # the check runs before the mlflow run starts, so no run is left open
        assert mlflow.active_run() is None


@pytest.mark.parametrize(
    "pipeline_to_run,disable_tracking",
    [
        (lf("dummy_pipeline"), False),
        (lf("dummy_pipeline_ml"), True),
    ],
)
def test_mlflow_hook_pipeline_ml_not_checked_without_model_logging(
    kedro_project_with_mlflow_conf,
    pipeline_to_run,
    disable_tracking,
    catalog_with_unpersisted_model,
    dummy_run_params,
):
    # no model is logged for a regular pipeline or when kedro-mlflow is disabled
    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()
        mlflow_hook = MlflowHook()
        mlflow_hook.after_context_created(context)
        if disable_tracking:
            mlflow_hook.mlflow_config.tracking.disable_tracking.pipelines = [
                dummy_run_params["pipeline_name"]
            ]
        mlflow_hook.before_pipeline_run(
            run_params=dummy_run_params,
            pipeline=pipeline_to_run,
            catalog=catalog_with_unpersisted_model,
        )


def test_mlflow_hook_pipeline_ml_warns_before_run(
    kedro_project_with_mlflow_conf,
    dummy_pipeline_ml,
    dummy_run_params,
    tmp_path,
    caplog,
):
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
    catalog["raw_data"] = MemoryDataset(pd.DataFrame(data=[1], columns=["a"]))
    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()
        mlflow_hook = MlflowHook()
        mlflow_hook.after_context_created(context)
        mlflow_hook.before_pipeline_run(
            run_params=dummy_run_params, pipeline=dummy_pipeline_ml, catalog=catalog
        )
    assert "The credentials of the dataset 'model' are not stored" in caplog.text
