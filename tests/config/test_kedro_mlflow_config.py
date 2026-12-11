import os

import mlflow
import pytest
import yaml
from kedro.framework.session import KedroSession
from kedro.framework.startup import bootstrap_project
from mlflow.tracking import MlflowClient

from kedro_mlflow.config.kedro_mlflow_config import (
    KedroMlflowConfig,
    KedroMlflowConfigError,
    _validate_uri,
)


def test_kedro_mlflow_config_init():
    config = KedroMlflowConfig()
    assert config.model_dump() == dict(
        server=dict(
            mlflow_tracking_uri=None,  # not setup, not modified yet
            mlflow_registry_uri=None,
            credentials=None,
            request_header_provider=dict(type=None, pass_context=False, init_kwargs={}),
        ),
        tracking=dict(
            disable_tracking=dict(pipelines=[], disable_autologging=True),
            experiment=dict(
                name="Default",
                create_experiment_kwargs=dict(artifact_location=None, tags=None),
                restore_if_deleted=True,
            ),
            run=dict(id=None, name=None, nested=True),
            params=dict(
                dict_params=dict(
                    flatten=False,
                    recursive=True,
                    sep=".",
                ),
                long_params_strategy="fail",
            ),
        ),
        ui=dict(port="5000", host="127.0.0.1"),
    )


def test_kedro_mlflow_config_new_experiment_is_created_if_does_not_exists(
    kedro_project_with_mlflow_conf,
):
    config = KedroMlflowConfig(
        server=dict(mlflow_tracking_uri="sqlite:///mlflow.db"),
        tracking=dict(experiment=dict(name="exp1")),
    )

    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()  # setup config
        config.setup(context)

    assert "exp1" in [
        exp.name for exp in config.server._mlflow_client.search_experiments()
    ]


def test_kedro_mlflow_config_new_experiment_is_created_with_kwargs(
    kedro_project_with_mlflow_conf,
):
    config = KedroMlflowConfig(
        server=dict(mlflow_tracking_uri="sqlite:///mlflow.db"),
        tracking=dict(
            experiment=dict(
                name="exp_custom_artifact_location",
                create_experiment_kwargs=dict(
                    artifact_location="mlruns_custom", tags={"my_tag": "my_value"}
                ),
            )
        ),
    )

    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()  # setup config
        config.setup(context)

    experiment = config.server._mlflow_client.get_experiment_by_name(
        "exp_custom_artifact_location"
    )
    assert experiment is not None
    assert (
        experiment.artifact_location
        == (kedro_project_with_mlflow_conf / "mlruns_custom").as_uri()
    )
    assert experiment.tags == {"my_tag": "my_value"}


def test_kedro_mlflow_config_with_use_env_tracking_uri(
    kedro_project_with_mlflow_conf,
):
    os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///my_mlflow.db"

    # default key server.mlflow_tracking_uri=None, so the environment variable will be used
    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()  # setup config

    assert (
        context.mlflow.server.mlflow_tracking_uri
        == "sqlite:///" + (kedro_project_with_mlflow_conf / "my_mlflow.db").as_posix()
    )
    assert (kedro_project_with_mlflow_conf / "my_mlflow.db").is_file()

    # os.environ["MLFLOW_TRACKING_URI"] is restored by the cleanup_mlflow_after_runs fixture in conftest


def test_kedro_mlflow_config_experiment_exists(kedro_project_with_mlflow_conf):
    # create an experiment with the same name
    mlflow_tracking_uri = (
        "sqlite:///"
        + (kedro_project_with_mlflow_conf / "conf" / "local" / "mlflow.db").as_posix()
    )
    MlflowClient(mlflow_tracking_uri).create_experiment("exp1")
    config = KedroMlflowConfig(
        server=dict(mlflow_tracking_uri="sqlite:///mlflow.db"),
        tracking=dict(experiment=dict(name="exp1")),
    )

    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()  # setup config
        config.setup(context)

    assert "exp1" in [
        exp.name for exp in config.server._mlflow_client.search_experiments()
    ]


def test_kedro_mlflow_config_experiment_was_deleted(kedro_project_with_mlflow_conf):
    # create an experiment with the same name and then delete it
    mlflow_tracking_uri = (
        "sqlite:///" + (kedro_project_with_mlflow_conf / "mlflow.db").as_posix()
    )
    mlflow_client = MlflowClient(mlflow_tracking_uri)
    mlflow_client.create_experiment("exp1")
    mlflow_client.delete_experiment(
        mlflow_client.get_experiment_by_name("exp1").experiment_id
    )

    # the config must restore properly the experiment
    config = KedroMlflowConfig(
        server=dict(mlflow_tracking_uri="sqlite:///mlflow.db"),
        tracking=dict(experiment=dict(name="exp1")),
    )

    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()  # setup config
        config.setup(context)

    assert "exp1" in [
        exp.name for exp in config.server._mlflow_client.search_experiments()
    ]


def test_kedro_mlflow_config_setup_set_experiment_globally(
    kedro_project_with_mlflow_conf,
):
    mlflow_tracking_uri = (
        "sqlite:///" + (kedro_project_with_mlflow_conf / "mlflow.db").as_posix()
    )

    # the config must restore properly the experiment
    config = KedroMlflowConfig(
        server=dict(mlflow_tracking_uri="sqlite:///mlflow.db"),
        tracking=dict(experiment=dict(name="incredible_exp")),
    )

    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()  # setup config
        config.setup(context)

    mlflow_client = MlflowClient(mlflow_tracking_uri)
    runs_list_before_interactive_run = mlflow_client.search_runs(
        config.tracking.experiment._experiment.experiment_id
    )

    with mlflow.start_run():
        mlflow.log_param("a", 1)
        my_run_id = mlflow.active_run().info.run_id

    runs_list_after_interactive_run = mlflow_client.search_runs(
        config.tracking.experiment._experiment.experiment_id
    )

    assert (
        len(runs_list_after_interactive_run) - len(runs_list_before_interactive_run)
        == 1
    )
    assert runs_list_after_interactive_run[0].info.run_id == my_run_id


def test_kedro_mlflow_config_setup_set_tracking_uri(kedro_project_with_mlflow_conf):
    mlflow_tracking_uri = (
        "sqlite:///"
        + (kedro_project_with_mlflow_conf / "awesome_tracking.db").as_posix()
    )

    config = KedroMlflowConfig(
        server=dict(mlflow_tracking_uri="sqlite:///awesome_tracking.db"),
        tracking=dict(experiment=dict(name="exp1")),
    )

    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()  # setup config
        config.setup(context)

    assert mlflow.get_tracking_uri() == mlflow_tracking_uri


def test_kedro_mlflow_config_setup_set_registry_uri(kedro_project_with_mlflow_conf):
    mlflow_registry_uri = (
        kedro_project_with_mlflow_conf / "awesome_registry.db"
    ).as_uri()

    config = KedroMlflowConfig(
        server=dict(
            mlflow_registry_uri=mlflow_registry_uri,
        ),
    )

    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()  # setup config
        config.setup(context)

    assert mlflow.get_registry_uri() == mlflow_registry_uri


def test_kedro_mlflow_config_setup_export_credentials(kedro_project_with_mlflow_conf):
    (kedro_project_with_mlflow_conf / "conf/base/credentials.yml").write_text(
        yaml.dump(dict(my_mlflow_creds=dict(fake_mlflow_cred="my_fake_cred")))
    )

    # the config must restore properly the experiment
    config = KedroMlflowConfig(
        server=dict(credentials="my_mlflow_creds"),
    )

    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()  # setup config
        config.setup(context)

    assert os.environ["fake_mlflow_cred"] == "my_fake_cred"


def test_kedro_mlflow_config_setup_credentials_do_not_leak_to_next_session(
    kedro_project_with_mlflow_conf, monkeypatch
):
    monkeypatch.setenv("overwritten_cred", "initial_value")
    (kedro_project_with_mlflow_conf / "conf/base/credentials.yml").write_text(
        yaml.dump(
            dict(
                my_mlflow_creds=dict(
                    fake_mlflow_cred="my_fake_cred", overwritten_cred="new_value"
                )
            )
        )
    )

    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()
        KedroMlflowConfig(server=dict(credentials="my_mlflow_creds")).setup(context)

    assert os.environ["fake_mlflow_cred"] == "my_fake_cred"
    assert os.environ["overwritten_cred"] == "new_value"

    # a new session without credentials does not use the ones of the previous session
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()
        KedroMlflowConfig().setup(context)

    assert "fake_mlflow_cred" not in os.environ
    assert os.environ["overwritten_cred"] == "initial_value"


def test_kedro_mlflow_config_setup_tracking_priority(kedro_project_with_mlflow_conf):
    """Test if the mlflow_tracking uri set is the one of mlflow.yml
    if it also exist in credentials.
    """
    # create a ".kedro.yml" file to identify "tmp_path" as the root of a kedro project

    (kedro_project_with_mlflow_conf / "conf/base/credentials.yml").write_text(
        yaml.dump(
            dict(my_mlflow_creds=dict(mlflow_tracking_uri="sqlite:///mlflow2.db"))
        )
    )

    config = KedroMlflowConfig(
        server=dict(
            mlflow_tracking_uri="sqlite:///mlflow1.db",
            credentials="my_mlflow_creds",
        ),
    )

    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()
        config.setup(context)

    assert (
        mlflow.get_tracking_uri()
        == "sqlite:///" + (kedro_project_with_mlflow_conf / "mlflow1.db").as_posix()
    )

    # reset folder to avoid interference with other tests
    (kedro_project_with_mlflow_conf / "conf/base/credentials.yml").write_text("")


def test_validate_uri_local_relative_path(kedro_project_with_mlflow_conf):
    validated_uri = _validate_uri(
        uri=r"mlruns", project_path=kedro_project_with_mlflow_conf
    )
    assert validated_uri == (kedro_project_with_mlflow_conf / "mlruns").as_uri()


def test_validate_uri_local_absolute_posix(kedro_project_with_mlflow_conf, tmp_path):
    validated_uri = _validate_uri(
        uri=tmp_path.as_posix(), project_path=kedro_project_with_mlflow_conf
    )
    assert validated_uri == tmp_path.as_uri()


def test_validate_uri_local_absolute_uri(kedro_project_with_mlflow_conf, tmp_path):
    validated_uri = _validate_uri(
        uri=tmp_path.as_uri(), project_path=kedro_project_with_mlflow_conf
    )
    assert validated_uri == tmp_path.as_uri()


def test_kedro_mlflow_config_validate_uri_databricks(kedro_project_with_mlflow_conf):
    # databricks et databricks-uc sont des mots-clés réservés qui ne doivent pas être modifiés
    for special_uri in ["databricks", "databricks-uc"]:
        config_uri = _validate_uri(
            uri=special_uri, project_path=kedro_project_with_mlflow_conf
        )
        assert config_uri == special_uri


def test_from_dict_to_dict_idempotent(kedro_project_with_mlflow_conf):
    config = KedroMlflowConfig()
    original_config_dict = config.model_dump()
    # modify config
    reloaded_config = KedroMlflowConfig.model_validate(original_config_dict)
    assert config == reloaded_config


def test_config_disable_autologging(kedro_project_with_mlflow_conf):
    config = KedroMlflowConfig(
        tracking=dict(disable_tracking=dict(disable_autologging=True))
    )

    mlflow.autolog()
    from mlflow.utils.autologging_utils import autologging_is_disabled

    assert not autologging_is_disabled(integration_name="mlflow")

    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()  # setup config
        config.setup(context)

    assert autologging_is_disabled(integration_name="mlflow")


def _sqlite_uri(path):
    return "sqlite:///" + path.as_posix()


def test_kedro_mlflow_config_default_tracking_uri_is_project_sqlite_database(
    kedro_project_with_mlflow_conf,
):
    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()  # setup config

    assert context.mlflow.server.mlflow_tracking_uri == _sqlite_uri(
        kedro_project_with_mlflow_conf / "mlflow.db"
    )
    assert mlflow.get_tracking_uri() == _sqlite_uri(
        kedro_project_with_mlflow_conf / "mlflow.db"
    )


def test_kedro_mlflow_config_default_store_from_subfolder(
    monkeypatch, kedro_project_with_mlflow_conf
):
    # database and artifacts must be stored under the project root
    # even if the session is launched from a subfolder (e.g. a notebook)
    subfolder = kedro_project_with_mlflow_conf / "notebooks"
    subfolder.mkdir(exist_ok=True)
    monkeypatch.chdir(subfolder)

    config = KedroMlflowConfig(tracking=dict(experiment=dict(name="exp_subfolder")))
    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()
        config.setup(context)

    with mlflow.start_run() as run:
        mlflow.log_text("hello", "hello.txt")

    expected_artifacts_folder = kedro_project_with_mlflow_conf / "mlruns"
    assert config.server.mlflow_tracking_uri == _sqlite_uri(
        kedro_project_with_mlflow_conf / "mlflow.db"
    )
    assert not (subfolder / "mlflow.db").exists()
    assert not (subfolder / "mlruns").exists()
    assert (
        expected_artifacts_folder
        / config.tracking.experiment._experiment.experiment_id
        / run.info.run_id
        / "artifacts"
        / "hello.txt"
    ).is_file()


def _create_legacy_file_store(project_path):
    experiment_folder = project_path / "mlruns" / "0"
    experiment_folder.mkdir(parents=True)
    (experiment_folder / "meta.yaml").write_text("name: Default")


def _write_mlflow_yml(project_path, tracking_uri):
    (project_path / "conf" / "local" / "mlflow.yml").write_text(
        yaml.dump(dict(server=dict(mlflow_tracking_uri=tracking_uri)))
    )


def test_kedro_mlflow_config_legacy_file_store_raises(kedro_project_with_mlflow_conf):
    (kedro_project_with_mlflow_conf / "mlflow.db").unlink()  # created by the fixture
    _create_legacy_file_store(kedro_project_with_mlflow_conf)

    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        with pytest.raises(
            KedroMlflowConfigError, match="mlflow migrate-filestore"
        ) as excinfo:
            session.load_context()  # setup config

    assert "MLFLOW_ALLOW_FILE_STORE=true" in str(excinfo.value)
    assert not (kedro_project_with_mlflow_conf / "mlflow.db").exists()


def test_kedro_mlflow_config_legacy_file_store_with_existing_database(
    kedro_project_with_mlflow_conf,
):
    # the database already exists (e.g. runs were migrated): no error
    _create_legacy_file_store(kedro_project_with_mlflow_conf)

    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()

    assert context.mlflow.server.mlflow_tracking_uri == _sqlite_uri(
        kedro_project_with_mlflow_conf / "mlflow.db"
    )


def test_kedro_mlflow_config_legacy_file_store_with_explicit_uri(
    kedro_project_with_mlflow_conf,
):
    # the user explicitly chose a tracking uri: kedro-mlflow does not check the legacy folder
    (kedro_project_with_mlflow_conf / "mlflow.db").unlink()  # created by the fixture
    _create_legacy_file_store(kedro_project_with_mlflow_conf)
    _write_mlflow_yml(kedro_project_with_mlflow_conf, "sqlite:///other.db")

    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()

    assert context.mlflow.server.mlflow_tracking_uri == _sqlite_uri(
        kedro_project_with_mlflow_conf / "other.db"
    )


def test_kedro_mlflow_config_legacy_file_store_opt_in(
    kedro_project_with_mlflow_conf, monkeypatch
):
    # users who keep the file store explicitly can still use it with mlflow's opt-out
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    (kedro_project_with_mlflow_conf / "mlflow.db").unlink()  # created by the fixture
    # a real legacy file store with a "Default" experiment
    MlflowClient(
        (kedro_project_with_mlflow_conf / "mlruns").as_uri()
    ).search_experiments()
    _write_mlflow_yml(kedro_project_with_mlflow_conf, "mlruns")

    bootstrap_project(kedro_project_with_mlflow_conf)
    with KedroSession.create(project_path=kedro_project_with_mlflow_conf) as session:
        context = session.load_context()

    assert (
        context.mlflow.server.mlflow_tracking_uri
        == (kedro_project_with_mlflow_conf / "mlruns").as_uri()
    )
    assert not (kedro_project_with_mlflow_conf / "mlflow.db").exists()


@pytest.mark.parametrize(
    "uri,expected",
    [
        ("sqlite:///mlflow.db", "{project}/mlflow.db"),
        ("sqlite:///sub/folder/mlflow.db", "{project}/sub/folder/mlflow.db"),
        ("sqlite:///mlflow.db?timeout=20", "{project}/mlflow.db?timeout=20"),
        ("sqlite:////abs/path/mlflow.db", "/abs/path/mlflow.db"),
        ("sqlite:///C:/abs/path/mlflow.db", "C:/abs/path/mlflow.db"),
        ("sqlite:///:memory:", ":memory:"),
    ],
)
def test_validate_uri_sqlite(tmp_path, uri, expected):
    project_path = tmp_path / "project"
    validated_uri = _validate_uri(uri=uri, project_path=project_path)
    expected_uri = "sqlite:///" + expected.format(project=project_path.as_posix())
    if expected.startswith("C:") and os.name != "nt":
        # 'C:/...' is not absolute on posix systems, the test is only relevant on windows
        pytest.skip("Windows absolute path")
    assert validated_uri == expected_uri


def test_dict_params_options_old_name_is_deprecated():
    with pytest.warns(FutureWarning, match="use 'DictParamsOptions'"):
        from kedro_mlflow.config.kedro_mlflow_config import dictParamsOptions

    assert dictParamsOptions().model_dump() == dict(
        flatten=False, recursive=True, sep="."
    )


def test_kedro_mlflow_config_module_unknown_attribute_raises():
    import kedro_mlflow.config.kedro_mlflow_config as module

    with pytest.raises(AttributeError, match="has no attribute 'unknown'"):
        module.unknown  # noqa: B018
