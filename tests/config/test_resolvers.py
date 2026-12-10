import re

import pytest
import yaml
from kedro.framework.session import KedroSession
from kedro.framework.startup import bootstrap_project
from mlflow.utils.name_utils import (
    _GENERATOR_NOUNS,
    _GENERATOR_PREDICATES,
)
from omegaconf import OmegaConf

from kedro_mlflow.config.resolvers import _register_resolver, resolve_random_name


def _write_yaml(filepath, config):
    yaml_str = yaml.dump(config)
    filepath.write_text(yaml_str)


def _is_mlflow_name(name: str) -> bool:
    splitted_name = name.split("-")
    flag1 = len(splitted_name) == 3  # noqa: PLR2004
    flag2 = splitted_name[0] in _GENERATOR_PREDICATES
    flag3 = splitted_name[1] in _GENERATOR_NOUNS
    flag4 = re.search(pattern=r"^\d+$", string=splitted_name[2])
    return all({flag1, flag2, flag3, flag4})


@pytest.fixture
def kedro_project_with_random_name(kedro_project):
    # kedro_project is a pytest.fixture in conftest
    dict_config = dict(
        server=dict(
            mlflow_tracking_uri="sqlite:///mlflow.db",
            mlflow_registry_uri=None,
            credentials=None,
            request_header_provider=dict(type=None, pass_context=False, init_kwargs={}),
        ),
        tracking=dict(
            disable_tracking=dict(pipelines=["my_disabled_pipeline"]),
            experiment=dict(name="fake_package", restore_if_deleted=True),
            run=dict(id="123456789", name="${km.random_name:}", nested=True),
            params=dict(
                dict_params=dict(
                    flatten=True,
                    recursive=False,
                    sep="-",
                ),
                long_params_strategy="truncate",
            ),
        ),
        ui=dict(port="5151", host="localhost"),
    )

    _write_yaml(kedro_project / "conf" / "local" / "mlflow.yml", dict_config)
    expected = dict_config.copy()
    expected["server"]["mlflow_tracking_uri"] = (
        "sqlite:///" + (kedro_project / "mlflow.db").as_posix()
    )
    return kedro_project


def test_resolve_random_name_is_valid_mlflow_name():
    random_name = resolve_random_name()
    assert _is_mlflow_name(random_name)


def test_resolve_random_name_is_registered(kedro_project_with_random_name):
    bootstrap_project(kedro_project_with_random_name)
    with KedroSession.create(project_path=kedro_project_with_random_name) as session:
        session.load_context()
        assert OmegaConf.has_resolver("km.random_name")


def test_resolve_random_name_is_called_in_project(kedro_project_with_random_name):
    bootstrap_project(kedro_project_with_random_name)
    with KedroSession.create(project_path=kedro_project_with_random_name) as session:
        context = session.load_context()
        assert _is_mlflow_name(context.mlflow.tracking.run.name)


def test_resolve_random_name_is_idempotent(kedro_project_with_random_name):
    bootstrap_project(kedro_project_with_random_name)
    with KedroSession.create(project_path=kedro_project_with_random_name) as session:
        context = session.load_context()
        assert (
            context.config_loader["mlflow"]["tracking"]["run"]["name"]
            == context.config_loader["mlflow"]["tracking"]["run"]["name"]
        )  # the configuration is loaded twice, but the run name must not change


def test_resolve_random_name_is_the_mlflow_run_name(kedro_project_with_random_name):
    bootstrap_project(kedro_project_with_random_name)
    with KedroSession.create(project_path=kedro_project_with_random_name) as session:
        context = session.load_context()
        assert (
            context.mlflow.tracking.run.name
            == context.config_loader["mlflow"]["tracking"]["run"]["name"]
        )


def test_resolve_random_name_changes_between_sessions(kedro_project_with_random_name):
    bootstrap_project(kedro_project_with_random_name)
    run_names = []
    for _ in range(2):
        with KedroSession.create(
            project_path=kedro_project_with_random_name
        ) as session:
            context = session.load_context()
            run_names.append(context.mlflow.tracking.run.name)

    assert _is_mlflow_name(run_names[0])
    assert _is_mlflow_name(run_names[1])
    assert run_names[0] != run_names[1]


@pytest.mark.parametrize(
    "omegaconf_version,expected_method,other_method",
    [
        ("2.3.0", "register_new_resolver", "register_resolver"),
        ("2.4.0", "register_resolver", "register_new_resolver"),
        ("2.5.0.dev1", "register_resolver", "register_new_resolver"),
    ],
)
def test_register_resolver_uses_the_api_of_the_installed_omegaconf(
    mocker, omegaconf_version, expected_method, other_method
):
    # before omegaconf 2.4, register_resolver is a legacy API without use_cache
    mocker.patch("omegaconf.__version__", omegaconf_version)
    expected_mock = mocker.patch.object(OmegaConf, expected_method)
    other_mock = mocker.patch.object(OmegaConf, other_method)

    _register_resolver("km.fake", resolve_random_name, use_cache=True)

    expected_mock.assert_called_once_with(
        "km.fake", resolve_random_name, use_cache=True
    )
    other_mock.assert_not_called()
