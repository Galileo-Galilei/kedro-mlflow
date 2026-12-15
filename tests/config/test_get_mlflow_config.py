import json
import sys
from pathlib import Path

import mlflow.tracking.request_header.registry as mtrr  # necessary to access the global variable '_request_header_provider_registry' of the namespace
import pytest
import yaml
from kedro import __version__ as kedro_version
from kedro.config import OmegaConfigLoader
from kedro.framework.context import KedroContext
from kedro.framework.project import _IsSubclassValidator, _ProjectSettings
from kedro.framework.session import KedroSession
from kedro.framework.startup import bootstrap_project
from pytest_lazy_fixtures import lf

from tests.conftest import copy_template_sqlite_db


def _write_yaml(filepath, config):
    yaml_str = yaml.dump(config)
    filepath.write_text(yaml_str)


# TODO : reenable this test which is currently failing beacause kedro "import settings"
# is completetly messing up because we have several projects
# and the first import wins


def test_mlflow_config_default(kedro_project):
    # kedro_project is a pytest.fixture in conftest
    dict_config = dict(
        server=dict(
            mlflow_tracking_uri="sqlite:///mlflow.db",
            mlflow_registry_uri=None,
            credentials=None,
            request_header_provider=dict(type=None, pass_context=False, init_kwargs={}),
        ),
        tracking=dict(
            disable_tracking=dict(
                pipelines=["my_disabled_pipeline"],
                disable_autologging=True,
            ),
            experiment=dict(
                name="fake_package",
                create_experiment_kwargs=dict(artifact_location=None, tags=None),
                restore_if_deleted=True,
            ),
            run=dict(id="123456789", name="my_run", nested=True),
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

    bootstrap_project(kedro_project)
    with KedroSession.create(project_path=kedro_project) as session:
        context = session.load_context()
        assert context.mlflow.model_dump() == expected


@pytest.mark.parametrize("package_name", [None, "fake_project"])
def test_mlflow_config_in_uninitialized_project(kedro_project, package_name):
    # config_with_base_mlflow_conf is a pytest.fixture in conftest
    bootstrap_project(kedro_project)
    session = KedroSession.create(project_path=kedro_project)
    context = session.load_context()
    assert context.mlflow.model_dump() == dict(
        server=dict(
            mlflow_tracking_uri="sqlite:///" + (kedro_project / "mlflow.db").as_posix(),
            mlflow_registry_uri=None,
            credentials=None,
            request_header_provider=dict(type=None, pass_context=False, init_kwargs={}),
        ),
        tracking=dict(
            disable_tracking=dict(
                pipelines=[],
                disable_autologging=True,
            ),
            experiment=dict(
                name="fake_project",
                create_experiment_kwargs=dict(artifact_location=None, tags=None),
                restore_if_deleted=True,
            ),
            run=dict(id=None, name=None, nested=True),
            params=dict(
                dict_params=dict(flatten=False, recursive=True, sep="."),
                long_params_strategy="fail",
            ),
        ),
        ui=dict(port="5000", host="127.0.0.1"),
    )


def test_mlflow_config_with_no_experiment_name(kedro_project):
    # create empty conf
    open((kedro_project / "conf" / "base" / "mlflow.yml").as_posix(), mode="w").close()

    bootstrap_project(kedro_project)
    session = KedroSession.create(project_path=kedro_project)
    context = session.load_context()
    assert context.mlflow.model_dump() == dict(
        server=dict(
            mlflow_tracking_uri="sqlite:///" + (kedro_project / "mlflow.db").as_posix(),
            mlflow_registry_uri=None,
            credentials=None,
            request_header_provider=dict(type=None, pass_context=False, init_kwargs={}),
        ),
        tracking=dict(
            disable_tracking=dict(
                pipelines=[],
                disable_autologging=True,
            ),
            experiment=dict(
                name="fake_project",
                create_experiment_kwargs=dict(artifact_location=None, tags=None),
                restore_if_deleted=True,
            ),
            run=dict(id=None, name=None, nested=True),
            params=dict(
                dict_params=dict(flatten=False, recursive=True, sep="."),
                long_params_strategy="fail",
            ),
        ),
        ui=dict(port="5000", host="127.0.0.1"),
    )


@pytest.fixture(autouse=True)
def mock_validate_settings(mocker):
    # KedroSession eagerly validates that a project's settings.py is correct by
    # importing it. settings.py does not actually exists as part of this test suite
    # since we are testing session in isolation, so the validation is patched.
    mocker.patch("kedro.framework.session.session.validate_settings")


def _mock_imported_settings_paths(mocker, mock_settings):
    for path in [
        "kedro.framework.project.settings",
        "kedro.framework.session.session.settings",
    ]:
        mocker.patch(path, mock_settings)
    return mock_settings


@pytest.fixture
def mock_settings_omega_config_loader_class(mocker):
    class MockSettings(_ProjectSettings):
        _CONFIG_LOADER_CLASS = _IsSubclassValidator(
            "CONFIG_LOADER_CLASS", default=lambda *_: OmegaConfigLoader
        )

    return _mock_imported_settings_paths(mocker, MockSettings())


@pytest.fixture
def local_logging_config():
    return {
        "version": 1,
        "formatters": {
            "simple": {"format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"}
        },
        "root": {"level": "INFO", "handlers": ["console"]},
        "loggers": {
            "kedro": {"level": "INFO", "handlers": ["console"], "propagate": False}
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "level": "INFO",
                "formatter": "simple",
                "stream": "ext://sys.stdout",
            }
        },
        "info_file_handler": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "INFO",
            "formatter": "simple",
            "filename": "logs/info.log",
        },
    }


@pytest.fixture
def fake_project(tmp_path, local_logging_config, template_sqlite_db):
    fake_project_dir = Path(tmp_path) / "fake_project"
    (fake_project_dir / "src").mkdir(parents=True)
    # pre-create the default tracking database to avoid running the migrations
    copy_template_sqlite_db(template_sqlite_db, fake_project_dir)

    pyproject_toml_path = fake_project_dir / "pyproject.toml"

    toml_str = f"""\
[tool.kedro]
project_name = "fake_project"
package_name = "fake_package"
kedro_init_version = "{kedro_version}"
tools = "['None']"
example_pipeline = "False"
source_dir = "src"
    """
    pyproject_toml_path.write_text(toml_str, encoding="utf-8")

    env_logging = fake_project_dir / "conf" / "base" / "logging.yml"
    env_logging.parent.mkdir(parents=True)
    env_logging.write_text(json.dumps(local_logging_config), encoding="utf-8")
    (fake_project_dir / "conf" / "local").mkdir()
    return fake_project_dir


@pytest.mark.parametrize(
    "project_settings",
    [
        "",
        lf("mock_settings_omega_config_loader_class"),
    ],
)
def test_mlflow_config_correctly_set(kedro_project, project_settings):
    bootstrap_project(kedro_project)
    session = KedroSession.create(project_path=kedro_project)
    context = session.load_context()
    assert context.mlflow.model_dump() == dict(
        server=dict(
            mlflow_tracking_uri="sqlite:///" + (kedro_project / "mlflow.db").as_posix(),
            mlflow_registry_uri=None,
            credentials=None,
            request_header_provider=dict(type=None, pass_context=False, init_kwargs={}),
        ),
        tracking=dict(
            disable_tracking=dict(pipelines=[], disable_autologging=True),
            experiment=dict(
                name="fake_project",
                create_experiment_kwargs=dict(artifact_location=None, tags=None),
                restore_if_deleted=True,
            ),
            run=dict(id=None, name=None, nested=True),
            params=dict(
                dict_params=dict(flatten=False, recursive=True, sep="."),
                long_params_strategy="fail",
            ),
        ),
        ui=dict(port="5000", host="127.0.0.1"),
    )


# TODO: when OmegaConfigLoader will support templating with globals, add a similar test
@pytest.mark.usefixtures("mock_settings_omega_config_loader_class")
def test_mlflow_config_interpolated_with_globals_resolver(monkeypatch, fake_project):
    dict_config = dict(
        server=dict(
            mlflow_tracking_uri="${globals: mlflow_tracking_uri}",
            mlflow_registry_uri=None,
            credentials=None,
            request_header_provider=dict(type=None, pass_context=False, init_kwargs={}),
        ),
        tracking=dict(
            disable_tracking=dict(
                pipelines=["my_disabled_pipeline"],
                disable_autologging=True,
            ),
            experiment=dict(
                name="fake_package",
                create_experiment_kwargs=dict(artifact_location=None, tags=None),
                restore_if_deleted=True,
            ),
            run=dict(id="123456789", name="my_run", nested=True),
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

    _write_yaml(fake_project / "conf" / "local" / "mlflow.yml", dict_config)

    _write_yaml(
        fake_project / "conf" / "local" / "globals.yml",
        dict(mlflow_tracking_uri="sqlite:///dynamic_mlflow.db"),
    )

    expected = dict_config.copy()
    expected["server"]["mlflow_tracking_uri"] = (
        "sqlite:///" + (fake_project / "dynamic_mlflow.db").as_posix()
    )

    bootstrap_project(fake_project)
    with KedroSession.create(fake_project) as session:
        context = session.load_context()
        assert context.mlflow.model_dump() == expected


@pytest.fixture
def request_header_provider_cleaner(fake_project):
    sys.path.append(fake_project.as_posix())
    yield
    # cleanup test specific setup
    (fake_project / "custom_rhp.py").unlink()
    sys.path.pop()
    del sys.modules["custom_rhp"]
    mtrr._request_header_provider_registry._registry.pop()


@pytest.mark.usefixtures("request_header_provider_cleaner")
def test_mlflow_config_with_request_header_provider(fake_project):
    # emulate import of custom request header class
    custom_rhp_txt = """
from mlflow.tracking.request_header.abstract_request_header_provider import RequestHeaderProvider

class CustomRequestHeaderProvider(RequestHeaderProvider):
    def in_context(self):
        pass
    def request_headers(self):
        pass
"""

    with open(fake_project / "custom_rhp.py", "w") as fhandler:
        fhandler.write(custom_rhp_txt)

    dict_config = dict(
        server=dict(
            mlflow_tracking_uri=None,  # not setup, not modified yet
            credentials=None,
            request_header_provider={"type": "custom_rhp.CustomRequestHeaderProvider"},
        ),
        tracking=dict(
            disable_tracking=dict(pipelines=[]),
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

    _write_yaml(fake_project / "conf" / "local" / "mlflow.yml", dict_config)

    bootstrap_project(fake_project)
    with KedroSession.create(project_path=fake_project) as session:
        session.load_context()  # trigger setup and request_header_provider registration

        assert (
            mtrr._request_header_provider_registry._registry[-1].__class__.__name__
            == "CustomRequestHeaderProvider"
        )


@pytest.mark.usefixtures("request_header_provider_cleaner")
def test_mlflow_config_with_request_header_provider_with_init_kwargs(
    fake_project,
):
    # emulate import of custom request header class
    custom_rhp_txt = """
from mlflow.tracking.request_header.abstract_request_header_provider import RequestHeaderProvider

class CustomRequestHeaderProviderInitKwargs(RequestHeaderProvider):
    def __init__(self, a):
        super().__init__()
        self.a=a

    def in_context(self):
        pass
    def request_headers(self):
        pass
"""

    with open(fake_project / "custom_rhp.py", "w") as fhandler:
        fhandler.write(custom_rhp_txt)

    dict_config = dict(
        server=dict(
            mlflow_tracking_uri=None,  # not setup, not modified yet
            credentials=None,
            request_header_provider=dict(
                type="custom_rhp.CustomRequestHeaderProviderInitKwargs",
                init_kwargs=dict(a="a"),
            ),
        ),
        tracking=dict(
            disable_tracking=dict(pipelines=[]),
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

    _write_yaml(fake_project / "conf" / "local" / "mlflow.yml", dict_config)

    bootstrap_project(fake_project)
    with KedroSession.create(project_path=fake_project) as session:
        session.load_context()  # trigger setup and request_header_provider registration

        assert (
            mtrr._request_header_provider_registry._registry[-1].__class__.__name__
            == "CustomRequestHeaderProviderInitKwargs"
        )
    assert mtrr._request_header_provider_registry._registry[-1].a == "a"
    assert not hasattr(mtrr._request_header_provider_registry._registry[-1], "context")


@pytest.mark.usefixtures("request_header_provider_cleaner")
def test_mlflow_config_with_request_header_provider_with_with_context(
    fake_project,
):
    # emulate import of custom request header class
    custom_rhp_txt = """
from mlflow.tracking.request_header.abstract_request_header_provider import RequestHeaderProvider

class CustomRequestHeaderProviderInitKwargsKedroContext(RequestHeaderProvider):
    def __init__(self, kedro_context, b):
        super().__init__()
        self.context=kedro_context
        self.b=b

    def in_context(self):
        pass
    def request_headers(self):
        pass
"""

    with open(fake_project / "custom_rhp.py", "w") as fhandler:
        fhandler.write(custom_rhp_txt)

    dict_config = dict(
        server=dict(
            mlflow_tracking_uri=None,  # not setup, not modified yet
            credentials=None,
            request_header_provider=dict(
                type="custom_rhp.CustomRequestHeaderProviderInitKwargsKedroContext",
                pass_context=True,
                init_kwargs=dict(b="b"),
            ),
        ),
        tracking=dict(
            disable_tracking=dict(pipelines=[]),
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

    _write_yaml(fake_project / "conf" / "local" / "mlflow.yml", dict_config)

    bootstrap_project(fake_project)
    with KedroSession.create(project_path=fake_project) as session:
        session.load_context()  # trigger setup and request_header_provider registration

    assert (
        mtrr._request_header_provider_registry._registry[-1].__class__.__name__
        == "CustomRequestHeaderProviderInitKwargsKedroContext"
    )
    assert mtrr._request_header_provider_registry._registry[-1].b == "b"
    assert hasattr(mtrr._request_header_provider_registry._registry[-1], "context")
    assert isinstance(
        mtrr._request_header_provider_registry._registry[-1].context, KedroContext
    )


def test_mlflow_config_with_bad_request_header_provider(fake_project):
    # emulate import of custom request header class
    # same as before, except CustomRequestHeaderProvider inherits from object
    custom_rhp_txt = """
class BadCustomRequestHeaderProvider():
    def in_context(self):
        pass
    def request_headers(self):
        pass
"""
    sys.path.append(fake_project.as_posix())
    with open(fake_project / "bad_custom_rhp.py", "w") as fhandler:
        fhandler.write(custom_rhp_txt)

    dict_config = dict(
        server=dict(
            mlflow_tracking_uri=None,  # not setup, not modified yet
            credentials=None,
            request_header_provider=dict(
                type="bad_custom_rhp.BadCustomRequestHeaderProvider"
            ),
        ),
        tracking=dict(
            disable_tracking=dict(pipelines=[]),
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

    _write_yaml(fake_project / "conf" / "local" / "mlflow.yml", dict_config)

    bootstrap_project(fake_project)
    with KedroSession.create(project_path=fake_project) as session:
        with pytest.raises(ValueError, match=r"should be a sublass of"):
            session.load_context()  # trigger setup and request_header_provider registration

    # cleanup test specific setup
    (fake_project / "bad_custom_rhp.py").unlink()
    sys.path.pop()
