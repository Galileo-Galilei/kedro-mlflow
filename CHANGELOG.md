# Changelog

## [Unreleased]

This major release makes the models logged with ``pipeline_ml_factory`` much lighter and faster to serve in multi-threaded servers and loadable after a ``kedro`` upgrade, makes ``kedro-mlflow`` work out of the box with recent ``mlflow`` versions, and drops python 3.10. Read the **Breaking changes** section before upgrading.

### Breaking changes

See the [migration guide](https://kedro-mlflow.readthedocs.io/en/latest/source/06_migration_guide/migration_guide_kedro_mlflow.html) to upgrade your project.

-   :boom: The artifacts and parameters of a ``KedroPipelineModel`` (and thus of models logged with ``pipeline_ml_factory``) are loaded once in ``load_context`` and **shared** by all the predictions, instead of being deep copied at each prediction. A node which modifies an artifact at inference time now affects the next and concurrent predictions: set ``copy_mode="deepcopy"`` for this dataset (e.g. ``pipeline_ml_factory(..., kpm_kwargs={"copy_mode": {"model": "deepcopy"}})``) to give each prediction its own copy. A warning is logged when the model is loaded if an artifact is deep copied at each prediction. The ``loaded_catalog`` attribute of ``KedroPipelineModel`` is removed ([#753](https://github.com/Galileo-Galilei/kedro-mlflow/issues/753))
-   :boom: ``kedro mlflow modelify --copy-mode`` defaults to ``assign`` instead of ``deepcopy``, like ``KedroPipelineModel`` and ``pipeline_ml_factory``: the artifacts of the model (e.g. your fitted model) are no longer deep copied at each prediction, which multiplied their memory usage by the number of concurrent predictions in a multi-threaded server. If your inference pipeline modifies an artifact, pass ``--copy-mode deepcopy`` to get the previous behaviour ([#753](https://github.com/Galileo-Galilei/kedro-mlflow/issues/753))
-   :boom: The ``parameters_saving_folder`` argument of ``KedroPipelineModel.extract_pipeline_artifacts`` is removed, since parameters are no longer logged as artifacts. Remove it from your calls. Models logged with previous versions can still be loaded ([#694](https://github.com/Galileo-Galilei/kedro-mlflow/issues/694))
-   :boom: The default tracking store is now a local sqlite database ``sqlite:///<project_path>/mlflow.db`` instead of the ``<project_path>/mlruns`` file store, which is refused by ``mlflow>=3.13``. Artifacts are still stored under ``<project_path>/mlruns``. If a project with the default configuration already contains runs in ``mlruns``, an explicit error explains how to migrate them with ``mlflow migrate-filestore`` or keep the file store ([#696](https://github.com/Galileo-Galilei/kedro-mlflow/issues/696))
-   :sparkles: Relative sqlite uris (e.g. ``sqlite:///mlflow.db``) in ``mlflow.yml`` are now resolved from the root of the project instead of the current working directory ([#696](https://github.com/Galileo-Galilei/kedro-mlflow/issues/696))
-   :arrow_up: Python 3.10, which reached its end of life in October 2026, is no longer supported. Python 3.13 and 3.14 are now tested, and the ``DeprecationWarning`` of ``PurePath.as_uri`` raised with python 3.14 when the tracking uri is an absolute path is removed ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
-   :boom: The ``log_args`` argument of ``MlflowModelLocalFileSystemDataset`` is removed: it was accepted but silently ignored, since this dataset only saves the model locally and never logs it in mlflow. Remove it from your catalog, or use ``MlflowModelTrackingDataset`` to log the model ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
-   :boom: ``MlflowAbstractModelDataSet`` is renamed ``MlflowAbstractModelDataset``, the name already given by the migration guide to ``kedro-mlflow>=0.12`` (importing it failed), and ``dictParamsOptions`` is renamed ``DictParamsOptions``. The old names are removed: update the imports of your custom model datasets ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))

### Added

-   :sparkles: ``KedroPipelineModel`` accepts a ``max_concurrency`` argument (e.g. ``pipeline_ml_factory(..., kpm_kwargs={"max_concurrency": 1})``) to limit the number of predictions which run at the same time in a multi-threaded server: the other predictions wait for their turn. It makes an inference pipeline which is not thread-safe safe to serve while its artifacts stay in memory once, and bounds the memory used by deep copied artifacts. The value is logged in the mlflow ``model_config`` of the model, so it can be changed when the model is loaded without logging it again, with ``mlflow.pyfunc.load_model(model_uri, model_config={"max_concurrency": 1})`` or the ``MLFLOW_PYFUNC_INFERENCE_CONFIG`` environment variable for ``mlflow models serve`` ([#753](https://github.com/Galileo-Galilei/kedro-mlflow/issues/753))
-   :sparkles: With ``pipeline_ml_factory``, the inputs of the inference pipeline are checked at the start of ``kedro run``, before the training, instead of when the model is logged at the end of the run: a ``KedroPipelineModelError`` is raised if one of them is not persisted, and a warning is raised if one of them will be pickled in the model or loses its credentials ([#694](https://github.com/Galileo-Galilei/kedro-mlflow/issues/694))

### Changed

-   :zap: A ``KedroPipelineModel`` (and thus a model logged with ``pipeline_ml_factory``) served in a multi-threaded server (e.g. a sync FastAPI endpoint, which runs in a pool of 40 threads) uses much less memory and answers faster: its artifacts are loaded once and shared by all the predictions instead of being copied at each prediction, so the memory no longer grows with the number of concurrent predictions. With 40 concurrent requests on a model with a 230 MB artifact, the peak memory drops from 9.1 GB to 500 MB and the throughput rises from 13 to 41 requests per second ([#753](https://github.com/Galileo-Galilei/kedro-mlflow/issues/753))
-   :sparkles: The ``DataCatalog`` of a ``KedroPipelineModel`` (and thus of models logged with ``pipeline_ml_factory``) is no longer pickled: each dataset is stored as its configuration (the one of the ``catalog.yml`` when possible) and the catalog is recreated with the installed ``kedro`` version when the model is loaded, so models can be loaded with newer ``kedro`` versions. Datasets which cannot be described with builtin types fall back to pickle with a warning, and credentials are never stored in the model ([#694](https://github.com/Galileo-Galilei/kedro-mlflow/issues/694))
    -   :recycle: Parameters of the inference pipeline are stored as raw values inside the model instead of being logged as ``params_<name>.pkl`` artifacts, which were never read ([#694](https://github.com/Galileo-Galilei/kedro-mlflow/issues/694))
-   :zap: ``kedro-mlflow`` makes fewer requests to the tracking server, which speeds up runs with a remote tracking server:
    -   :zap: ``MlflowMetricHistoryDataset`` and ``MlflowMetricsHistoryDataset`` log all the points of a save with a single ``log_batch`` request (split by mlflow in chunks of 1000 metrics) instead of one request per point. All points of a save share the same timestamp, except in ``history`` mode when a ``timestamp`` is given ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708), [#693](https://github.com/Galileo-Galilei/kedro-mlflow/issues/693))
    -   :zap: The parameters of a node are logged in mlflow with a single request (``mlflow.log_params``, plus one ``mlflow.set_tags`` for long parameters with ``long_params_strategy: tag``) instead of one request per parameter. With ``long_params_strategy: fail``, no parameter of the node is logged when one of them is too long ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
    -   :zap: ``MlflowMetricDataset.save`` makes one request less to the tracking server: it no longer fetches the whole run to check whether the metric exists before fetching its history ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
    -   :zap: The experiment of ``mlflow.yml`` is fetched by name once instead of three times when the session starts: it is then set as active with its id, which returns the up-to-date experiment ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
    -   :zap: When a ``PipelineML`` is logged at the end of the run, its datasets created from dataset factories are materialized with ``catalog.get`` instead of ``catalog.exists``, which also checked the existence of the data of every dataset (e.g. one request per dataset on a remote storage) ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
-   :arrow_up: Dependencies:
    -   :arrow_up: ``kedro-mlflow`` requires ``pydantic>=2.0.0``, which was already required by ``mlflow>=3.0.0``. The configuration no longer uses the deprecated pydantic v1 API, and the ``km.random_name`` resolver is registered with ``OmegaConf.register_resolver`` when available (``omegaconf>=2.4``), which removes deprecation warnings at each session ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
    -   :heavy_plus_sign: ``jinja2``, used by ``kedro mlflow init`` to render ``mlflow.yml``, is declared as a dependency of ``kedro-mlflow``: it was imported but only installed as a dependency of ``kedro`` (through ``cookiecutter``) and ``mlflow`` (through ``Flask``), so the command could break if one of them dropped it ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
-   :recycle: Internal refactoring, without effect on the behaviour:
    -   :recycle: The private APIs of ``kedro`` and ``mlflow`` used by ``kedro-mlflow`` are gathered in a single ``kedro_mlflow._compat`` module, and the credentials are read with the public ``config_loader`` API ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
    -   :recycle: The activation of the mlflow logging of the ``kedro-mlflow`` datasets is shared in a single mixin instead of being copied in 4 classes, and the datasets whose logging is switched off when the tracking is disabled are detected with ``isinstance`` instead of a class name starting with ``Mlflow`` ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))

### Deprecated

-   :wastebasket: Loading a model from the registry by stage with ``MlflowModelRegistryDataset(stage_or_version=<stage>)`` raises a ``FutureWarning``: model registry stages are deprecated by mlflow since 2.9.0 and will be removed in a future major release of mlflow, but loading by stage emits no warning in mlflow itself. Use ``alias`` instead. Versions and ``latest`` are not affected ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))

### Fixed

-   ``KedroPipelineModel`` and ``pipeline_ml_factory``:
    -   :bug: Runtime parameters passed to ``KedroPipelineModel.predict`` (e.g. ``model.predict(data, params={"threshold": 0.9})``) no longer leak to concurrent predictions, nor to the next predictions without parameters. ``predict`` no longer modifies the ``params`` dict it receives ([#753](https://github.com/Galileo-Galilei/kedro-mlflow/issues/753))
    -   :bug: Models logged with `pipeline_ml_factory` or `KedroPipelineModel` can be loaded again after a `kedro` upgrade: the pickled `DataCatalog` is now rebuilt with the installed `kedro` version when the model is loaded, instead of failing with an `AttributeError` (e.g. models logged with `kedro<1.6.0` loaded with `kedro>=1.6.0`, or `kedro<1.8.0` with `kedro>=1.8.0`). This also applies to models logged with previous `kedro-mlflow` versions ([#694](https://github.com/Galileo-Galilei/kedro-mlflow/issues/694))
    -   :bug: Models logged with an ``input_example`` with ``pipeline_ml_factory`` or ``KedroPipelineModel`` get their signature inferred when the path of their artifacts contains spaces or non-ascii characters, instead of being logged without signature after a "Failed to infer model signature" warning. The misleading warning "The URI ... is considered relative" is no longer emitted each time such a model is logged ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
-   mlflow runs and hooks:
    -   :bug: The mlflow run opened by ``kedro-mlflow`` is no longer left active after a successful pipeline run with ``SequentialRunner``. ``before_node_run`` now resumes the run only when it is not already the active one, instead of calling ``start_run`` unconditionally (which, with ``nested=True``, pushed the same run onto the active-run stack for every node) ([#713](https://github.com/Galileo-Galilei/kedro-mlflow/issues/713))
    -   :bug: When system metrics logging is enabled, the mlflow run restarted before each node no longer starts a new `SystemMetricsMonitor`, which made pipelines slower at each node until they stopped progressing ([#647](https://github.com/Galileo-Galilei/kedro-mlflow/pull/647))
    -   :bug: The ``on_pipeline_error`` hook no longer raises an ``UnboundLocalError`` (or an ``AttributeError`` when the run was opened before ``kedro run``) which hid the original error of the pipeline when no mlflow run was active anymore in the main thread. The pipeline run opened by ``kedro-mlflow`` is now always marked as ``FAILED`` ([#645](https://github.com/Galileo-Galilei/kedro-mlflow/issues/645))
    -   :bug: The environment variables exported from the mlflow ``credentials`` are removed (or restored to their previous value) when another ``KedroSession`` of the same process is set up, so the credentials of a project no longer leak to the next sessions or projects, e.g. in a notebook ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
-   ``PipelineML``:
    -   :bug: ``PipelineML.to_outputs`` filters the training pipeline with ``to_outputs`` instead of ``from_nodes``, which raised a ``ValueError`` ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
    -   :bug: ``PipelineML.tag`` accepts a string or a list of several tags, like kedro's ``Pipeline.tag``, instead of raising a ``TypeError`` ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
    -   :bug: ``PipelineML`` is hashable again, like kedro's ``Pipeline`` ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
-   Datasets:
    -   :bug: ``MlflowModelTrackingDataset`` and ``MlflowModelLocalFileSystemDataset`` with ``flavor: mlflow.pyfunc`` no longer keep a reference to the last saved model in their ``save_args`` (the model was kept in memory and shown in the dataset description) ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
    -   :bug: The description of ``MlflowModelTrackingDataset`` shows the ``name`` of its ``save_args`` before the model is saved, instead of ``None`` ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
    -   :bug: ``MlflowMetricHistoryDataset`` raises a ``DatasetError`` at creation when the ``mode`` of its ``load_args`` or ``save_args`` is not supported, instead of silently logging nothing (save) or raising an ``UnboundLocalError`` (load) ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
    -   :bug: ``MlflowMetricsHistoryDataset`` no longer loads the metrics of another dataset whose prefix starts with its own prefix (e.g. ``lossy`` for ``loss``) ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))
-   CLI:
    -   :bug: ``kedro mlflow ui`` is launched from the root of the project ([#696](https://github.com/Galileo-Galilei/kedro-mlflow/issues/696))
    -   :bug: The ``--await-registration-for`` option of ``kedro mlflow modelify`` is converted to an integer, it previously made the registration fail ([#708](https://github.com/Galileo-Galilei/kedro-mlflow/issues/708))

## [2.0.3] - 2026-05-10

### Fixed

-   :bug: Add  `PipelineML.__add__` and `PipelineML.__radd__` to support `pipeline_ml_factory` alongside the new feature ability which enables to pass several `pipeline_names` argument in CLI introduced in `kedro==1.2.0` ([#690](https://github.com/Galileo-Galilei/kedro-mlflow/issues/690))

## [2.0.2] - 2026-02-16

### Fixed

-   :bug: Support for `pipeline_names` argument in CLI added in `kedro==1.2.0` ([#686](https://github.com/Galileo-Galilei/kedro-mlflow/issues/686))

## [2.0.1] - 2026-01-18

### Fixed

-   :bug: Enable `PipelineML` logging with either custom model `name` following MLflow v3 convention, or custom `artifact_path` for back-compatibility with older MLflow versions. ([#687](https://github.com/Galileo-Galilei/kedro-mlflow/issues/687))

## [2.0.0] - 2025-11-25

### Added

-   :sparkles: Add support for `mlflow>=3.0.0` ([#657](https://github.com/Galileo-Galilei/kedro-mlflow/issues/657))

### Changed

-   :boom: :pushpin: Drop support for `mlflow>=2.0.0,<3.0.0` ([#678](https://github.com/Galileo-Galilei/kedro-mlflow/pull/678))
-   :boom: Drop `run_id` argument of `MlflowModelTrackingDataset`. In mlflow 3, the model is no longer necessarily tied to a run. It is now possible to specify `load_args={"model_uri":"models/<name>}` to load a specific model outside the current run.  ([#678](https://github.com/Galileo-Galilei/kedro-mlflow/pull/678))
-   :boom: Drop `artifact_path` argument of `MlflowModelTrackingDataset`. In mlflow 3, this argument is renamed `name`and can be passed to the dataset with`save_args={"name":"my_model_name"}` ([#678](https://github.com/Galileo-Galilei/kedro-mlflow/pull/678))

## [1.0.2] - 2025-09-27

### Fixed

-   :bug: Treat "databricks-uc" as a special value for mlflow_registry_uri ([#675](https://github.com/Galileo-Galilei/kedro-mlflow/issues/675))

## [1.0.1] - 2025-08-13

### Fixed

-   :bug: Fix `run_id` logging error while loading `MlflowModelRegistryDataset` ([#671](https://github.com/Galileo-Galilei/kedro-mlflow/pull/671))

## [1.0.0] - 2025-07-27

### Added

-   :sparkles: Add support for `kedro>=1.0.0` ([#658](https://github.com/Galileo-Galilei/kedro-mlflow/pull/658))

### Changed

-   :boom: :pushpin: Drop support for `kedro==0.19.X` ([#658](https://github.com/Galileo-Galilei/kedro-mlflow/pull/658))

## [0.14.5] - 2025-07-27

### Added

-   :memo: Document how to make partitioned datasets log only outputs of the current run ([#652](https://github.com/Galileo-Galilei/kedro-mlflow/pull/652))

### Changed

-   :mute: Update thread-safe related logs to DEBUG level to reduce logging ([#650](https://github.com/Galileo-Galilei/kedro-mlflow/pull/650))

### Fixed

-   :bug: Fix `KedroPipelineModel.load_context` loading from local files with uri filepath for `mlflow>=2.21,<3` [#656](https://github.com/Galileo-Galilei/kedro-mlflow/pull/656)

## [0.14.4] - 2025-02-20

### Added

-   :sparkles: Add the `tracking.disable_tracking.disable_autologging` configuration option in `mlflow.yml ` to disable autologging by default. This simplify the workflow for Databricks users who have autologging activated by default, which conflicts with `kedro-mlflow` (\[[#610](https://github.com/Galileo-Galilei/kedro-mlflow/issues/610)]).
-   :sparkles: Add `tracking.experiment.create_experiment_kwargs.artifact_location` and `tracking.experiment.create_experiment_kwargs.tags` configuration options in `mlflow.yml ` to enable advanced configuration of mlflow experiment created at runtime by `kedro-mlflow` (\[[#557](https://github.com/Galileo-Galilei/kedro-mlflow/issues/557)]).

### Fixed

-   :bug: Fix type annotations introduced in [#633](https://github.com/Galileo-Galilei/kedro-mlflow/pull/633) which are not compatible with `python==3.9`.

## [0.14.3] - 2025-02-17

### Added

-   :sparkles: All datasets can now take a metadata parameter ([#625](https://github.com/Galileo-Galilei/kedro-mlflow/issues/625), [#633](https://github.com/Galileo-Galilei/kedro-mlflow/pull/633))

### Fixed

-   :bug: Reopen the mlflow run before each node to bypass mlflow thread safety and ensure all tracking is done within the same run_id ([#623](https://github.com/Galileo-Galilei/kedro-mlflow/issues/623), [#624](https://github.com/Galileo-Galilei/kedro-mlflow/issues/624))

## [0.14.2] - 2025-02-16

### Fixed

-   :bug: :construction_worker: Ensure `mlflow.yml` is package with the package distribution so that `kedro mlflow init` can find it (\[[#635](https://github.com/Galileo-Galilei/kedro-mlflow/issues/635)]).

## [0.14.1] - 2025-02-12

### Changed

-   :memo: Change documentation theme to [the pydata sphinx theme](https://pydata-sphinx-theme.readthedocs.io/en/stable/#), and refactor sections to make them clearer  ([#621](https://github.com/Galileo-Galilei/kedro-mlflow/pull/621))

### Fixed

-   :bug: Fix a regression introduced by `0.13.4` and enable again to load an artifact from a different `run_id` ([#622](https://github.com/Galileo-Galilei/kedro-mlflow/issues/622)).

## [0.14.0] - 2025-01-28

### Added

-   :sparkles: Enable to override parameters and the runner at predict time in `KedroPipelineModel` ([#445](https://github.com/Galileo-Galilei/kedro-mlflow/issues/445), [#612](https://github.com/Galileo-Galilei/kedro-mlflow/pull/612))

### Changed

-   :boom: :pushpin: Pin `mlflow>=2.7.0` to support predict parameters for custom models (see above feature)

## [0.13.4] - 2024-12-14

### Fixed

-   :bug: :ambulance: Ensure `MlflowArtifactDataset` logs in the same run that parameters to when using `mlflow>=2.18` in combination with `ThreadRunner` ([#613](https://github.com/Galileo-Galilei/kedro-mlflow/issues/613))

## [0.13.3] - 2024-10-29

### Added

-   :sparkles: Implement missing `PipelineML` filtering functionalities to let `kedro` display resume hints and avoid breaking `kedro-viz` ([#377](https://github.com/Galileo-Galilei/kedro-mlflow/pull/377), [#601, Calychas](https://github.com/Galileo-Galilei/kedro-mlflow/pull/601))
-   :sparkles: Sanitize parameters name with unsupported characters to avoid `mlflow` errors when logging ([#595, pascalwhoop](https://github.com/Galileo-Galilei/kedro-mlflow/pull/595))
-   :loud_sound: Add logs about the exact `run_id` loaded within a `MlflowRegistryDataset` because some URI are confusing (e.g. `latest`) and hard to debug ([#552](https://github.com/Galileo-Galilei/kedro-mlflow/pull/552))

### Changed

-   :pushpin: :sparkles: Removed lower and upper bounds for `python` versions of to be constantly in sync with `kedro` and make migrations faster ([#603](https://github.com/Galileo-Galilei/kedro-mlflow/issues/603))
-   :heavy_plus_sign: :heavy_minus_sign: Removed [`pytest-lazy-fixture`](https://pypi.org/project/pytest-lazy-fixture/) in favor of [`pytest-lazy-fixtures`](https://pypi.org/project/pytest-lazy-fixtures/) which has less reputation but is more up to date. The former has [not been updated in two years](https://github.com/TvoroG/pytest-lazy-fixture/issues/63) and is [not compatible with recent pytest](https://github.com/TvoroG/pytest-lazy-fixture/issues). ([#524](https://github.com/Galileo-Galilei/kedro-mlflow/issues/524), [#604](https://github.com/Galileo-Galilei/kedro-mlflow/issues/604))

## [0.13.2] - 2024-10-15

### Fixed

-   :bug: :ambulance: Fix `MlflowArtifactDataset` `load` and `save` methods to make them compatible with modern datasets without private `_load` and `_save` introduced in `kedro-datasets>=5.0.0` ([#598](https://github.com/Galileo-Galilei/kedro-mlflow/issues/598))

## [0.13.1] - 2024-09-24

### Added

-   :sparkles: Add support for "modern" datasets ([introduced in Kedro 0.19.7](https://github.com/kedro-org/kedro/commit/52458c2addd1827623d06c20228b709052a5fdf3)) that expose `load` and `save` publicly ([#590, deepyaman](https://github.com/Galileo-Galilei/kedro-mlflow/pull/590))

### Fixed

-   :bug: Refactor `MlflowMetricsHistoryDataset` to avoid using  `get_all_metrics` internally because this function cannot save metrics on a remote server ([#582](https://github.com/Galileo-Galilei/kedro-mlflow/issues/582))

## [0.13.0] - 2024-09-01

### Added

-   :sparkles: Add support for loading model with alias in `MlflowModelRegistryDataset` ([#553](https://github.com/Galileo-Galilei/kedro-mlflow/issues/553))

### Changed

-   :boom: :pushpin: Officially drop support for `mlflow<1.29.0` which was implicit since the introduction of `km.random_name` resolver in [#481](https://github.com/Galileo-Galilei/kedro-mlflow/issues/481) ([#571](https://github.com/Galileo-Galilei/kedro-mlflow/issues/571))

-   :memo: :loud_sound:  Various improvements to documentation and logging ([#549](https://github.com/Galileo-Galilei/kedro-mlflow/issues/549), [#554](https://github.com/Galileo-Galilei/kedro-mlflow/issues/554), [#567](https://github.com/Galileo-Galilei/kedro-mlflow/issues/567))

### Fixed

-   :bug: Implement `only_nodes_with_namespace` and `__sub__` methods in `PipelineML` for `kedro-viz>=9.2.0` compatibility ([#569](https://github.com/Galileo-Galilei/kedro-mlflow/issues/569))

## [0.12.2] - 2024-04-18

### Added

-   :construction_worker: :package: Add build distribution (instead of source only distribution) to PyPI release to make install easier and faster ([#515](https://github.com/Galileo-Galilei/kedro-mlflow/issues/515))
-   :memo: Document the ability to update configuration at runtime ([#395](https://github.com/Galileo-Galilei/kedro-mlflow/issues/395))

### Changed

-   :sparkles: Project level CLI commands `kedro mlflow init`, `kedro mlflow ui` and `kedro mlflow modelify` now work even inside a subdirectory and not at the root of the kedro project to be [consistent with `kedro>0.19.4`](https://github.com/kedro-org/kedro/blob/main/RELEASE.md#major-features-and-improvements-1) ([#531](https://github.com/Galileo-Galilei/kedro-mlflow/issues/531))

### Fixed

-   :bug: Proxy import of private kedro functions `_is_project` and `_find_kedro_project` to be resilient to changes ([#531](https://github.com/Galileo-Galilei/kedro-mlflow/issues/531))

## [0.12.1] - 2024-02-09

### Added

-   :sparkles: Add a `km.random_name` resolver which enables to use auto-generated names for kedro runs instead of pipeline name in the `mlflow.yml` configuration file ([#426](https://github.com/Galileo-Galilei/kedro-mlflow/issues/426))

### Fixed

-   :bug: Add support for dataset factories in `KedroPipelineModel` ([#516, sebastiandro](https://github.com/Galileo-Galilei/kedro-mlflow/pull/516))

## [0.12.0] - 2023-12-19

### Added

-   :sparkles: Add support for python 3.11 ([#450, rxm7706](https://github.com/Galileo-Galilei/kedro-mlflow/pull/450))
-   :sparkles: :arrow_up: Add support for pydantic v2 ([#476](https://github.com/Galileo-Galilei/kedro-mlflow/pull/476))
-   :sparkles: :arrow_up: Add support for `kedro==0.19.X` ([#](https://github.com/Galileo-Galilei/kedro-mlflow/pull/))

### Changed

-   :boom: ::arrow_up:: Drop support for `kedro==0.18.X` series.
-   :boom: :sparkles: Change default `copy_mode`  to `"assign"` in `KedroPipelineModel` because this is the most efficient setup (and usually the desired one) when serving a Kedro `Pipeline` as a Mlflow model. This is different from Kedro's default which is to deepcopy the dataset ([#463](https://github.com/Galileo-Galilei/kedro-mlflow/pull/463)).
-   :boom: :recycle: `MlflowArtifactDataset.__init__` method `data_set` argument is renamed `dataset` to match new Kedro conventions ([#391](https://github.com/Galileo-Galilei/kedro-mlflow/pull/391)).
-   :boom: :recycle: Rename the following `DataSets` with the `Dataset` suffix (without capitalized `S`) to match new kedro conventions from `kedro>=0.19` and onwards ([#439, ShubhamZoro](https://github.com/Galileo-Galilei/kedro-mlflow/pull/439)):
    -   `MlflowArtifactDataSet`->`MlflowArtifactDataset`
    -   `MlflowAbstractModelDataSet`->`MlflowAbstractModelDataset`
    -   `MlflowModelRegistryDataSet`->`MlflowModelRegistryDataset`
    -   `MlflowMetricDataSet`->`MlflowMetricDataset`
    -   `MlflowMetricHistoryDataSet`->`MlflowMetricHistoryDataset`
-   :boom: :recycle: Rename the following `DataSets` to make their use more explicit, and use the `Dataset` suffix:
    -   `MlflowModelLoggerDataSet`->`MlflowModelTrackingDataset` ([#391](https://github.com/Galileo-Galilei/kedro-mlflow/pull/391))
    -   `MlflowModelSaverDataSet`->`MlflowModelLocalFileSystemDataset` ([#391](https://github.com/Galileo-Galilei/kedro-mlflow/pull/391))
    -   `MlflowMetricsDataSet`->`MlflowMetricsHistoryDataset` ([#440](https://github.com/Galileo-Galilei/kedro-mlflow/pull/440))

## [0.11.10] - 2023-10-03

### Fixed

-   :bug: Avoid error when using `kedro==0.18.1` with `TemplatedConfigLoader` and no `mlflow.yml` configuration file ([#452, sami-sweng](https://github.com/Galileo-Galilei/kedro-mlflow/issues/452))

## [0.11.9] - 2023-07-23

### Fixed

-   :bug: Make `kedro-mlflow` hook log parameters when the project is configured with the `OmegaConfigLoader` instead of raising an error ([#430](https://github.com/Galileo-Galilei/kedro-mlflow/issues/430))

### Removed

-   :heavy_minus_sign: Drop support for `python=3.7` which has [reached end-of-life status](https://devguide.python.org/versions/) to prepare 0.19 ([#391](https://github.com/Galileo-Galilei/kedro-mlflow/issues/391))

## [0.11.8] - 2023-02-13

### Added

-   :sparkles: Added support for Mlflow 2.0 ([#390](https://github.com/Galileo-Galilei/kedro-mlflow/issues/390))

-   :sparkles: The `modelify` command now accepts a `--run-name` to specifiy the run name where the model is logged ([#408](https://github.com/Galileo-Galilei/kedro-mlflow/issues/408))

### Fixed

-   :memo: Update incorrect documentation about model registry with local relative filepath ([#400](https://github.com/Galileo-Galilei/kedro-mlflow/issues/400))

-   :bug: The `modelify` command now creates a conda environment based on your environment  python and kedro versions instead of hardcoded `python=3.7` and `kedro=0.16.5` ([#405](https://github.com/Galileo-Galilei/kedro-mlflow/issues/405))

-   :bug: The `modelify` command now uses correctly the `--pip-requirements` argument instead of raising an error ([#405](https://github.com/Galileo-Galilei/kedro-mlflow/issues/405))

-   :bug: The `modelify` command now uses `modelify`  as a default run name ([#408](https://github.com/Galileo-Galilei/kedro-mlflow/issues/408))

## [0.11.7] - 2023-01-28

### Added

-   :sparkles: Added a `MlflowModelRegistryDataSet`  in `kedro_mlflow.io.models` to enable fetching a mlflow model from the mlflow model registry by its name([#260](https://github.com/Galileo-Galilei/kedro-mlflow/issues/260))

### Fixed

-   :bug: Use  `__default__` as a run name if the pipeline is not specified in the `kedro run` commmand to avoid empty names ([#392](https://github.com/Galileo-Galilei/kedro-mlflow/issues/392))

## [0.11.6] - 2023-01-09

### Changed

-   :sparkles: `kedro-mlflow` now uses the default configuration (ignoring `mlflow.yml`) if an active run already exists in the process where the pipeline is started, and uses this active run for logging. This enables using ` kedro-mlflow`  with an orchestrator which starts mlflow itself before running kedro (e.g. airflow,  the `mlflow run` command, AzureML...) ([#358](https://github.com/Galileo-Galilei/kedro-mlflow/issues/358))

## [0.11.5] - 2022-12-12

### Added

-   :sparkles: Added an extra `server.mlflow_registry_uri` key in `mlflow.yml` to set the mlflow registry uri. ([#260](https://github.com/Galileo-Galilei/kedro-mlflow/issues/260))
-   :sparkles: Add support for authorization with expiring tokens by adding an extra `server.request_header_provider` entry in `mlflow.yml` ([#357](https://github.com/Galileo-Galilei/kedro-mlflow/issues/357))

### Fixed

-   :bug: `MlflowArtifactDataSet.load()` now correctly loads the artifact when both `artifact_path` and `run_id` arguments are specified. Previous fix in `0.11.4` did not work because when the file already exist locally, mlflow did not download it again so tests were incorrectly passing ([#362](https://github.com/Galileo-Galilei/kedro-mlflow/issues/362))

### Removed

-   :fire: :boom: Remove `reload_kedro_mlflow` line magic for notebook because kedro will deprecate the entrypoint in 0.18.3. It is still possible to access the mlflow client associated to the configuration in a notebook with `context.mlflow.server._mlflow_client` ([#349](https://github.com/Galileo-Galilei/kedro-mlflow/issues/349)). This is not considered as a breaking change since apparently no one uses it according to a [discussion with kedro's team](https://github.com/kedro-org/kedro/issues/878#issuecomment-1226545251).

## [0.11.4] - 2022-10-04

### Fixed

-   :bug: `MlflowArtifactDataSet.load()` now correctly loads the artifact when both `artifact_path` and `run_id` arguments are specified instead of raising an error ([#362](https://github.com/Galileo-Galilei/kedro-mlflow/issues/362))

## [0.11.3] - 2022-09-06

### Changed

-   :loud_sound: `kedro-mlflow` has its default logging level set to `INFO`. This was the default for `kedro<=0.18.1`. For `kedro>=0.18.2`, you can change the level in `logging.yml` ([#348](https://github.com/Galileo-Galilei/kedro-mlflow/issues/348))

### Fixed

-   :bug: `kedro-mlflow` now uses the `package_name` as experiment name by default if it is not specified. This is done to ensure consistency with the behaviour with no `mlflow.yml` file ([#328](https://github.com/Galileo-Galilei/kedro-mlflow/issues/328))
-   :memo: Update broken links to the most recent kedro and mlflow documentation

## [0.11.2] - 2022-08-28

### Changed

-   :sparkles: `kedro-mlflow` now runs even without a `mlflow.yml` file in your `conf/<env>` folder. As a consequence, running `kedro mlflow init` is now optional and should be only used for advanced configuration. ([#328](https://github.com/Galileo-Galilei/kedro-mlflow/issues/328))

## [0.11.1] - 2022-07-06

### Fixed

-   :bug: Make `pipeline_ml_factory` now correctly uses `kpm_kwargs` and `log_model_kwargs` instead of always using the default values. ([#329](https://github.com/Galileo-Galilei/kedro-mlflow/issues/329))
-   :bug: `kedro mlflow init` command no longer raises both a success and an error message when the command is failing. ([#336](https://github.com/Galileo-Galilei/kedro-mlflow/issues/336))

### Changed

-   :recycle: Refactor `KedroMlflowConfig` which no longer needs the `project_path` at instantiation. The uri validaiton is done at `setup()` time to be able to use the configuration not at a root of a kedro project. This is _not_ considered as a breaking change, because the recommended way to retrieve the config is to use `session.load_context().mlflow` which automatically calls `setup()` and hence behaviour inside a kedro project is unmodified. ([#314](https://github.com/Galileo-Galilei/kedro-mlflow/issues/314))

## [0.11.0] - 2022-06-18

### Added

-   :sparkles: :boom: The `MLFLOW_TRACKING_URI` environment variable is now used as the default tracking uri if the `server.mlflow_tracking_uri` config key is `None`. The `mlflow.yml` is changed to `server: mlflow_tracking_uri: null` to enforce this new behaviour as the default value. If the environment variable does not exists, it will behave like before. ([#321](https://github.com/Galileo-Galilei/kedro-mlflow/issues/321)).

### Changed

-   :recycle: :boom: Unify the `MlflowPipelineHook` and `MlflowNodeHook` in a single `MlflowHook` to ensure consistency in registration order ([#315](https://github.com/Galileo-Galilei/kedro-mlflow/issues/315))
-   :recycle: :technologist: :boom: The `get_mlflow_config` public function is removed. If you need to access the mlflow configuration, you can do it automatically in the context `mlflow` attribute, e.g. `session.load_context().mlflow` ([#310](https://github.com/Galileo-Galilei/kedro-mlflow/issues/310))

### Removed

-   :coffin: :boom: Remove unused `stores_environment_variables` configuration option. This key must be removed from `mlflow.yml`.
-   :arrow_up: :bug: Upgrade requirements to make support for `kedro>=0.18.1, kedro<0.19.0` explicit. This is the only valid compatibility range since `kedro-mlflow==0.10.0`, but requirements had not been updated yet ([#309](https://github.com/Galileo-Galilei/kedro-mlflow/issues/309)).

## [0.10.0] - 2022-05-15

### Added

-   :arrow_up: Add support for `kedro==0.18.1` which was broken due to kedro's removal of `_active_session` private global variable ([#309](https://github.com/Galileo-Galilei/kedro-mlflow/issues/309)).

### Fixed

-   :memo: Fix typo in documentation ([#302](https://github.com/Galileo-Galilei/kedro-mlflow/issues/302))

### Changed

-   :recycle: :boom: Refactor the `get_mlflow_config` function which now takes `context` instead of `session` as input ([#309](https://github.com/Galileo-Galilei/kedro-mlflow/issues/309))

### Removed

-   :boom: :arrow_down: Drop support for `kedro=0.18.0`. `kedro-mlflow` now supports only `kedro>=0.18.1, kedro<0.19.0` ([#309](https://github.com/Galileo-Galilei/kedro-mlflow/issues/309)).

## [0.9.0] - 2022-04-01

### Added

-   :sparkles: Add support for `kedro=0.18.X` ([#290](https://github.com/Galileo-Galilei/kedro-mlflow/issues/290))
-   :sparkles: `kedro-mlflow` is now available on `conda-forge` and can be installed with `conda install kedro-mlflow`. This is retroactive to `kedro-mlflow==0.8.1` ([#118](https://github.com/Galileo-Galilei/kedro-mlflow/issues/118))

### Removed

-   :boom: :wastebasket: Drop support for `kedro=0.17.X` ([#290](https://github.com/Galileo-Galilei/kedro-mlflow/issues/290))

## [0.8.1] - 2022-02-13

### Added

-   :sparkles: Open the UI in the default browser when the `mlflow_tracking_uri` in `mlflow.yml` is a http address instead of launching the ui server. ([#275](https://github.com/Galileo-Galilei/kedro-mlflow/issues/275))

### Fixed

-   :bug: Force the input dataset in `KedroPipelineModel` to be a `MemoryDataset` to remove unnecessary dependency to the underlying Kedro `AbstractDataset` used during training ([#273](https://github.com/Galileo-Galilei/kedro-mlflow/issues/273))
-   :bug: Make `MlflowArtifactDataset` correctly log in mlflow Kedro DataSets without a `_path` attribute like `kedro.io.PartitionedDataset`  ([#258](https://github.com/Galileo-Galilei/kedro-mlflow/issues/258)).
-   :bug: Automatically persist pipeline parameters when calling the `kedro mlflow modelify` command for consistency with how `PipelineML` objects are handled and for ease of use ([#282](https://github.com/Galileo-Galilei/kedro-mlflow/issues/282)).

## [0.8.0] - 2022-01-05

### Added

-   :sparkles: Add a `kedro mlflow modelify` command to export a pipeline as a mlflow model ([#261](https://github.com/Galileo-Galilei/kedro-mlflow/issues/261))
-   :memo: Format code blocks in documentation with `blacken-docs`
-   :construction_worker: Enforce the use of `black` and `isort` in the CI to enforce style guidelines for developers

### Changed

-   :sparkles: :boom: The `pipeline_ml_factory` accepts 2 new arguments `log_model_kwargs` (which will be passed _as is_ to `mlflow.pyfunc.log_model`) and `kpm_kwargs` (which will be passed _as is_ to `KedroPipelineModel`). This ensures perfect consistency with mlflow API and offers new possibility like saving the project source code alongside the model ([#67](https://github.com/Galileo-Galilei/kedro-mlflow/issues/67)). Note that `model_signature`, `conda_env` and `model_name` arguments are removed, and replace respectively by `log_model_kwargs["signature"]`, `log_model_kwargs["conda_env"]` and `log_model_kwargs["artifact_path"]`.
-   :sparkles: :boom: The `KedroPipelineModel` custom mlflow model now accepts any kedro `Pipeline` as input (provided they have a single DataFrame input and a single output because this is an mlflow limitation) instead of only `PipelineML` objects. This simplifies the API for user who want to customise the model logging ([#171](https://github.com/Galileo-Galilei/kedro-mlflow/issues/171)). `KedroPipelineModel.__init__` argument `pipeline_ml` is renamed `pipeline` to reflect this change.
-   :wastebasket: `kedro_mlflow.io.metrics.MlflowMetricsDataSet` is no longer deprecated because there is no alternative for now to log many metrics at the same time.
-   :boom: Refactor `mlflow.yml` to match mlflow's API ([#77](https://github.com/Galileo-Galilei/kedro-mlflow/issues/77)). To migrate projects with `kedro<0.8.0`, please update their `mlflow.yml` with `kedro mlflow init --force` command.

### Fixed

-   :bug: `KedroMlflowConfig.setup()` methods now sets the experiment globally to ensure all runs are launched under the experiment specified in the configuration even in interactive mode ([#256](https://github.com/Galileo-Galilei/kedro-mlflow/issues/256)).

### Removed

-   :fire: :boom: `KedroMlflowConfig` and `get_mlflow_config` were deprecated since `0.7.3` and are now removed from `kedro_mlflow.framework.context`. Direct import must now use `kedro_mlflow.config`.

## [0.7.6] - 2021-10-08

### Fixed

-   :bug: The reserved keyword "databricks" is no longer converted to a local filepath before setting the `MLFLOW_TRACKING_URI` to enable integration with databricks managed platform. ([#248](https://github.com/Galileo-Galilei/kedro-mlflow/issues/248))

## [0.7.5] - 2021-09-21

### Added

-   :sparkles: Add support for notebook use. When a notebook is opened via a kedro command (e.g. `kedro jupyter notebook`), you can call the `%reload_kedro_mlflow` line magic to setup mlflow configuration automatically. A `mlflow_client` to the database is also created available as a global variable ([#124](https://github.com/Galileo-Galilei/kedro-mlflow/issues/124)).
-   :memo: Add automatic API documentation through docstrings for better consistency between code and docs ([#110](https://github.com/Galileo-Galilei/kedro-mlflow/issues/110)). All docstrings are not updated yet and it will be a long term work.

### Changed

-   :recycle: `KedroMlflowConfig` was refactored with pydantic for improved type checking when loading configuration, overall robustness and autocompletion. Its keys have changed, but it is not considered as a user facing changes since the public function `get_mlflow_config()` and `KedroMlflowConfig().setup()` are not modified.

-   :wastebasket: The `kedro.framework.context` folder is moved to `kedro.config` for consistency with the Kedro repo structure: `get_mlflow_config` import must change from `from kedro_mlflow.framework.context import get_mlflow_config` to `from kedro_mlflow.config import get_mlflow_config`.

## [0.7.4] - 2021-08-30

### Added

-   :sparkles: Create an `MlflowMetricDataSet` to simplify the existing metric API. It enables logging a single float as a metric, eventually automatically increasing the "step" if the metric is going to be updated during time ([#73](https://github.com/Galileo-Galilei/kedro-mlflow/issues/73))
-   :sparkles: Create an `MlflowMetricHistoryDataSet` to simplify the existing metric API. It enables logging the evolution of a given metric during training. ([#73](https://github.com/Galileo-Galilei/kedro-mlflow/issues/73))

### Fixed

-   :bug: Dictionnary parameters with integer keys are now properly logged in mlflow when `flatten_dict_params` is set to `True` in the `mlflow.yml` instead of raising a `TypeError` ([#224](https://github.com/Galileo-Galilei/kedro-mlflow/discussions/224))
-   :bug: The user defined `sep` parameter of the `mlflow.yml` (defined in `node` section) is now used even if the parameters dictionnary has a depth>=2 ([#230](https://github.com/Galileo-Galilei/kedro-mlflow/issues/230))

### Changed

-   :recycle: Move `flatten_dict` function to `hooks.utils` folder and rename it `_flatten_dict` to make more explicit that it is not a user facing function which should not be used directly and comes with no guarantee. This is not considered as a breaking change since it is an undocumented function.
-   :wastebasket: Deprecate `MlflowMetricsDataSet` in favor of the 2 new datasets `MlflowMetricDataSet` and `MlflowMetricHistoryDataSet` newly added. It will be removed in `kedro-mlflow==0.8.0`.

## [0.7.3] - 2021-08-16

### Added

-   :sparkles: Update the `MlflowArtifactDataSet.load()` method to download the data from the `run_id` if it is specified instead of using the local filepath. This can be used for instance to continue training from a pretrained model or to retrieve the best model from an hyperparameter search ([#95](https://github.com/Galileo-Galilei/kedro-mlflow/issues/95))

## [0.7.2] - 2021-05-02

### Fixed

-   :bug: Remove global CLI command `new` (which was not implemented yet) to make project CLI commands available. It is not possible to have 2 CLI groups (one at global level , one at project level) because of a bug in `kedro==0.17.3` ([#193](https://github.com/Galileo-Galilei/kedro-mlflow/issues/193))

## [0.7.1] - 2021-04-09

### Added

-   :sparkles: It is now possible to deactivate tracking (for parameters and datasets) by specifying a key `disabled_tracking: pipelines: [<pipeline-name>]` in the `mlflow.yml` configuration file. ([#92](https://github.com/Galileo-Galilei/kedro-mlflow/issues/92))

-   :sparkles: The `kedro mlflow ui` command `host` and `port` keys can be overwritten at runtime ([#187](https://github.com/Galileo-Galilei/kedro-mlflow/issues/187))

### Fixed

-   :bug: The `kedro mlflow ui` command now reads properly the `ui:host` and `ui:port` keys from the `mlflow.yml` which were incorrectly ignored ([#187](https://github.com/Galileo-Galilei/kedro-mlflow/issues/187))

## [0.7.0] - 2021-03-17

### Added

-   :arrow_up: `kedro-mlflow` now supports `kedro>=0.17.1` ([#144](https://github.com/Galileo-Galilei/kedro-mlflow/issues/144)).

### Changed

-   :pushpin: Drop support for `kedro==0.17.0`, since the kedro core team [made a breaking change in `0.17.1`](https://github.com/quantumblacklabs/kedro/blob/master/RELEASE.md#breaking-changes-to-the-api). All future plugin updates will be only compatible with `kedro>=0.17.1`.

## [0.6.0] - 2021-03-14

### Added

-   :arrow_up: `kedro-mlflow` now supports `kedro==0.17.0` ([#144](https://github.com/Galileo-Galilei/kedro-mlflow/issues/144)). Since the kedro core team made a breaking change in the patch release `0.17.1`, it is not supported yet. They also [recommend to downgrade to 0.17.0 for stability](https://github.com/kedro-org/kedro/issues/716#issuecomment-793983298).
-   :memo: Updated documentation

### Fixed

-   :bug: The support of `kedro==0.17.0` automatically makes the CLI commands available when the configuration is declared in a `pyproject.toml` instead of a `.kedro.yml`, which was not the case in previous version despite we claim it was ([#157](https://github.com/Galileo-Galilei/kedro-mlflow/issues/157)).

### Changed

-   :pushpin: Drop support for `kedro==0.16.x`. All future plugin updates will be only compatible with `kedro>=0.17.0`.

## [0.5.0] - 2021-02-21

### Added

-   :sparkles: A new `long_parameters_strategy` key is added in the `mlflow.yml` (under in the hook/node section). You can specify different strategies (`fail`, `truncate` or `tag`) to handle parameters over 250 characters which cause crashes for some mlflow backend. ([#69](https://github.com/Galileo-Galilei/kedro-mlflow/issues/69))
-   :sparkles: Add an `env` parameter to `kedro mlflow init` command to specify under which `conf/` subfolder the `mlflow.yml` should be created. ([#159](https://github.com/Galileo-Galilei/kedro-mlflow/issues/159))
-   :sparkles: The input parameters of the `inference` pipeline of a `PipelineML` object are now automatically pickle-ised and converted as artifacts. ([#158](https://github.com/Galileo-Galilei/kedro-mlflow/issues/158))
-   :memo: [Detailed documentation on how to use `pipeline_ml_factory`](https://kedro-mlflow.readthedocs.io/en/0.5.0/source/05_framework_ml/index.html) function, and more generally on how to use `kedro-mlflow` as mlops framework. This comes from [an example repo `kedro-mlflow-tutorial`](https://github.com/Galileo-Galilei/kedro-mlflow-tutorial). ([#16](https://github.com/Galileo-Galilei/kedro-mlflow/issues/16))

### Fixed

-   :pushpin: Pin the kedro version to force it to be **strictly** inferior to `0.17` which is not compatible with current `kedro-mlflow` version ([#143](https://github.com/Galileo-Galilei/kedro-mlflow/issues/143))
-   :sparkles: It is no longer assumed for the project to run that the `mlflow.yml` is located under `conf/base`. The project will run as soon as the configuration file is discovered by the registered ConfigLoader ([#159](https://github.com/Galileo-Galilei/kedro-mlflow/issues/159))

### Changed

-   :zap: :boom: The `KedroPipelineModel.load_context()` method now loads all the `DataSets` in memory in the `DataCatalog`. It is also now possible to specify the `runner` to execute the model as well as the `copy_mode` when executing the inference pipeline (instead of deepcopying the datasets between each nodes which is kedro's default). This makes the API serving with `mlflow serve` command considerably faster (~20 times faster) for models which need compiling (e.g. keras, tensorflow ...) ([#133](https://github.com/Galileo-Galilei/kedro-mlflow/issues/133))
-   :sparkles: The CLI projects commands are now always accessible even if you have not called `kedro mlflow init` yet to create a `mlflow.yml` configuration file ([#159](https://github.com/Galileo-Galilei/kedro-mlflow/issues/159))

## [0.4.1] - 2020-12-03

### Added

-   :sparkles: It is now possible to supply credentials for the mlflow tracking server within `mlflow.yml` and `credentials.yml`. They will be exported as environment variables during the run. ([#31](https://github.com/Galileo-Galilei/kedro-mlflow/issues/31))

### Fixed

-   :bug: Fix `TypeError: unsupported operand type(s) for /: 'str' and 'str'` when using `MlflowArtifactDataSet` with `MlflowModelLocalFileSystemDataset` ([#116](https://github.com/Galileo-Galilei/kedro-mlflow/issues/116))
-   :memo: Fix various docs typo ([#6](https://github.com/Galileo-Galilei/kedro-mlflow/issues/6))
-   :bug: When the underlying Kedro pipeline fails, the associated mlflow run is now marked as 'FAILED' instead of 'FINISHED'. It is rendered with a red cross instead of the green tick in the mlflow user interface ([#121](https://github.com/Galileo-Galilei/kedro-mlflow/issues/121)).
-   :bug: Fix a bug which made `KedroPipelineModel` impossible to load if one of its artifact was a `MlflowModel<Saver/Logger>DataSet`. These datasets were not deepcopiable because of one their attributes was a module ([#122](https://github.com/Galileo-Galilei/kedro-mlflow/issues/122)).

### Changed

-   :memo: Refactor doc structure for readability ([#6](https://github.com/Galileo-Galilei/kedro-mlflow/issues/6))
-   :zap: :boom: The `KedroMlflowConfig` no longer creates the mlflow experiment and access to the mlflow tracking server when it is instantiated. A new `setup()` method sets up the mlflow configuration (tracking uri, credentials and experiment management) but must now be called explicitly. ([#97](https://github.com/Galileo-Galilei/kedro-mlflow/issues/97))

## [0.4.0] - 2020-11-03

### Added

-   :arrow_up: `kedro-mlflow` now supports `kedro>=0.16.5` ([#62](https://github.com/Galileo-Galilei/kedro-mlflow/issues/62))
-   :sparkles: `kedro-mlflow` now supports configuring the project in `pyproject.toml`  (_Only for kedro>=0.16.5_) ([#96](https://github.com/Galileo-Galilei/kedro-mlflow/issues/96))
-   :sparkles: `pipeline_ml_factory` now accepts that `inference` pipeline `inputs` may be in `training` pipeline `inputs` ([#71](https://github.com/Galileo-Galilei/kedro-mlflow/issues/71))
-   :sparkles: `pipeline_ml_factory` now infer automatically the schema of the input dataset to validate data automatically at inference time. The output schema can be declared manually in `model_signature` argument ([#70](https://github.com/Galileo-Galilei/kedro-mlflow/issues/70))
-   :sparkles: Add two DataSets for model logging and saving: `MlflowModelTrackingDataset` and `MlflowModelLocalFileSystemDataset` ([#12](https://github.com/Galileo-Galilei/kedro-mlflow/issues/12))
-   :sparkles: `MlflowPipelineHook` and `MlflowNodeHook` are now [auto-registered](https://docs.kedro.org/en/stable/hooks/introduction.html#registering-the-hook-implementation-with-kedro) if you use `kedro>=0.16.4` ([#29](https://github.com/Galileo-Galilei/kedro-mlflow/issues/29))

### Fixed

-   :zap: `get_mlflow_config` now uses the Kedro `ProjectContext` `ConfigLoader` to get configs ([#66](https://github.com/Galileo-Galilei/kedro-mlflow/issues/66)). This indirectly solves the following issues:
    -   `get_mlflow_config` now works in interactive mode if `load_context` is called  with a path different from the working directory ([#30](https://github.com/Galileo-Galilei/kedro-mlflow/issues/30))
    -   `kedro_mlflow` now works fine with `kedro jupyter notebook` independently of the working directory ([#64](https://github.com/Galileo-Galilei/kedro-mlflow/issues/64))
    -   You can use global variables in `mlflow.yml` which is now properly parsed if you use a `TemplatedConfigLoader` ([#72](https://github.com/Galileo-Galilei/kedro-mlflow/issues/72))
-   :bug: `MlflowMetricsHistoryDataset` now saves in the specified `run_id` instead of the current one when the prefix is not specified ([#62](https://github.com/Galileo-Galilei/kedro-mlflow/issues/62))
-   :memo: Other bug fixes and documentation improvements ([#6](https://github.com/Galileo-Galilei/kedro-mlflow/issues/6), [#99](https://github.com/Galileo-Galilei/kedro-mlflow/issues/99))

### Changed

-   :sparkles: :boom: The `KedroPipelineModel` now unpacks the result of the `inference` pipeline and no longer returns a dictionary with the name in the `DataCatalog` but only the predicted value ([#93](https://github.com/Galileo-Galilei/kedro-mlflow/issues/93))
-   :recycle: :boom: The `PipelineML.extract_pipeline_catalog` is renamed `PipelineML._extract_pipeline_catalog` to indicate it is a private method and is not intended to be used directly by end users who should rely on `PipelineML.extract_pipeline_artifacts` ([#100](https://github.com/Galileo-Galilei/kedro-mlflow/issues/100))
-   :building_construction: :boom: The `MlflowArtifactDataSet` is moved from `kedro_mlflow.io` folder to `kedro_mlflow.io.artifacts`. ([#109](https://github.com/Galileo-Galilei/kedro-mlflow/issues/109))
-   :building_construction: :boom: The `MlflowMetricsDataSet` is moved from `kedro_mlflow.io` folder to `kedro_mlflow.io.metrics`. ([#109](https://github.com/Galileo-Galilei/kedro-mlflow/issues/109))

### Removed

-   :recycle: :boom: `kedro mlflow init` command is no longer declaring hooks in `run.py`. You must now [register your hooks manually](https://kedro-mlflow.readthedocs.io/en/stable/source/02_getting_started/01_installation/02_setup.html#declaring-kedro-mlflow-hooks) in the `run.py` if you use `kedro>=0.16.0, <0.16.3` ([#62](https://github.com/Galileo-Galilei/kedro-mlflow/issues/62)).
-   :fire: Remove `pipeline_ml` function which was deprecated in 0.3.0. It is now replaced by `pipeline_ml_factory` ([#105](https://github.com/Galileo-Galilei/kedro-mlflow/issues/105))
-   :fire: Remove `MlflowDataSet` dataset which was deprecated in 0.3.0. It is now replaced by `MlflowArtifactDataSet` ([#105](https://github.com/Galileo-Galilei/kedro-mlflow/issues/105))

## [0.3.0] - 2020-10-11

### Added

-   :sparkles: Add dataset `MlflowMetricsDataSet` for metrics logging ([#9](https://github.com/Galileo-Galilei/kedro-mlflow/issues/9)) and update documentation for metrics.
-   :construction_worker: Add CI workflow `create-release` to ensure release consistency and up-to-date CHANGELOG. ([#57](https://github.com/Galileo-Galilei/kedro-mlflow/issues/57), [#68](https://github.com/Galileo-Galilei/kedro-mlflow/pull/68))
-   :memo: Add templates for issues and pull requests ([#57](https://github.com/Galileo-Galilei/kedro-mlflow/issues/57), [#68](https://github.com/Galileo-Galilei/kedro-mlflow/pull/68))

### Fixed

-   :bug: Versioned datasets artifacts logging are handled correctly ([#41](https://github.com/Galileo-Galilei/kedro-mlflow/issues/41))
-   :bug: MlflowDataSet handles correctly datasets which are inherited from AbstractDataset ([#45](https://github.com/Galileo-Galilei/kedro-mlflow/issues/45))
-   :zap: Change the test in `_generate_kedro_command` to accept both empty `Iterable`s(default in CLI mode) and `None` values (default in interactive mode) ([#50](https://github.com/Galileo-Galilei/kedro-mlflow/issues/50))
-   :zap: Force to close all mlflow runs when a pipeline fails. It prevents further execution of the pipeline to be logged within the same mlflow run_id as the failing pipeline. ([#10](https://github.com/Galileo-Galilei/kedro-mlflow/issues/10))
-   :memo: Fix various documentation typos ([#34](https://github.com/Galileo-Galilei/kedro-mlflow/pull/34), [#35](https://github.com/Galileo-Galilei/kedro-mlflow/pull/35), [#36](https://github.com/Galileo-Galilei/kedro-mlflow/pull/36) and more)
-   :memo: Update README (add badges for readibility, add a "main contributors" section to give credit, fix typo in install command, link to milestones for more up-to-date priorities) ([#57](https://github.com/Galileo-Galilei/kedro-mlflow/issues/57), [#68](https://github.com/Galileo-Galilei/kedro-mlflow/pull/68))
-   :construction_worker: Fix bug in CI deployment workflow and rename it to `publish` ([#57](https://github.com/Galileo-Galilei/kedro-mlflow/issues/57), [#68](https://github.com/Galileo-Galilei/kedro-mlflow/pull/68))
-   :bug: Fix a bug in `MlflowDataSet` which sometimes failed to log on remote storage (S3, Azure Blob storage) with underlying `log_artifacts` when the kedro's `AbstractDataset._filepath` was a `pathlib.PurePosixPath` object instead of a string ([#74](https://github.com/Galileo-Galilei/kedro-mlflow/issues/74)).
-   :construction_worker: Add a CI for release candidate creation and use actions to enforce semantic versioning and [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) format.

### Changed

-   :recycle: Remove `conda_env` and `model_name` arguments from `MlflowPipelineHook` and add them to `PipelineML` and `pipeline_ml`. This is necessary for incoming hook auto-discovery in future release and it enables having multiple `PipelineML` in the same project ([#58](https://github.com/Galileo-Galilei/kedro-mlflow/pull/58)). This mechanically fixes [#54](https://github.com/Galileo-Galilei/kedro-mlflow/issues/54) by making `conda_env` path absolute for airflow support.
-   :recycle: :boom: `flatten_dict_params`, `recursive` and `sep` arguments of the `MlflowNodeHook` are moved to the `mlflow.yml` config file to prepare plugin auto registration. This also modifies the `run.py` template (to remove the args) and the `mlflow.yml` keys to add a `hooks` entry. ([#59](https://github.com/Galileo-Galilei/kedro-mlflow/pull/59))
-   :construction_worker: Rename CI workflow to `test` ([#57](https://github.com/Galileo-Galilei/kedro-mlflow/issues/57), [#68](https://github.com/Galileo-Galilei/kedro-mlflow/pull/68))
-   :zap: The `input_name` attributes of `PipelineML` is now a python property and makes a check at setting time to prevent setting an invalid value. The check ensures that `input_name` is a valid input of the `inference` pipeline.

### Deprecated

-   :wastebasket: Deprecate `MlflowDataSet` which is renamed as `MlflowArtifactDataSet` for consistency with the other datasets. It will raise a `DeprecationWarning` in this realease, and will be totally supressed in next minor release. Please update your `catalog.yml` entries accordingly as soon as possible. ([#63](https://github.com/Galileo-Galilei/kedro-mlflow/issues/63))
-   :wastebasket: Deprecate `pipeline_ml` which is renamed as `pipeline_ml_factory` to avoid confusion between a `PipelineML` instance and the helper function to create `PipelineMl` instances from Kedro `Pipeline`s.

## [0.2.1] - 2018-08-06

### Added

:memo: Many documentation improvements:

-   Add a Code of conduct
-   Add a Contributing guide
-   Refactor README.md to separate clearly from documentation
-   Fix broken links
-   Fix bad markdown rendering
-   Split old README.md information in dedicated sections

### Changed

-   :bug: Enable `pipeline_ml` to accept artifacts (encoder, binarizer...) to be "intermediary" outputs of the pipeline and not only "terminal" outputs (i.e. node outputs which are not re-used as another node input). This closes a bug discovered in a more general discussion in [#16](https://github.com/Galileo-Galilei/kedro-mlflow/issues/16).
-   :recycle: Only non-empty CLI arguments and options are logged as tags in MLflow ([#32](https://github.com/Galileo-Galilei/kedro-mlflow/issues/16))

## [0.2.0] - 2020-07-18

### Added

-   :white_check_mark: Bump the codebase test coverage to 100% to improve stability
-   :rotating_light: Improve rendering of template with a trailing newline to make them  `black`-valid
-   :sparkles: Add a `PipelineML.extract_pipeline_artifacts` methods to make artifacts retrieving easier for a given pipeline
-   :tada: Use an official kedro release (`>0.16.0, <0.17.0`) instead of the development branch

### Changed

-   :building_construction: :boom: `hooks`, `context` and `cli` folders are moved to `framework` to fit kedro new folder architecture
-   :recycle: :boom: Rename `get_mlflow_conf` in `get_mlflow_config` for consistency (with `ConfigLoader`, `KedroMlflowConfig`...)
-   :recycle: :boom: Rename keys of `KedroMlflowConfig.to_dict()` to remove the "\_opts" suffix for consistency with the `KedroMlflowConfig.from_dict` method

### Fixed

-   :see_no_evil: Add `debug` folder to gitignore for to avoid involuntary data leakage
-   :bug: Remove the inadequate warning _"You have not initialized your project yet"_ when calling `kedro mlflow init`
-   :bug: Remove useless check to see if the commands are called inside a Kedro project since the commands are dynamically displayed based on whether the call is made inside a kedro project or not
-   :bug: Fix typos in error messages
-   :bug: Fix hardcoded path to the `run.py` template
-   :bug: Make not implemented function raise a `NotImplementError` instead of failing silently
-   :bug: Fix wrong parsing when the `mlflow_tracking_uri` key of the `mlflow.yml` configuration file was an absolute local path
-   :coffin: Remove unused `KedroMlflowContextClass`
-   :bug: Force the `MlflowPipelineHook.before_pipeline_run` method to set the `mlflow_tracking_uri` to the one from the configuration to enforce configuration file to be prevalent on environment variables or current active tracking uri in interactive mode
-   :bug: Fix wrong environment parsing case when passing a conda environment as a python dictionary in `MlflowPipelineHook`
-   :bug: Fix wrong artifact logging of `MlflowDataSet` when a run was already active and the save method was called in an interactive python session.
-   :recycle: :boom: Force the user to declare an `input_name` for a `PipelineMl` object to fix difficult inference of what is the pipeline input
-   :recycle: Update `run.py` template to fit kedro new one.
-   :recycle: Force `_generate_kedro_commands` to separate an option and its arguments with a "=" sign for readibility

## [0.1.0] - 2020-04-18

### Added

-   :sparkles: Add cli `kedro mlflow init` to udpdate the template and `kedro mlflow ui` to open `mlflow` user interface with your project configuration
-   :sparkles: Add hooks `MlflowNodeHook` and `MlflowPipelineHook` for parameters autologging and model autologging
-   :sparkles: Add `MlflowDataSet` for artifacts autologging
-   :sparkles: Add `PipelineMl` class and its `pipeline_ml` factory for pipeline packaging and service

[Unreleased]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/2.0.3...HEAD

[2.0.3]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/2.0.2...2.0.3

[2.0.2]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/2.0.1...2.0.2

[2.0.1]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/2.0.0...2.0.1

[2.0.0]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/1.0.2...2.0.0

[1.0.2]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/1.0.1...1.0.2

[1.0.1]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/1.0.0...1.0.1

[1.0.0]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.14.5...1.0.0

[0.14.5]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.14.4...0.14.5

[0.14.4]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.14.3...0.14.4

[0.14.3]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.14.2...0.14.3

[0.14.2]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.14.1...0.14.2

[0.14.1]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.14.0...0.14.1

[0.14.0]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.13.4...0.14.0

[0.13.4]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.13.3...0.13.4

[0.13.3]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.13.2...0.13.3

[0.13.2]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.13.1...0.13.2

[0.13.1]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.13.0...0.13.1

[0.13.0]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.12.2...0.13.0

[0.12.2]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.12.1...0.12.2

[0.12.1]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.12.0...0.12.1

[0.12.0]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.11.10...0.12.0

[0.11.10]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.11.9...0.11.10

[0.11.9]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.11.8...0.11.9

[0.11.8]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.11.7...0.11.8

[0.11.7]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.11.6...0.11.7

[0.11.6]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.11.5...0.11.6

[0.11.5]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.11.4...0.11.5

[0.11.4]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.11.3...0.11.4

[0.11.3]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.11.2...0.11.3

[0.11.2]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.11.1...0.11.2

[0.11.1]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.11.0...0.11.1

[0.11.0]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.10.0...0.11.0

[0.10.0]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.9.0...0.10.0

[0.9.0]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.8.1...0.9.0

[0.8.1]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.8.0...0.8.1

[0.8.0]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.7.6...0.8.0

[0.7.6]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.7.5...0.7.6

[0.7.5]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.7.4...0.7.5

[0.7.4]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.7.3...0.7.4

[0.7.3]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.7.2...0.7.3

[0.7.2]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.7.1...0.7.2

[0.7.1]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.7.0...0.7.1

[0.7.0]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.6.0...0.7.0

[0.6.0]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.5.0...0.6.0

[0.5.0]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.4.1...0.5.0

[0.4.1]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.4.0...0.4.1

[0.4.0]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.3.0...0.4.0

[0.3.0]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.2.1...0.3.0

[0.2.1]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.2.0...0.2.1

[0.2.0]: https://github.com/Galileo-Galilei/kedro-mlflow/compare/0.1.0...0.2.0

[0.1.0]: https://github.com/Galileo-Galilei/kedro-mlflow/releases/tag/0.1.0
