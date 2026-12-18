# Deployment patterns for kedro pipelines as model

A step by step tutorial with code is available in the [kedro-mlflow-tutorial repository on github](https://github.com/Galileo-Galilei/kedro-mlflow-tutorial#serve-the-inference-pipeline-to-an-end-user) which explains how to serve the pipeline as an API or a batch.

## Deploying a KedroPipelineModel

::::{tab-set}

:::{tab-item} Reuse from a python script

```{note}
See tutorial:  <https://github.com/Galileo-Galilei/kedro-mlflow-tutorial?tab=readme-ov-file#scenario-1-reuse-from-a-python-script>
```

If you want to load and predict with your model from python, the ``load_model`` function of mlflow is what you need:

```python
PROJECT_PATH = r"<your/project/path>"
RUN_ID = "<your-run-id>"

from kedro.framework.startup import bootstrap_project
from kedro.framework.session import KedroSession
from mlflow.pyfunc import load_model

bootstrap_project(PROJECT_PATH)
session = Kedrosession.create(
    session_id=1,
    project_path=PROJECT_PATH,
    package_name="kedro_mlflow_tutorial",
)
local_context = session.load_context()  # setup mlflow config

instances = local_context.io.load("instances")
model = load_model(f"runs:/{RUN_ID}/kedro_mlflow_tutorial")

predictions = model.predict(
    instances
)  # runs ``session.run(pipeline=inference)`` with the artifacts created ruing training. You should see the kedro logs.
```

The ``predictions`` object is a ``pandas.DataFrame`` and can be handled as usual.
:::

:::{tab-item} Reuse in a kedro pipeline

```{note}
See tutorial: <https://github.com/Galileo-Galilei/kedro-mlflow-tutorial?tab=readme-ov-file#scenario-2-reuse-in-a-kedro-pipeline>
```

Say that you want to reuse this trained model in a kedro Pipeline, like the user_app. The easiest way to do it is to add the model in the catalog.yml file

```yaml
pipeline_inference_model:
  type: kedro_mlflow.io.models.MlflowModelLoggerDataSet
  flavor: mlflow.pyfunc
  pyfunc_workflow: python_model
  artifact_path: kedro_mlflow_tutorial  # the name of your mlflow folder = the model_name in pipeline_ml_factory
  run_id: <your-run-id>  # put it in globals.yml to help people find out what to modify
```

Then you can reuse it in a node to predict with this model which is the entire inference pipeline at the time you launched the training.

```python
# nodes.py
def predict_from_model(model, data):
    return model.predict(data)


# pipeline.py
def create_pipeline():
    return pipeline(
        [
            node(
                func=predict_from_model,
                inputs={"model": pipeline_inference_model, "data": "validation_data"},
            )
        ]
    )
```

:::

:::{tab-item} Serve the model with mlflow

```{note}
See tutorial: <https://github.com/Galileo-Galilei/kedro-mlflow-tutorial?tab=readme-ov-file#scenario-3-serve-the-model-with-mlflow>
```

Mlflow provide helpers to serve the model as an API with one line of code:

``mlflow models serve -m "runs:/<your-model-run-id>/kedro_mlflow_tutorial"``

This will serve your model as an API (beware: there are known issues on windows). You can test it with:
``curl -d "{\"columns\":[\"text\"],\"index\":[0,1],\"data\":[[\"This movie is cool\"],[\"awful film\"]]}" -H "Content-Type: application/json"  localhost:5000/invocations``
:::

::::

## Frequently asked questions

:::{dropdown} How can I pass parameters at runtime to a ``KedroPipelineModel``?

Since ``kedro-mlflow>0.14.0``, you can pass parameters when predicting with  a ``KedroPipelineModel`` object.

We assume you've trained a model with ``pipeline_factory_function``. First, load the model, e.g. through the catalog or as described in the previous section:

```yaml
# catalog.yml
pipeline_inference_model:
    type: kedro_mlflow.io.models.MlflowModelTrackingDataset
    flavor: mlflow.pyfunc
    pyfunc_workflow: python_model
    artifact_path: kedro_mlflow_tutorial  # the name of your mlflow folder = the model_name in pipeline_ml_factory
    run_id: <your-run-id>  
```

Then, pass params as a dict under the ``params`` argument of the ``predict`` method:

```python
catalog.load("pipeline_inference_model")  # You can also load it in a node "as usual"
predictions = model.predict(input_data, params={"my_param": "<my_param_value>"})
```

```{warning}
This will only work if ``my_param`` is a parameter (i.e. prefixed with ``params:``) of the inference pipeline.
```

```{tip}
Available params are visible in the model signature in the UI
```

:::

:::{dropdown} How can I change the runner at runtime when predicting with a ``KedroPipelineModel``?

Assuming the syntax of previous section, a special key in "params" is reserved for the kedro runner:

```python
catalog.load("pipeline_inference_model")
predictions = model.predict(
    input_data, params={"my_param": "<my_param_value>", "runner": "ThreadRunner"}
)
```

```{tip}
You can pass any kedro runner, or even a custom runner by using the path to the module: ``params={"runner": "my_package.my_module.MyRunner"}``
```

:::

:::{dropdown} Can I serve a ``KedroPipelineModel`` in a multi-threaded server, e.g. a FastAPI app?

Yes. A loaded ``KedroPipelineModel`` can be shared by all the threads of a server, for instance by the pool of 40 threads in which FastAPI runs its sync endpoints.

- The inputs of the inference pipeline which come from the training (the artifacts, e.g. your fitted model or encoder, and the parameters) are loaded **once**, when the model is loaded, and **shared** by all the predictions, including concurrent ones. The memory used by the model does not grow with the number of concurrent predictions.
- Each prediction gets its own input, intermediate datasets and runtime parameters (``params``): concurrent predictions never see each other's data.

Since the artifacts are shared, **the nodes of your inference pipeline must not modify them** (e.g. ``model.n_jobs = 4`` or ``encoder.fit(data)`` in a node): the modification would be visible to the next and concurrent predictions. Python cannot make an arbitrary object immutable, so this is not enforced. If a node needs to modify an artifact, give each prediction its own copy with the ``deepcopy`` copy mode, at the cost of one copy per prediction:

```python
pipeline_ml_factory(
    training=...,
    inference=...,
    input_name="instances",
    kpm_kwargs={"copy_mode": {"model": "deepcopy"}},
)
```

```{warning}
The objects you use in your inference pipeline (your node functions, your model) must be thread-safe to be shared by several threads:
- ``scikit-learn`` predictions and ``torch`` forward passes in ``eval`` mode are safe;
- ``keras`` compiles the model during the first predictions;
- an ``ultralytics`` YOLO model serialises its own ``predict`` calls with a lock, but tracking, ``set_classes`` and prompts are not thread-safe (see [their guide](https://docs.ultralytics.com/guides/yolo-thread-safe-inference)): use the ``deepcopy`` copy mode or ``max_concurrency=1`` (see below) for such a model.
```

If your inference pipeline is not thread-safe, or to bound the memory used by deep copied artifacts, limit the number of predictions which run at the same time with ``max_concurrency``. The other predictions wait for their turn, and the artifacts stay in memory once:

```python
pipeline_ml_factory(
    training=...,
    inference=...,
    input_name="instances",
    kpm_kwargs={"max_concurrency": 1},  # one prediction at a time
)
```

The value is logged in the mlflow ``model_config`` of the model (``None``, i.e. no limit, by default), so you can change it when you load the model, without logging it again:

```python
model = mlflow.pyfunc.load_model(model_uri, model_config={"max_concurrency": 1})
```

With ``mlflow models serve``, which has no option for it, use mlflow's ``MLFLOW_PYFUNC_INFERENCE_CONFIG='{"max_concurrency": 1}'`` environment variable.

```{note}
- The effect on the throughput depends on your libraries. A model which holds the Python GIL during its predictions (e.g. ``scikit-learn`` models) is often faster with ``max_concurrency=1``, since the threads no longer compete for the GIL. Libraries which release the GIL and predict in parallel (e.g. ``torch``, ``tensorflow``) are slower.
- The whole prediction waits for its turn, with no timeout: a stuck prediction blocks the waiting ones.
- mlflow only lets you override the keys present in the ``model_config`` when the model was logged. ``pipeline_ml_factory`` and ``kedro mlflow modelify`` always log ``max_concurrency``. Models logged with ``kedro-mlflow<2.1.0``, or with ``mlflow.pyfunc.log_model`` without ``model_config``, ignore the override (mlflow logs a warning): log them again, with ``model_config={"max_concurrency": None}``.
```

```{tip}
When the model is loaded, a warning is logged for each artifact which is deep copied at each prediction (``copy_mode="deepcopy"``, or ``copy_mode=None`` for objects which are not pandas or numpy objects, since kedro then infers ``deepcopy``). If your inference pipeline does not modify it, log the model with ``kpm_kwargs={"copy_mode": "assign"}`` (the default of ``pipeline_ml_factory``) or ``kedro mlflow modelify --copy-mode assign``.
```

:::

:::{dropdown} Can I load a ``KedroPipelineModel`` with another version of ``kedro`` than the one used for training?

Yes, within the same major version of ``kedro``. Since ``kedro-mlflow==2.1.0``, the ``DataCatalog`` of the model is not pickled: each dataset is stored as its configuration (as written in your ``catalog.yml`` when possible, else built from the dataset init arguments), and the catalog is recreated with the installed ``kedro`` version when the model is loaded. Parameters are stored as raw values inside the model. Models logged with older ``kedro-mlflow`` versions are also rebuilt on a best effort basis.

```{warning}
- A dataset which cannot be described with builtin types only (e.g. a dataset which takes a python object as argument) is still pickled in the model, and a warning is raised when the model is created. With ``pipeline_ml_factory``, this warning is also raised at the start of ``kedro run``, before the training. Such a model may not be loadable with another version of ``kedro`` or of the dataset library: declare the dataset in your ``catalog.yml`` with builtin arguments only to avoid it.
- Credentials are never stored in the model: the inputs of the inference pipeline are logged as local mlflow artifacts and do not need them.
- The classes of your datasets and the functions of your nodes must still be importable when the model is loaded.
```

:::
