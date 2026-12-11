import pytest

from kedro_mlflow.io.models.mlflow_abstract_model_dataset import (
    MlflowAbstractModelDataset,
)


def test_mlflow_abstract_model_dataset_old_name_is_deprecated():
    with pytest.warns(FutureWarning, match="use 'MlflowAbstractModelDataset'"):
        from kedro_mlflow.io.models.mlflow_abstract_model_dataset import (
            MlflowAbstractModelDataSet,
        )

    # classes which subclass the old name keep working
    assert MlflowAbstractModelDataSet is MlflowAbstractModelDataset


def test_mlflow_abstract_model_dataset_unknown_attribute_raises():
    import kedro_mlflow.io.models.mlflow_abstract_model_dataset as module

    with pytest.raises(AttributeError, match="has no attribute 'unknown'"):
        module.unknown  # noqa: B018
