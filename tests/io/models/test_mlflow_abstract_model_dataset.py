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
