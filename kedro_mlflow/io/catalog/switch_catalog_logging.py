from kedro_mlflow.io._logging_activation import LoggingActivationMixin


def switch_catalog_logging(catalog, logging_flag=True):
    for dataset in catalog.values():
        if isinstance(dataset, LoggingActivationMixin):
            dataset._logging_activated = logging_flag
