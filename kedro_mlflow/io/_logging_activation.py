class LoggingActivationMixin:
    """Mixin for the datasets which log in mlflow.

    The logging can be deactivated for a whole pipeline run (with
    ``switch_catalog_logging``), e.g. to avoid that saving a dataset creates an mlflow
    run when the tracking is disabled for the pipeline. It is activated by default.
    """

    # class default: also applies to datasets unpickled from older versions
    _logging_activated_flag: bool = True

    @property
    def _logging_activated(self) -> bool:
        return self._logging_activated_flag

    @_logging_activated.setter
    def _logging_activated(self, flag: bool) -> None:
        if not isinstance(flag, bool):
            raise ValueError(f"_logging_activated must be a boolean, got {type(flag)}")
        self._logging_activated_flag = flag
