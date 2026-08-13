"""Stage-1 scaffold test: every module imports; backend placeholders signal unavailable."""

import importlib

import pytest

MODULES = [
    "cambia",
    "cambia.cache_teacher",
    "cambia.config",
    "cambia.data",
    "cambia.eval",
    "cambia.kernels",
    "cambia.losses",
    "cambia.modeling_cambia",
    "cambia.router",
    "cambia.telemetry",
    "cambia.train",
]


@pytest.mark.parametrize("name", MODULES)
def test_importable(name):
    importlib.import_module(name)


@pytest.mark.parametrize("name", ["cambia.kernels.metal", "cambia.kernels.hip"])
def test_backend_placeholders_signal_unavailable(name):
    # The backend contract (AUM pattern): ImportError == backend unavailable.
    with pytest.raises(ImportError, match="kernel_backend='reference'"):
        importlib.import_module(name)
