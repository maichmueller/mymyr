"""A setup of the A/B harness (encoding_ab.py) for the presets' history run as declarations of relation definitions:
the workload's encode call, with the history relations of its preset made by the executor of relation definitions
instead of the built-in history cells. The outputs are the same, so the harness compares them as usual."""

import importlib.util
from pathlib import Path


def declared(workload, context):
    from mymyr._core import _encoding

    _encoding._set_history_execution("declarations")
    spec = importlib.util.spec_from_file_location("encoding_ab_calls", Path(__file__).with_name("encoding_ab.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LegacyCall(workload, context)
