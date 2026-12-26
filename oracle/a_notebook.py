"""Execute the code cells of an upstream notebook without Jupyter or a licence.

run(path, ...) executes the cells in order in one namespace, inside a scratch directory:
  - `%%writefile` and `%%ampl_eval` cells are emulated, `%pip` and shell lines are dropped;
  - `ampl_notebook(...)` returns a plain AMPL object. The AMPL modules come from https://pypi.ampl.com and run with the
    demo limits (500 variables and constraints for linear models);
  - figures are drawn off screen.
"""

import io
import json
import os
import sys
import tempfile
import types
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from amplpy import AMPL, modules  # noqa: E402

modules.load()


def objective(ampl):
    return ampl.get_current_objective().value()


def run(path, capture, skip=(), replace=(), stop=None):
    """capture maps a cell index to {name: function of the namespace}, evaluated after that cell has run."""
    amplpy = sys.modules["amplpy"]
    original = amplpy.ampl_notebook
    amplpy.ampl_notebook = lambda *args, **kwargs: AMPL()
    if "yfinance" not in sys.modules:  # only imported, never called: the notebooks run on their synthetic prices
        sys.modules["yfinance"] = types.ModuleType("yfinance")
    cells = json.loads(Path(path).read_text())["cells"]
    ns = {"__name__": "__main__", "display": lambda *args, **kwargs: None}
    out, here = {}, os.getcwd()
    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        os.chdir(tmp)
        try:
            for n, cell in enumerate(cells):
                if stop is not None and n > stop:
                    break
                source = "".join(cell["source"])
                if cell["cell_type"] != "code" or n in skip:
                    continue
                for old, new in replace:
                    source = source.replace(old, new)
                if source.startswith("%%writefile"):
                    head, body = source.split("\n", 1)
                    Path(head.split()[-1]).write_text(body)
                elif source.startswith("%%ampl_eval"):
                    ns["ampl"].eval(source.split("\n", 1)[1])
                else:
                    lines = [ln for ln in source.split("\n") if not ln.lstrip().startswith(("%", "!"))]
                    exec(compile("\n".join(lines), f"{Path(path).name}[{n}]", "exec"), ns)
                plt.close("all")
                for name, fn in capture.get(n, {}).items():
                    value = fn(ns)
                    if name.endswith("[]"):
                        out.setdefault(name[:-2], []).append(value)
                    else:
                        out[name] = value
        finally:
            os.chdir(here)
            amplpy.ampl_notebook = original
    return out
