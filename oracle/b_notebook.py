"""Execute an upstream AMPL Colab notebook outside Jupyter.

Cells run in order in a scratch directory with a few shims: ampl_notebook()
returns a plain AMPL object, the %%ampl_eval and %%writefile magics are
emulated, repository URLs point to the local checkout, plots are not shown and
commercial solvers are replaced by open source ones. Every solve is recorded.
AMPL runs with the bundled demo licence, which limits the size of a model.
"""

import contextlib
import io
import json
import os
import re
import tempfile
from pathlib import Path

import amplpy
import matplotlib

matplotlib.use("Agg")

RAW = r"https://(?:raw\.githubusercontent\.com/ampl/(?:colab\.ampl\.com|amplcolab)|github\.com/ampl/(?:colab\.ampl\.com|amplcolab)/raw)/(?:refs/heads/)?(?:master|main)"
OriginalAMPL = amplpy.AMPL


class Recorder(OriginalAMPL):
    """AMPL object that remembers the result of every solve."""

    solves = []

    def _record(self):
        objectives = {}
        for name, objective in self.get_objectives():
            with contextlib.suppress(Exception):
                objectives[name] = objective.value()
        Recorder.solves.append({"result": self.get_value("solve_result"), "objectives": objectives})

    def solve(self, *args, **kwargs):
        value = super().solve(*args, **kwargs)
        self._record()
        return value

    def eval(self, statements, *args, **kwargs):
        value = super().eval(statements, *args, **kwargs)
        if re.search(r"^\s*solve\b", statements, flags=re.M):
            self._record()
        return value


def run(path, upstream, replace=(), skip=(), only=None, namespace=None, verbose=False, after=None):
    """Return (namespace, solves). `replace` holds (old, new) pairs applied to the cell sources.

    `after` is code that is run at the end.
    """
    cells = json.loads((Path(upstream) / path).read_text())["cells"]
    Recorder.solves = []
    amplpy.AMPL = Recorder
    log = io.StringIO()
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as scratch:
        os.chdir(scratch)  # before AMPL starts, so that it finds the files written by the cells
        try:
            main = Recorder()
            amplpy.ampl_notebook = lambda *args, main=main, **kwargs: main
            space = {"__name__": "__main__", "ampl": main, "display": lambda *args: None} | (namespace or {})
            for number, cell in enumerate(cells):
                if cell["cell_type"] != "code" or number in skip or (only is not None and number not in only):
                    continue
                source = re.sub(RAW, str(upstream), "".join(cell["source"]))
                for old, new in replace:
                    source = source.replace(old, new)
                magic, _, body = source.lstrip().partition("\n")
                with contextlib.nullcontext() if verbose else contextlib.redirect_stdout(log):
                    if magic.startswith("%%ampl_eval"):
                        space["ampl"].eval(body)
                    elif magic.startswith("%%writefile"):
                        Path(magic.split()[-1]).write_text(body)
                    elif magic.startswith("%%"):
                        raise ValueError(f"cell {number}: unsupported magic {magic}")
                    else:
                        lines = [line for line in source.split("\n") if not re.match(r"\s*[%!]", line)]
                        try:
                            exec(compile("\n".join(lines), f"{path}[{number}]", "exec"), space)
                        except Exception as error:
                            raise RuntimeError(f"{path} cell {number}: {error!r}") from error
            if after:
                with contextlib.nullcontext() if verbose else contextlib.redirect_stdout(log):
                    exec(after, space)
        finally:
            os.chdir(here)
            amplpy.AMPL = OriginalAMPL
    space["_log"], space["_solves"] = log.getvalue(), Recorder.solves
    return space, Recorder.solves
