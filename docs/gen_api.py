"""
Writes the API reference.
"""
import ast
import os
import re


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "reference", "api")
GEN = os.path.join(OUT, "generated")


def module_file(module):
    """Source file of a dotted module name `pyMBTSA.pkg.module`."""
    return os.path.join(ROOT, *module.split(".")[1:]) + ".py"


def public_functions(module):
    """Public functions of a module, in the order of the source."""
    tree = ast.parse(open(module_file(module), encoding="utf-8").read())
    return [f"{module}.{n.name}" for n in tree.body
            if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]


def node_of(path):
    """AST node of `pyMBTSA.pkg.module.Name[.member]`."""
    parts = path.split(".")
    for k in range(len(parts) - 1, 1, -1):
        f = os.path.join(ROOT, *parts[1:k]) + ".py"
        if not os.path.exists(f):
            f = os.path.join(ROOT, *parts[1:k], "__init__.py")
        if os.path.exists(f):
            node = ast.parse(open(f, encoding="utf-8").read())
            for name in parts[k:]:
                node = next(n for n in node.body
                            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
            return node
    raise KeyError(path)


def summary(path):
    """First sentence of the docstring."""
    doc = ast.get_docstring(node_of(path)) or ""
    first = doc.strip().split("\n\n")[0].replace("\n", " ")
    sentence = re.split(r"(?<!Eq)(?<!Eqs)(?<!al)(?<!Tab)(?<!Fig)(?<!Sec)(?<!e\.g)\.\s", first)[0]
    return sentence.rstrip(".")


def short(path):
    """Name as written in the code: Class.method or function."""
    parts = path.split(".")
    return ".".join(parts[-2:]) if parts[-2][:1].isupper() else parts[-1]


def title(path):
    """Page title: a class name as is, a function name in words."""
    name = path.split(".")[-1]
    return name if name[:1].isupper() else name.replace("_", " ").capitalize()


def write_function_page(path):
    """Writes the mkdocstrings page of one function or class (classes without members)."""
    is_class = isinstance(node_of(path), ast.ClassDef)
    options = "      members: false\n" if is_class else ""
    with open(os.path.join(GEN, f"{path}.md"), "w", encoding="utf-8") as f:
        f.write(f"# {title(path)}\n\n::: {path}\n    options:\n      heading_level: 2\n{options}")


def table(paths):
    """Markdown table of links and one-sentence summaries of `paths`."""
    rows = ["| Name | Description |", "|---|---|"]
    for p in paths:
        stub = short(p) if isinstance(node_of(p), ast.ClassDef) else f"{short(p)}(...)"
        rows.append(f"| [`{stub}`](generated/{p}.md) | {summary(p)} |")
    return "\n".join(rows)


SECTIONS = {
    "pipeline": ("Pipeline",
                 "A `Pipeline` reads and checks one input file, then runs the complete cycle or one zone.",
                 "from pyMBTSA import Pipeline, CycleResult",
                 [(None, ["pyMBTSA.cycle.pipeline.Pipeline",
                          "pyMBTSA.cycle.pipeline.Pipeline.run",
                          "pyMBTSA.cycle.pipeline.Pipeline.run_zone",
                          "pyMBTSA.cycle.pipeline.CycleResult"])]),
    "case": ("Reading a case",
             "An input file is read into a dict, changed if needed, and checked when a `Pipeline` is built from it.",
             "from pyMBTSA import read_case, load_case, CaseError, set_log_level",
             [(None, ["pyMBTSA.cycle.case.read_case", "pyMBTSA.cycle.case.load_case",
                      "pyMBTSA.cycle.case.CaseError", "pyMBTSA.utils.logs.set_log_level"])]),
    "export": ("Export",
               "The results of a cycle are written as CSV tables, from the result in memory or from a results folder.",
               "from pyMBTSA import export_results",
               [(None, ["pyMBTSA.cycle.export.export_results"])]),
    "plots": ("Plots",
              "Figures and animations of the results. The functions need the extra `plots`, installed with `pip install -e \".[plots]\"`.",
              "from pyMBTSA.plots import plot_cycle_profiles, animate_cycle",
              [("Cycle", ["pyMBTSA.plots.cycle_profiles.plot_cycle_profiles",
                          "pyMBTSA.plots.animation.animate_cycle",
                          "pyMBTSA.plots.run.plot_run"]),
               ("One zone", ["pyMBTSA.plots.profiles.plot_zone_profiles",
                             "pyMBTSA.plots.evolution.plot_zone_time",
                             "pyMBTSA.plots.animation.animate_zone"]),
               ("Passes, meshes and measurements", ["pyMBTSA.plots.cycles.plot_cycles",
                                                    "pyMBTSA.plots.mesh_study.plot_mesh_study",
                                                    "pyMBTSA.plots.comparison.plot_comparison"]),
               ("Profile tables", ["pyMBTSA.plots.cycle_profiles.cycle_profiles",
                                   "pyMBTSA.plots.cycle_profiles.save_cycle_profiles"])]),
    "mesh-convergence": ("Mesh convergence",
                         "One zone is run on several meshes and each quantity of interest is judged by the grid convergence index (Celik et al., 2008).",
                         "from pyMBTSA import mesh_study, gci_celik, is_converged, zone_qois",
                         [(None, ["pyMBTSA.numerics.mesh_convergence.mesh_study",
                                  "pyMBTSA.numerics.mesh_convergence.gci_celik",
                                  "pyMBTSA.numerics.mesh_convergence.is_converged",
                                  "pyMBTSA.numerics.mesh_convergence.gci_accepted",
                                  "pyMBTSA.numerics.mesh_convergence.judge_triplet",
                                  "pyMBTSA.numerics.mesh_convergence.absolute_tol",
                                  "pyMBTSA.numerics.mesh_convergence.zone_qois"])]),
    "tracking": ("Tracking",
                 "A tracker follows a run as it happens. `Pipeline.run` and `Pipeline.run_zone` call its hooks at the start, after each zone and each pass, and at the end.",
                 "from pyMBTSA.tracking import Tracker, ClearMLTracker",
                 [("Tracker", ["pyMBTSA.tracking.Tracker", "pyMBTSA.tracking.Tracker.start",
                               "pyMBTSA.tracking.Tracker.zone_done",
                               "pyMBTSA.tracking.Tracker.pass_done",
                               "pyMBTSA.tracking.Tracker.finish",
                               "pyMBTSA.tracking.Tracker.fail"]),
                  ("ClearML", ["pyMBTSA.tracking.clearml.ClearMLTracker",
                               "pyMBTSA.tracking.clearml.ClearMLTracker.close"])]),
    "metrics": ("Metrics",
                "Definitions of purity and recovery, shared by the simulation and the comparison with measurements.",
                "from pyMBTSA.analysis import metrics",
                [(None, public_functions("pyMBTSA.analysis.metrics"))]),
    "correlations": ("Correlations",
                     "Functions of the closure relations. The [Correlations](../../library/correlations.md) page gives the one each zone uses and how to choose it in the input file.",
                     "from pyMBTSA.correlations import adsorption, heat_transfer, mass_transfer, momentum",
                     [("Adsorption", public_functions("pyMBTSA.correlations.adsorption")),
                      ("Heat transfer", public_functions("pyMBTSA.correlations.heat_transfer")),
                      ("Mass transfer", public_functions("pyMBTSA.correlations.mass_transfer")),
                      ("Momentum", public_functions("pyMBTSA.correlations.momentum"))]),
}


def main():
    """Regenerates every section page and function page."""
    os.makedirs(GEN, exist_ok=True)
    for f in os.listdir(GEN):
        os.remove(os.path.join(GEN, f))
    for page, (name, intro, imports, groups) in SECTIONS.items():
        text = [f"# {name}", "", intro, "", "```python", imports, "```", ""]
        for heading, paths in groups:
            if heading:
                text += [f"## {heading}", ""]
            text += [table(paths), ""]
            for p in paths:
                write_function_page(p)
        with open(os.path.join(OUT, f"{page}.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(text))


if __name__ == "__main__":
    main()
