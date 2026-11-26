"""
Plan the runs of each step of the protocol for one case.
"""
import copy
import hashlib
import json
import logging
import math
import os
import subprocess

import yaml

from pyMBTSA.convergence_study.protocol import ZONE_STEPS
from pyMBTSA.cycle import zones as zc
from pyMBTSA.cycle.case import read_case


log = logging.getLogger(__name__)

GLOBAL_KEYS = {"steady_rtol", "steady_atol"}

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "results", "convergence_study")


def sha(obj, n=None) -> str:
    """
    Fingerprint of a JSON-serializable object: sha1 of its JSON with the keys sorted.

    Args:
        obj: Object to fingerprint.
        n (int, optional): Keep only the first n characters; all 40 when None.

    Returns:
        str: Hex digest, e.g. "3b177a1f" with n = 8.
    """
    text = json.dumps(obj, sort_keys=True, default=str)
    digest = hashlib.sha1(text.encode()).hexdigest()
    if n:
        return digest[:n]
    return digest


def file_sha(path) -> str:
    """
    Fingerprint of a file: sha1 of its bytes.

    Args:
        path (str): The file.

    Returns:
        str: Hex digest.
    """
    with open(path, "rb") as fh:
        return hashlib.sha1(fh.read()).hexdigest()


def library_version() -> tuple:
    """
    Version of pyMBTSA: the git commit and the uncommitted changes to it.

    Only the .py files count: the case enters the hash of a run through its own input file
    (which carries its material), so editing inputs/ or materials/ does not change the
    version of the library.

    Returns:
        tuple: ({"commit", "modified", "diff_sha"}, diff). diff_sha is None when the code
            is clean; diff includes untracked .py files.

    Outside a git repository (an installed copy), the commit is the package version and the
    code counts as clean.
    """
    def git(*arguments):
        result = subprocess.run(["git", "-C", ROOT, *arguments],
                                capture_output=True, text=True, check=True)
        return result.stdout

    try:
        commit = git("rev-parse", "HEAD").strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        from importlib.metadata import PackageNotFoundError, version as package_version
        try:
            commit = "v" + package_version("pyMBTSA")
        except PackageNotFoundError:
            commit = "unknown"
        return dict(commit=commit, modified=False, diff_sha=None), ""

    diff = git("diff", "HEAD", "--", "*.py")

    for line in git("status", "--porcelain").splitlines():
        if line.startswith("??") and line.endswith(".py"):
            new_file = line[3:]
            with open(os.path.join(ROOT, new_file), encoding="utf-8") as fh:
                diff += f"\n--- new file {new_file}\n" + fh.read()

    modified = bool(diff.strip())
    if modified:
        diff_sha = sha(diff)
    else:
        diff_sha = None

    version = dict(commit=commit, modified=modified, diff_sha=diff_sha)
    return version, diff


def version_key(version) -> str:
    """
    Short text of the version, used in the hash of the runs.

    Args:
        version (dict): Output of library_version()[0].

    Returns:
        str: "1a2b3c4d" (clean) or "1a2b3c4d+9f8e7d6c" (commit + diff).
    """
    key = version["commit"][:8]
    if version.get("diff_sha"):
        key += f"+{version['diff_sha'][:8]}"
    return key


class Study:
    """
    Folder of the convergence study of one case.

    Creating it reads the case, applies the protocol's case_overrides, creates the folder
    and writes protocol.yaml.

    Args:
        input_path (str): YAML of the case (inputs/<case>.yaml).
        out_dir (str, optional): Folder of the studies; DEFAULT_OUT when None.
        protocol (dict, optional): Merged protocol; protocol.load() when None.
        project_root (str, optional): Root of the ClearML projects; the protocol's when
            None.

    Attributes:
        protocol (dict): The protocol.
        input (str): Absolute path of the input.
        d (dict): The input with the case overrides.
        zones (list[str]): Zones of the case.
        case (str): Case name plus case_suffix; name of the study folder.
        project_root (str): Root of the ClearML projects.
        case_folder (str): ClearML folder of the case.
        path (str): The study folder.
    """

    def __init__(self, input_path: str, out_dir: str = None, protocol: dict = None,
                 project_root: str = None):
        from pyMBTSA.convergence_study import protocol as proto

        if protocol is None:
            protocol = proto.load()
        self.protocol = protocol

        self.input = os.path.abspath(input_path)
        self.d = read_case(self.input)
        self.zones = list(self.d["case"]["zones"])

        for key, value in protocol["case_overrides"].items():
            if key == "numerics.N" and not isinstance(value, dict):
                value = {z: int(value) for z in self.zones}
            set_key(self.d, key, value)

        self.case = self.d["case"]["name"] + protocol["case_suffix"]
        self.project_root = project_root or protocol["project_root"]

        self.case_folder = protocol.get("case_folder")
        if not self.case_folder:
            self.case_folder = "case_" + self.d["case"]["name"]
            log.warning(f"convergence_study: case_folder not given in the protocol, "
                        f"ClearML folder {self.case_folder}")

        self.path = os.path.join(os.path.abspath(out_dir or DEFAULT_OUT), self.case)
        os.makedirs(self.path, exist_ok=True)
        with open(os.path.join(self.path, "protocol.yaml"), "w", encoding="utf-8") as fh:
            yaml.safe_dump(protocol, fh, sort_keys=False)

    def file(self, *parts) -> str:
        """
        Path inside the study folder.

        Args:
            *parts (str): Path components, e.g. "reports", "mesh.csv".

        Returns:
            str: The path.
        """
        return os.path.join(self.path, *parts)

    def project(self, zone: str) -> str:
        """
        ClearML project of a zone.

        Args:
            zone (str): Zone, or "zones", "cycle", "sensitivity"; "" for the study project.

        Returns:
            str: <root>/<case_folder>/convergence_study<suffix>/<zone>, e.g.
                pyMBTSA/case_mondino_2022/convergence_study/adsorption.
        """
        study_folder = "convergence_study" + self.protocol["case_suffix"]
        return f"{self.project_root}/{self.case_folder}/{study_folder}/{zone}"

    def read_json(self, name, default=None):
        """
        Read a JSON file of the study folder.

        Args:
            name (str): File name.
            default: Returned when the file does not exist.

        Returns:
            The content, or `default`.
        """
        path = self.file(name)
        if not os.path.isfile(path):
            return default
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def write_json(self, name, obj):
        """
        Write a JSON file in the study folder (atomically).

        Args:
            name (str): File name.
            obj: JSON-serializable content.
        """
        write_json(self.file(name), obj)

    def reference(self) -> dict:
        """
        Read reference.json.

        Returns:
            dict: run_dir, passes, converged, pyMBTSA version and date of the reference
                cycle.

        Raises:
            FileNotFoundError: The reference cycle was not run yet.
        """
        ref = self.read_json("reference.json")
        if ref is None:
            raise FileNotFoundError(f"{self.case}: no reference cycle yet; run the `reference` "
                                    "command first")
        return ref

    def frozen_inputs(self) -> dict:
        """
        Inputs of each zone in the last pass of the reference cycle.

        Returns:
            dict: {zone: keywords of run_zone} (gas, solid and water in).
        """
        ref = self.reference()
        last_pass = f"inputs_{ref['passes']:02d}.json"
        with open(os.path.join(ref["run_dir"], "summary", last_pass), encoding="utf-8") as fh:
            return json.load(fh)

    def a_priori(self) -> dict:
        """
        Read a_priori.json.

        Returns:
            dict: {zone: a priori numbers} (a_priori.cycle_numbers); {} when absent.
        """
        return self.read_json("a_priori.json", {})

    def adopted(self) -> dict:
        """
        Read adopted.yaml.

        Returns:
            dict: {"zones": {zone: {numerics}}, "history": [{zone, step, values, note}]};
                {} when absent.
        """
        path = self.file("adopted.yaml")
        if not os.path.isfile(path):
            return {}
        with open(path, encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}

    def adopt(self, zone: str, values: dict, step: str, note: str = ""):
        """
        Record the numerics adopted for a zone at a step (adopted.yaml, with history).

        Args:
            zone (str): Zone, e.g. "adsorption".
            values (dict): Adopted numerics, e.g. {"N": 400}.
            step (str): Step, e.g. "mesh".
            note (str): Reason (the decision text, or a note by hand).
        """
        adopted = self.adopted()
        adopted.setdefault("zones", {}).setdefault(zone, {}).update(values)
        adopted.setdefault("history", []).append(
            dict(zone=zone, step=step, values=values, note=note))
        with open(self.file("adopted.yaml"), "w", encoding="utf-8") as fh:
            yaml.safe_dump(adopted, fh, sort_keys=False)

    def base_variant(self, zone: str) -> dict:
        """
        Numerics adopted for a zone.

        Args:
            zone (str): Zone name.

        Returns:
            dict: e.g. {"solver": "Kvaerno5", "scheme": "vf", ...}.
        """
        return dict(self.adopted().get("zones", {}).get(zone, {}))


def write_json(path, obj):
    """
    Write a JSON file atomically: it exists whole, or not at all.

    Args:
        path (str): The file.
        obj: JSON-serializable content (other values go through float).
    """
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=float)
    os.replace(tmp, path)


def apply_variant(d: dict, zone: str, var: dict):
    """
    Write a variant into the `numerics:` block of the input, in place.

    Args:
        d (dict): The input (dict of the case YAML).
        zone (str): Zone, or "cycle" (then N is a dict over every zone).
        var (dict): The variant, e.g. {"N": 40, "mesh": "uniform"}.
    """
    num = d["numerics"]

    for key, value in var.items():

        if key == "N":
            new_N = dict(num["N"])
            if isinstance(value, dict):
                for z, n in value.items():
                    new_N[z] = int(n)
            else:
                new_N[zone] = int(value)
            num["N"] = new_N

        elif key == "tear_factor":
            new_tear = {}
            for name, tol in num["tear"].items():
                new_tear[name] = float(tol) * float(value)
            num["tear"] = new_tear

        elif key in GLOBAL_KEYS:
            if value is None:
                num.pop(key, None)
            else:
                num[key] = value

        elif key == "mesh" and value == "uniform":
            num.setdefault(zone, {}).update(mesh="uniform", beta=None, mesh_side=None)

        elif key == "scheme" and value == "df":
            num.setdefault(zone, {}).update(scheme="df", limiter=None)

        else:
            num.setdefault(zone, {})[key] = value

    zone_block = num.get(zone)
    if isinstance(zone_block, dict) and zone_block.get("scheme") == "df":
        zone_block["limiter"] = None


def effective(d: dict, zone: str) -> dict:
    """
    Numerics a zone (or the cycle) actually runs with: what identifies a run.

    {N: 20} written in the variant and N = 20 by default give the same numerics, so the
    same hash.

    Args:
        d (dict): The input with the variant applied.
        zone (str): Zone, or "cycle".

    Returns:
        dict: The numerics.
    """
    num = d["numerics"]
    global_values = {key: num.get(key) for key in GLOBAL_KEYS}

    if zone == "cycle":
        every_zone = {z: zc.zone_numerics(d, z) for z in d["case"]["zones"]}
        return dict(N=dict(num["N"]), n_cycles=int(num["n_cycles"]), tear=num.get("tear"),
                    zones=every_zone, **global_values)

    numerics = zc.zone_numerics(d, zone)
    numerics.update(global_values, N=int(num["N"][zone]))
    return numerics


NONUNIFORM_MESH_KEYS = ("beta", "mesh_side")


def merged_variant(base: dict, var: dict) -> dict:
    """
    Numerics a zone runs with: what it adopted, with the variant over it.

    A uniform mesh in the variant drops the beta and mesh side of an adopted tanh mesh:
    the input does not accept them with a uniform mesh, and they would change the hash of
    a run that does not use them.

    Args:
        base (dict): What the zone adopted (Study.base_variant).
        var (dict): Variant of the run.

    Returns:
        dict: The merged variant.
    """
    full = {**base, **var}
    if full.get("mesh") == "uniform":
        for key in NONUNIFORM_MESH_KEYS:
            if key not in var:
                full.pop(key, None)
    return full


def label(var: dict) -> str:
    """
    Readable name of a variant (first part of the run folder name of a cycle run).

    Args:
        var (dict): e.g. {"N": 200, "mesh": "nonuniform", "beta": 2.0}.

    Returns:
        str: e.g. "N200_beta-2.0_mesh-nonuniform"; "base" for an empty variant.
    """
    if not var:
        return "base"

    parts = []
    for key in sorted(var):
        value = var[key]
        if isinstance(value, dict):
            value = "-".join(str(value[z]) for z in value)
        if key == "N":
            parts.append(f"N{value}")
        else:
            parts.append(f"{key}-{value}")

    return "_".join(parts).replace("/", "-").replace(" ", "")


def short_number(x) -> str:
    """
    Short text of a number for run names.

    Args:
        x (float): The number.

    Returns:
        str: e.g. 1e-06 -> "1e-6", 5e-07 -> "5e-7", 2.0 -> "2".
    """
    text = f"{float(x):g}"
    return text.replace("e-0", "e-").replace("e+0", "e")


def run_label(numerics: dict, var: dict) -> str:
    """
    Name of a zone run (first part of its folder name): the configuration it runs with,
    not only what the step varies.

        <solver>_<scheme>_<mesh>_N<N>_rtol<rtol>_atol<atol>[_steady_rtol<x>]

    Args:
        numerics (dict): Numerics the zone runs with (effective).
        var (dict): The variant; the steady-state stop is added only when it varies it.

    Returns:
        str: e.g. "Kvaerno5_vf_uniform_N40_rtol1e-6_atol1e-6",
            "Kvaerno5_vf_tanh-bi-b2_N40_rtol1e-6_atol1e-6",
            "Kvaerno5_vf_uniform_N20_rtol1e-6_atol1e-6_steady_rtol1e-10".
    """
    parts = [str(numerics["solver"])]

    parts.append(str(numerics["scheme"]))

    if numerics.get("mesh") == "nonuniform":
        parts.append(f"tanh-{numerics['mesh_side']}-b{short_number(numerics['beta'])}")
    else:
        parts.append(str(numerics.get("mesh", "uniform")))

    parts.append(f"N{int(numerics['N'])}")

    parts.append(f"rtol{short_number(numerics['rtol'])}")
    parts.append(f"atol{short_number(numerics['atol'])}")

    if "steady_rtol" in var:
        parts.append(f"steady_rtol{short_number(var['steady_rtol'])}")

    return "_".join(parts)


def get_key(d: dict, dotted: str):
    """
    Read a dotted key of the input.

    Args:
        d (dict): The input.
        dotted (str): e.g. "equipment.tube.graetz_length_m".

    Returns:
        The value.

    Raises:
        KeyError: The key is not in the input.
    """
    x = d
    for part in dotted.split("."):
        if not isinstance(x, dict) or part not in x:
            raise KeyError(f"sensitivity: {dotted} is not in the input")
        x = x[part]
    return x


def set_key(d: dict, dotted: str, value):
    """
    Write a dotted key of the input, in place; the key must exist.

    Args:
        d (dict): The input.
        dotted (str): e.g. "numerics.N".
        value: The new value.

    Raises:
        KeyError: The key is not in the input.
    """
    *path, last = dotted.split(".")
    x = d
    for part in path:
        x = x[part]
    if last not in x:
        raise KeyError(f"sensitivity: {dotted} is not in the input")
    x[last] = value


def mesh_N(study: Study, zone: str) -> list:
    """
    N of the mesh step: N_min, 2 N_min, ... (protocol.mesh_levels), plus the finer levels
    added by the `auto` decision when no family passed (mesh_extra.json).

    Args:
        study (Study): The study.
        zone (str): Zone name.

    Returns:
        list[int]: Sorted N.
    """
    from pyMBTSA.convergence_study.protocol import mesh_levels

    extra = study.read_json("mesh_extra.json", {}).get(zone, [])
    all_levels = set(mesh_levels(study.protocol)) | set(int(n) for n in extra)
    return sorted(all_levels)


def step_variants(study: Study, zone: str, step: str) -> list:
    """
    Variants of one zone step for one zone.

    Args:
        study (Study): The study.
        zone (str): Zone name.
        step (str): integrator, scheme, mesh, tolerance or loop_gain.

    Returns:
        list: [(var, extra)]; [] for loop_gain in a zone outside any water circuit.

    Raises:
        ValueError: Unknown step.
    """
    P = study.protocol["zone"]
    variants = []

    if step == "integrator":
        cap = P["integrator"].get("max_steps")
        for solver in P["integrator"]["solver"]:
            var = dict(solver=solver)
            if cap:
                var["max_steps"] = int(cap)
            variants.append((var, {}))
        return variants

    if step == "scheme":
        for scheme in P["scheme"]:
            variants.append((dict(scheme), {}))
        return variants

    if step == "mesh":
        Ns = mesh_N(study, zone)

        for n in Ns:
            variants.append((dict(N=n, mesh="uniform"), {}))

        side = study.a_priori().get(zone, {}).get("expect", {}).get("side")
        if side:
            for beta in P["mesh"]["beta"]:
                for n in Ns:
                    variants.append((dict(N=n, mesh="nonuniform", beta=float(beta),
                                          mesh_side=side), {}))
        return variants

    if step == "tolerance":
        T = P["tolerance"]
        for x in T["rtol"]:
            variants.append((dict(rtol=float(x)), {}))
        for x in T["atol"]:
            variants.append((dict(atol=float(x)), {}))
        if zc.steady_stop(study.d):
            for x in T["steady_rtol"]:
                variants.append((dict(steady_rtol=float(x)), {}))
        return variants

    if step == "loop_gain":
        in_a_loop = False
        for loop_zones in zc.water_loops(study.d).values():
            if zone in loop_zones:
                in_a_loop = True
        if not in_a_loop:
            return []

        dT = float(P["loop_gain"]["dT_K"])
        for x in (0.0, dT, -dT):
            variants.append(({}, dict(water_dT_K=x)))
        return variants

    raise ValueError(f"unknown zone step {step!r}; use one of {ZONE_STEPS}")


def with_conditions(study: Study, zone: str, step: str, variants: list) -> list:
    """
    The variants, plus the same variants under each condition of the zone that lists this
    step (e.g. the adsorption with the solid entering clean).

    Args:
        study (Study): The study.
        zone (str): Zone name.
        step (str): The step.
        variants (list): [(var, extra)] of the step.

    Returns:
        list: [(var, extra)], extra["condition"] set on the added ones.
    """
    all_variants = list(variants)

    zone_conditions = (study.protocol.get("conditions") or {}).get(zone, {})
    for name, condition in zone_conditions.items():
        if step in condition.get("steps", []):
            for var, extra in variants:
                all_variants.append((var, {**extra, "condition": name}))

    return all_variants


def adopted_N(study: Study) -> dict:
    """
    N adopted for each zone (the input's N where nothing was adopted).

    Args:
        study (Study): The study.

    Returns:
        dict: {zone: N}.
    """
    adopted = study.adopted().get("zones", {})
    N = {}
    for z in study.zones:
        N[z] = int(adopted.get(z, {}).get("N", study.d["numerics"]["N"][z]))
    return N


def cycle_variants(study: Study) -> list:
    """
    Variants of the cycle step: every zone at the adopted N divided by each coarsening
    factor (at least 3 nodes), plus one run with the tear tolerances times tear_factor.

    Args:
        study (Study): The study.

    Returns:
        list: [(var, extra)].
    """
    C = study.protocol["cycle"]
    N_fine = adopted_N(study)
    variants = []

    for factor in C["coarsening"]:
        N_coarse = {z: max(3, n // int(factor)) for z, n in N_fine.items()}
        variants.append((dict(N=N_coarse), {}))

    variants.append((dict(N=N_fine, tear_factor=float(C["tear_factor"])), {}))
    return variants


def scaled(value, parameter, i):
    """
    The i-th value of a sensitivity parameter.

    Args:
        value (float): Value in the input.
        parameter (dict): Sensitivity entry of the protocol, with "values" or "factors".
        i (int): Index of the level.

    Returns:
        float: values[i], or value × factors[i].
    """
    if "values" in parameter:
        return float(parameter["values"][i])
    return float(value) * float(parameter["factors"][i])


def sensitivity_variants(study: Study) -> list:
    """
    Variants of the sensitivity step: the base cycle at the adopted numerics, then each
    parameter at each level of its range.

    Args:
        study (Study): The study.

    Returns:
        list: [(var, extra)], extra with "overrides" ({dotted key: value}), "parameter"
            and "level".
    """
    variants = [(dict(N=adopted_N(study)), {"overrides": {}, "parameter": "base"})]

    parameters = study.protocol["sensitivity"]
    if study.protocol.get("sensitivity_max") is not None:
        parameters = parameters[:int(study.protocol["sensitivity_max"])]

    for p in parameters:
        n_values = len(p.get("values", p.get("factors", [])))
        for i in range(n_values):
            overrides = {}
            for key in p["keys"]:
                overrides[key] = scaled(get_key(study.d, key), p, i)
            variants.append((dict(N=adopted_N(study)),
                             {"overrides": overrides, "parameter": p["name"], "level": i}))
    return variants


def sensitivity_parameter(study: Study, name: str) -> dict:
    """
    Sensitivity parameter of the protocol with this name.

    Args:
        study (Study): The study.
        name (str): Parameter name.

    Returns:
        dict: The protocol entry.

    Raises:
        KeyError: No parameter with this name.
    """
    for parameter in study.protocol["sensitivity"]:
        if parameter["name"] == name:
            return parameter
    raise KeyError(f"sensitivity_mesh: {name!r} is not a sensitivity parameter of the protocol")


def largest_sensitivity_cases(table, cases: int) -> list:
    """
    Cases of the sensitivity step with the largest effect on some cycle QoI: for each
    parameter its end of largest effect, then the parameters of largest effect, so that
    the cases checked are of different parameters.

    Args:
        table (pandas.DataFrame): Sensitivity table (reports/sensitivity.csv) with
            parameter, qoi, low, high and base.
        cases (int): Number of cases.

    Returns:
        list: [(parameter, end)], end "low" or "high", largest effect first, one per
            parameter.
    """
    effects = {}
    for _, row in table.iterrows():
        base = row["base"]
        if base is None or not math.isfinite(float(base)) or base == 0:
            continue
        for end in ("low", "high"):
            effect = abs(row[end] - base) / abs(base)
            key = (row["parameter"], end)
            effects[key] = max(effects.get(key, 0.0), effect)
    by_parameter = {}
    for (parameter, end), effect in effects.items():
        if parameter not in by_parameter or effect > effects[(parameter, by_parameter[parameter])]:
            by_parameter[parameter] = end

    ordered = sorted(by_parameter, key=lambda name: effects[(name, by_parameter[name])],
                     reverse=True)
    selected = []
    for parameter in ordered[:cases]:
        selected.append((parameter, by_parameter[parameter]))
    return selected


def sensitivity_mesh_variants(study: Study) -> list:
    """
    Variants of the sensitivity_mesh step: the base and the cases of the sensitivity step
    with the largest effect, on a mesh `sensitivity_mesh.coarsening` times coarser.

    Planned from the sensitivity report (reports/sensitivity.csv).

    Args:
        study (Study): The study.

    Returns:
        list: [(var, extra)]; [] before the sensitivity report exists.
    """
    import pandas as pd

    path = study.file(os.path.join("reports", "sensitivity.csv"))
    if not os.path.isfile(path):
        return []
    table = pd.read_csv(path)
    if not len(table):
        return []

    settings = study.protocol["sensitivity_mesh"]
    coarse_N = {}
    for zone, n in adopted_N(study).items():
        coarse_N[zone] = max(3, n // int(settings["coarsening"]))

    variants = [(dict(N=coarse_N), {"overrides": {}, "parameter": "base"})]

    for name, end in largest_sensitivity_cases(table, int(settings["cases"])):
        parameter = sensitivity_parameter(study, name)
        n_values = len(parameter.get("values", parameter.get("factors", [])))
        if end == "low":
            level = 0
        else:
            level = n_values - 1
        overrides = {}
        for key in parameter["keys"]:
            overrides[key] = scaled(get_key(study.d, key), parameter, level)
        variants.append((dict(N=coarse_N),
                         {"overrides": overrides, "parameter": name, "level": level}))
    return variants


def zone_case(study: Study, zone: str, var: dict, overrides: dict = None) -> dict:
    """
    Input of a run: the case input with the overrides (dotted keys), the numerics adopted
    for every zone, and the variant, applied in this order.

    Args:
        study (Study): The study.
        zone (str): Zone, or "cycle".
        var (dict): The variant.
        overrides (dict, optional): {dotted key: value} (sensitivity).

    Returns:
        dict: A new input (study.d is not changed).
    """
    d = copy.deepcopy(study.d)

    for key, value in (overrides or {}).items():
        set_key(d, key, value)

    for z, values in study.adopted().get("zones", {}).items():
        apply_variant(d, z, values)

    apply_variant(d, zone, var)
    return d


def condition_inputs(study: Study, zone: str, inputs: dict, name: str) -> dict:
    """
    Frozen inputs of a zone under a condition (e.g. solid_in with q = 0).

    Args:
        study (Study): The study.
        zone (str): Zone name.
        inputs (dict): Frozen inputs of the zone.
        name (str): Condition name (protocol `conditions`).

    Returns:
        dict: A new dict, with the condition's solid_in over the frozen one.
    """
    condition = study.protocol["conditions"][zone][name]
    inputs = copy.deepcopy(inputs)
    inputs["solid_in"] = {**inputs["solid_in"], **condition.get("solid_in", {})}
    return inputs


def runs_of(study: Study, step: str, zones=None, version=None) -> list:
    """
    Runs of a step, in the order to run them.

    For each (zone, variant):
        1. full   = what the zone adopted + the variant
        2. d      = the input with it (zone_case)
        3. inputs = the frozen inputs of the zone (+ condition, + water dT)
        4. hash   = fingerprint of what the run actually runs
        5. id     = label + "__" + hash

    Args:
        study (Study): The study.
        step (str): The step.
        zones (list[str], optional): Zones of a zone step; every zone of the case when
            None.
        version (dict, optional): Library version; library_version()[0] when None.

    Returns:
        list[dict]: One spec per run, with everything runner.py needs.
    """
    version = version or library_version()[0]
    reps = int(study.protocol["measurement"]["timing_reps"])
    device = study.protocol["measurement"]["device"]
    gpu = study.protocol["measurement"].get("gpu", "auto")
    max_run_time_min = study.protocol["measurement"].get("max_run_time_min")
    input_sha = file_sha(study.input)

    pairs = []
    if step == "cycle":
        frozen = {}
        for variant in cycle_variants(study):
            pairs.append(("cycle", variant))
    elif step == "sensitivity":
        frozen = {}
        for variant in sensitivity_variants(study):
            pairs.append(("cycle", variant))
    elif step == "sensitivity_mesh":
        frozen = {}
        for variant in sensitivity_mesh_variants(study):
            pairs.append(("cycle", variant))
    else:
        frozen = study.frozen_inputs()
        for z in (zones or study.zones):
            for variant in with_conditions(study, z, step, step_variants(study, z, step)):
                pairs.append((z, variant))

    specs = []
    for zone, (var, extra) in pairs:
        is_cycle = zone == "cycle"
        overrides = extra.get("overrides") or {}

        if is_cycle:
            base = {}
        else:
            base = study.base_variant(zone)
        full = merged_variant(base, var)

        if is_cycle:
            d = zone_case(study, zone, var, overrides)
        else:
            d = zone_case(study, zone, full, overrides)

        if is_cycle:
            inputs = None
        else:
            inputs = copy.deepcopy(frozen.get(zone))
        if inputs is not None and extra.get("water_dT_K"):
            inputs["water_T_C"] = float(inputs["water_T_C"]) + float(extra["water_dT_K"])
        if inputs is not None and extra.get("condition"):
            inputs = condition_inputs(study, zone, inputs, extra["condition"])

        identity = dict(case=study.case, zone=zone, input_sha=input_sha, overrides=overrides,
                        case_overrides=study.protocol["case_overrides"],
                        numerics=effective(d, zone), inputs=inputs, timing_reps=reps,
                        device=device, pyMBTSA=version_key(version))
        run_hash = sha(identity, 8)

        if is_cycle:
            name = label(var)
        else:
            name = run_label(identity["numerics"], var)
        if extra.get("water_dT_K"):
            name += f"_water{extra['water_dT_K']:+g}K"
        if extra.get("condition"):
            name += f"_{extra['condition']}"
        if step in ("sensitivity", "sensitivity_mesh"):
            name = extra["parameter"]
            if "level" in extra:
                name += f"_{extra['level']}"
        if step == "sensitivity_mesh":
            name += f"_coarse{study.protocol['sensitivity_mesh']['coarsening']}"

        if step in ("sensitivity", "sensitivity_mesh"):
            project = study.project("sensitivity")
        else:
            project = study.project(zone)

        specs.append(dict(id=f"{name}__{run_hash}", hash=run_hash, case=study.case,
                          zone=zone, step=step, varied=var, variant=full, extra=extra,
                          inputs=inputs, input=study.input, d=d, project=project,
                          device=device, gpu=gpu, max_run_time_min=max_run_time_min,
                          timing_reps=reps, pyMBTSA=version))
    return specs


def run_dir(study: Study, spec: dict) -> str:
    """
    Folder of a run: an existing one with the same hash (the same configuration asked by
    another step, under another label), else runs/<zone>/<label>__<hash>.

    Args:
        study (Study): The study.
        spec (dict): Spec of the run (runs_of).

    Returns:
        str: The folder (it may not exist yet).
    """
    base = study.file("runs", spec["zone"])

    if os.path.isdir(base):
        for name in sorted(os.listdir(base)):
            if name.endswith("__" + spec["hash"]):
                return os.path.join(base, name)

    return os.path.join(base, spec["id"])
