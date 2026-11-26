"""
Reading of complete input files, one YAML file per simulation.
"""
import yaml


ZONE_TYPES = ("adsorption", "preheating", "desorption", "precooling", "cooling")
GAS_ENDS = ("feed", "atmosphere", "product", "recycle", "purge")
SECTIONS = {"case", "solid", "feed", "recycle", "model", "numerics", "targets",
            "material", "equipment", "fluids", "gases"} | set(ZONE_TYPES)


def explicit_species(d: dict) -> tuple:
    """
    Gas species with a concentration in the state.

    Args:
        d (dict): The input.

    Returns:
        tuple: `case.species.gas` without the balance species; `("CO2",)` without
            `case.species` (dry binary CO2/N2).
    """
    sp = d["case"].get("species")
    if sp is None:
        return ("CO2",)
    return tuple(x for x in sp.get("gas", ()) if x != sp.get("balance"))


class CaseError(ValueError):
    """
    Error of an input file that does not describe a valid case.

    The message names the key and the value at fault, for example
    `numerics.timing_reps = -1: a whole number ≥ 0`.
    """


def need(d: dict, keys, where: str):
    """
    Checks that `d` is a block holding `keys`.

    Args:
        d (dict): Block of the input.
        keys (Iterable[str]): Required keys.
        where (str): Name of the block, for the message.

    Raises:
        CaseError: `d` is not a dict or misses a key.
    """
    if not isinstance(d, dict):
        raise CaseError(f"{where} must be a block, got {d!r}")
    missing = [k for k in keys if k not in d]
    if missing:
        raise CaseError(f"{where}: missing {missing}")


def no_extra(d: dict, allowed, where: str):
    """
    Checks that `d` has no key outside `allowed`.

    Args:
        d (dict): Block of the input.
        allowed (Iterable[str]): Allowed keys.
        where (str): Name of the block, for the message.

    Raises:
        CaseError: `d` has an unknown key.
    """
    extra = sorted(set(d) - set(allowed))
    if extra:
        raise CaseError(f"{where}: unknown keys {extra} (allowed: {sorted(allowed)})")


def check_structure(d: dict):
    """
    Checks the sections, zones, equipment, fluids and gas connections between the zones.

    Args:
        d (dict): The input.

    Raises:
        CaseError: The structure of the file is not valid.
    """
    no_extra(d, SECTIONS, "input file")
    need(d, ("case", "solid", "numerics", "material", "equipment"), "input file")
    case = d["case"]
    need(case, ("name", "isotherm", "zones"), "case")
    zones = case["zones"]
    unknown = [z for z in zones if z not in ZONE_TYPES]
    if unknown:
        raise CaseError(f"case.zones: unknown zones {unknown}; use {list(ZONE_TYPES)}")
    if len(set(zones)) != len(zones):
        raise CaseError(f"case.zones lists a zone twice: {zones}")
    for z in zones:
        if z not in d:
            raise CaseError(f"case.zones has {z!r} but the file has no {z}: block")
        if z not in d["equipment"]:
            raise CaseError(f"case.zones has {z!r} but equipment has no {z}: block")
    for z in ZONE_TYPES:
        if z in d and z not in zones:
            raise CaseError(f"the file has a {z}: block but {z!r} is not in case.zones")
    fluids = d.get("fluids") or {}
    for z in zones:
        zd = d[z]
        need(zd, ("gas", "fluid"), z)
        fl, hx = zd["fluid"], d["equipment"][z].get("exchanger", "none")
        if fl == "none":
            if hx not in (None, "none"):
                raise CaseError(f"{z}.fluid is none but equipment.{z} has an exchanger")
        else:
            need(fl, ("name",), f"{z}.fluid")
            if fl["name"] not in fluids:
                raise CaseError(f"{z}.fluid.name = {fl['name']!r} is not in fluids "
                                f"(fluids: {list(fluids)})")
            if hx in (None, "none"):
                raise CaseError(f"{z}.fluid is given but equipment.{z} has no exchanger")
        gas = zd["gas"]
        if gas == "none":
            continue
        need(gas, (), f"{z}.gas")
        for end in ("inlet", "outlet"):
            v = gas.get(end)
            if v is not None and v not in GAS_ENDS and v not in zones:
                raise CaseError(f"{z}.gas.{end} = {v!r}: use one of {list(GAS_ENDS)} "
                                f"or a zone of case.zones")
            if v == z:
                raise CaseError(f"{z}.gas.{end} points to the zone itself")
        if gas.get("inlet") == "feed" and "feed" not in d:
            raise CaseError(f"{z}.gas.inlet is feed but the file has no feed: block")
        if gas.get("inlet") == "purge":
            need(gas, ("purge",), f"{z}.gas")
            need(gas["purge"], ("flow_mol_s", "T_C") + (("from",) if "from" in gas["purge"]
                                                         else tuple(f"y_{x}" for x in
                                                                    explicit_species(d))),
                 f"{z}.gas.purge")
        if gas.get("outlet") in zones and d[gas["outlet"]]["gas"] != "none" \
                and d[gas["outlet"]]["gas"].get("inlet") != z:
            raise CaseError(f"{z}.gas.outlet = {gas['outlet']!r}, but "
                            f"{gas['outlet']}.gas.inlet is not {z!r}")


def mesh_study_block(ms: dict, zones) -> dict:
    """
    Checks `numerics.mesh_study`: a zone and at least three increasing meshes of one family.

    Args:
        ms (dict): The `numerics.mesh_study` block.
        zones (list): Zones of the case.

    Returns:
        dict: `{"zone": str, "N": list}`.

    Raises:
        CaseError: The block is not valid.
    """
    where = "numerics.mesh_study"
    if not isinstance(ms, dict):
        raise CaseError(f"{where} must be a block {{zone, N: [...]}}")
    need(ms, ("zone", "N"), where)
    no_extra(ms, {"zone", "N"}, where)
    if ms["zone"] not in zones:
        raise CaseError(f"{where}.zone = {ms['zone']!r} is not a zone of the case ({list(zones)})")
    Ns = ms["N"]
    if (not isinstance(Ns, list) or len(Ns) < 3
            or any(isinstance(n, bool) or not isinstance(n, int) or n < 2 for n in Ns)
            or any(b <= a for a, b in zip(Ns, Ns[1:]))):
        raise CaseError(f"{where}.N = {Ns!r}: at least 3 increasing integers (meshes of one family)")
    return {"zone": ms["zone"], "N": list(Ns)}


def no_numeric_text(x, where=""):
    """
    Rejects numbers that YAML read as text (YAML 1.1 reads `1e-6`, without a point, as a string).

    Args:
        x (object): Value or block of the input, walked recursively.
        where (str): Dotted path of `x`, for the message.

    Raises:
        CaseError: A string parses as a number.
    """
    if isinstance(x, dict):
        for k, v in x.items():
            no_numeric_text(v, f"{where}{k}.")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            no_numeric_text(v, f"{where}{i}.")
    elif isinstance(x, str):
        try:
            float(x)
        except ValueError:
            return
        raise CaseError(f"{where[:-1]} = {x!r} was read as text; write 1.0e-6, not 1e-6")


def read_case(path: str) -> dict:
    """
    Reads an input file into a dict, without checking the case.

    Args:
        path (str): Path of the YAML file.

    Returns:
        dict: The input, to change before building a `Pipeline`.

    Raises:
        CaseError: The file has no `case` block, or a number written as text.

    Examples:
        Change the mesh of the adsorption before running:

        >>> d = read_case("inputs/mondino2022_activated_carbon.yaml")
        >>> d["numerics"]["N"]["adsorption"] = 200
        >>> case = Pipeline(d)
    """
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    if not isinstance(d, dict) or "case" not in d:
        raise CaseError(f"{path} is not a complete input file (no case: block)")
    no_numeric_text(d)
    return d


def load_case(path: str, out_dir: str = None):
    """
    Reads and checks an input file. Same as `Pipeline(path, out_dir)`.

    Args:
        path (str): Path of the YAML file.
        out_dir (str): Folder of the results of `Pipeline.run`.

    Returns:
        Pipeline: The checked case.

    Raises:
        CaseError: The input file does not describe a valid case.
    """
    from pyMBTSA.cycle.pipeline import Pipeline
    return Pipeline(path, out_dir)
