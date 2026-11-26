"""
Write the numerics a convergence study adopted (results/convergence_study/<case>/
adopted.yaml) into the `numerics:` block of input files.
"""
import argparse
import copy
import os
import re
import shutil
import sys
from datetime import datetime

import yaml

from pyMBTSA.convergence_study.plan import apply_variant
from pyMBTSA.cycle import zones as zc
from pyMBTSA.cycle.case import read_case


def read_adopted(adopted_path):
    """
    Read the values each zone adopted.

    Args:
        adopted_path (str): adopted.yaml of a study.

    Returns:
        dict: {zone: {key: value}}.
    """
    with open(adopted_path) as file:
        adopted = yaml.safe_load(file)
    return adopted["zones"]


def adopted_numerics(d, zones_adopted):
    """
    Numerics block of an input with the adopted values written in.

    Args:
        d (dict): The input (not changed).
        zones_adopted (dict): {zone: {key: value}} (read_adopted).

    Returns:
        dict: The new numerics block.

    Raises:
        ValueError: A zone of the study that the input does not run.
    """
    new_d = copy.deepcopy(d)
    for zone, values in zones_adopted.items():

        if zone not in new_d["case"]["zones"]:
            raise ValueError(f"{new_d['case']['name']}: the study adopted numerics for "
                             f"{zone}, which this input does not run")

        apply_variant(new_d, zone, dict(values))
    return new_d["numerics"]


def flow_text(value):
    """
    A value as one-line YAML (dicts in flow style).

    Args:
        value: The value.

    Returns:
        str: Its YAML text.
    """
    return yaml.safe_dump(value, default_flow_style=True, width=10000,
                          sort_keys=False).strip().removesuffix("\n...").strip()


def numerics_block(lines):
    """
    Locate the numerics block: from `numerics:` to the next unindented line.

    Args:
        lines (list[str]): Lines of the file.

    Returns:
        tuple: (index of the first line, index after the last line).

    Raises:
        StopIteration: The file has no `numerics:` line.
    """
    start = next(i for i, line in enumerate(lines) if line.rstrip() == "numerics:")
    end = start + 1
    while end < len(lines) and (lines[end].startswith(" ") or not lines[end].strip()):
        end += 1

    while not lines[end - 1].strip():
        end -= 1
    return start, end


def replace_key_line(lines, start, end, key, value):
    """
    Rewrite the line of one key of the numerics block (keeping its comment), or add it at
    the end of the block.

    Args:
        lines (list[str]): Lines of the file, changed in place.
        start (int): First line of the numerics block (numerics_block).
        end (int): Index after its last line.
        key (str): Key, at the first level of the block.
        value: Its new value.

    Returns:
        int: The new end of the block.

    Raises:
        ValueError: The key spans several lines.
    """
    pattern = re.compile(rf"^  {re.escape(key)}:(.*)$")
    for i in range(start + 1, end):
        match = pattern.match(lines[i].rstrip("\n"))
        if match is None:
            continue

        text = match.group(1)
        next_is_child = i + 1 < end and lines[i + 1].startswith("    ")
        if next_is_child or ("{" in text and "}" not in text):
            raise ValueError(f"numerics.{key} spans several lines: write it by hand")

        comment = ""
        if "#" in text:
            comment = "  " + text[text.index("#"):].rstrip()
        lines[i] = f"  {key}: {flow_text(value)}{comment}\n"
        return end

    lines.insert(end, f"  {key}: {flow_text(value)}\n")
    return end + 1


def write_numerics(text, old_numerics, new_numerics, adopted_path):
    """
    Text of an input with the numerics block rewritten where the values changed.

    Args:
        text (str): Text of the input file.
        old_numerics (dict): Its numerics block.
        new_numerics (dict): Numerics block to write.
        adopted_path (str): adopted.yaml, named in a comment.

    Returns:
        tuple: (new text, list of changed keys).
    """
    lines = text.splitlines(keepends=True)
    start, end = numerics_block(lines)

    changed = []
    for key in new_numerics:
        if old_numerics.get(key) != new_numerics[key]:
            end = replace_key_line(lines, start, end, key, new_numerics[key])
            changed.append(key)

    if changed:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        source = os.path.abspath(adopted_path)
        if source.startswith(root + os.sep):
            source = os.path.relpath(source, root)
        note = (f"  # adopted by the convergence study {source} "
                f"({datetime.now():%Y-%m-%d}): {', '.join(changed)}\n")
        lines.insert(start + 1, note)
    return "".join(lines), changed


def check_written(path, expected_numerics):
    """
    Read the written input again: its numerics must be the adopted ones and the case
    valid.

    Args:
        path (str): The input file.
        expected_numerics (dict): Numerics block it must have.

    Raises:
        RuntimeError: The numerics read back differ.
    """
    d = read_case(path)
    zc.check_zone_case(d)
    if d["numerics"] != expected_numerics:
        raise RuntimeError(f"{path}: the numerics read back are not the adopted ones")


def apply(adopted_path, input_paths, write=False):
    """
    Write the adopted numerics into each input, or only print what would change.

    Args:
        adopted_path (str): adopted.yaml of the study.
        input_paths (list[str]): Input files.
        write (bool): Write the files; a copy of each is kept as <file>.bak_<date>. A
            file that fails the check is restored from it.

    Returns:
        int: 0.
    """
    zones_adopted = read_adopted(adopted_path)
    for path in input_paths:
        d = read_case(path)
        new_numerics = adopted_numerics(d, zones_adopted)
        with open(path) as file:
            text = file.read()
        new_text, changed = write_numerics(text, d["numerics"], new_numerics, adopted_path)

        print(f"== {os.path.basename(path)}: {', '.join(changed) or 'nothing changes'}")
        for key in changed:
            print(f"   {key}: {flow_text(d['numerics'].get(key))}  ->  "
                  f"{flow_text(new_numerics[key])}")
        if not changed or not write:
            continue

        backup = f"{path}.bak_{datetime.now():%Y%m%d_%H%M%S}"
        shutil.copy2(path, backup)
        with open(path, "w") as file:
            file.write(new_text)
        try:
            check_written(path, new_numerics)
        except Exception:
            shutil.copy2(backup, path)
            raise
        print(f"   written (copy of the old file: {os.path.basename(backup)})")

    if not write:
        print("nothing written: add --write")
    return 0


def main(argv=None):
    """
    Command line entry point.

    Args:
        argv (list[str], optional): Arguments; sys.argv[1:] when None.

    Returns:
        int: Exit code.
    """
    parser = argparse.ArgumentParser(prog="python -m pyMBTSA.convergence_study.apply_adopted")
    parser.add_argument("adopted", help="results/convergence_study/<case>/adopted.yaml")
    parser.add_argument("inputs", nargs="+", help="input files (inputs/<case>.yaml)")
    parser.add_argument("--write", action="store_true", help="write (default: only show)")
    args = parser.parse_args(argv)
    return apply(args.adopted, args.inputs, write=args.write)


if __name__ == "__main__":
    sys.exit(main())
