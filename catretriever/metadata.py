"""CSV and identifier conventions shared by the discovery scripts."""

import csv
import re
from pathlib import Path


def read_csv(path, required=()):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        return list(reader)


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sample_id(value):
    value = str(value).strip()
    match = re.fullmatch(r"sample_(\d+)", value)
    return f"slab_{int(match[1]):05d}" if match else value


def chemical_system(value):
    elements = str(value).strip().split("-")
    if not all(re.fullmatch(r"[A-Z][a-z]?", element) for element in elements):
        raise ValueError(f"Invalid chemical system: {value!r}")
    return "-".join(sorted(set(elements)))


def parse_hkl(value):
    text = str(value).strip().strip("()[]").strip()
    if re.fullmatch(r"\d{3}", text):
        values = tuple(map(int, text))
    elif re.fullmatch(r"[+-]?\d+(?:\s*,\s*|\s+)[+-]?\d+(?:\s*,\s*|\s+)[+-]?\d+", text):
        values = tuple(map(int, re.findall(r"[+-]?\d+", text)))
    else:
        raise ValueError(f"Invalid Miller index: {value!r}")
    if values == (0, 0, 0):
        raise ValueError("Miller index cannot be (0, 0, 0)")
    return values


def metadata_by_sample(path):
    result = {}
    for row in read_csv(path, ("sample_name", "chemical_system")):
        key = sample_id(row["sample_name"])
        if not key or key in result:
            raise ValueError(f"{path}: empty or duplicate sample ID {key!r}")
        row["chemical_system"] = chemical_system(row["chemical_system"])
        result[key] = row
    return result


def parse_mattergen_id(value):
    parts = str(value).split("|")
    if len(parts) < 3 or parts[0] != "MG":
        raise ValueError(f"Invalid MatterGen ID: {value}")
    system = chemical_system(parts[1])
    match = re.fullmatch(r"gen_(\d+)", parts[-1])
    if not match:
        raise ValueError(f"Missing frame index in MatterGen ID: {value}")
    return system, int(match[1])
