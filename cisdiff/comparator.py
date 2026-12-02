"""Task 2: compare the KDE YAML files of two CIS benchmark versions."""

import csv
from pathlib import Path

import yaml

NO_NAME_DIFF = "NO DIFFERENCES IN REGARDS TO ELEMENT NAMES"
NO_REQ_DIFF = "NO DIFFERENCES IN REGARDS TO ELEMENT REQUIREMENTS"

YAML_SUFFIXES = (".yaml", ".yml")


def _normalise_element(key, element, file_name):
    """Check one element of a KDE file and turn its name/requirements into strings (in place)."""
    if not isinstance(element, dict) or "name" not in element:
        raise ValueError(f"{file_name}: element '{key}' has no name")

    requirements = element.get("requirements") or []
    if not isinstance(requirements, list):
        raise ValueError(f"{file_name}: requirements of '{key}' must be a list")

    element["name"] = str(element["name"])
    element["requirements"] = [str(item) for item in requirements]


def check_kde_data(data, file_name):
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{file_name}: expected a mapping of elements")

    for key, element in data.items():
        _normalise_element(key, element, file_name)
    return data


def _read_kde_yaml(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"YAML file not found: {path}")
    if path.suffix.lower() not in YAML_SUFFIXES:
        raise ValueError(f"expected a .yaml file, got: {path.name}")

    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        raise ValueError(f"invalid YAML in {path.name}: {error}")
    return check_kde_data(data, path.name)


def load_kde_yamls(path1, path2):
    first = _read_kde_yaml(path1)
    second = _read_kde_yaml(path2)
    return first, second


def requirements_by_name(kdes):
    """Map every element name to the set of requirements listed under it."""
    grouped = {}
    for element in kdes.values():
        grouped.setdefault(element["name"], set()).update(element["requirements"])
    return grouped


def compare_element_names(kdes1, kdes2, output_path):
    only_in_one = set(requirements_by_name(kdes1)) ^ set(requirements_by_name(kdes2))
    different = sorted(only_in_one)

    report = "".join(f"{name}\n" for name in different) if different else NO_NAME_DIFF + "\n"
    with open(output_path, "w") as handle:
        handle.write(report)
    return different


def compare_element_requirements(kdes1, kdes2, output_path):
    left = requirements_by_name(kdes1)
    right = requirements_by_name(kdes2)

    different = [
        (name, requirement)
        for name in sorted(left.keys() | right.keys())
        for requirement in sorted(left.get(name, set()) ^ right.get(name, set()))
    ]

    with open(output_path, "w", newline="") as handle:
        if different:
            csv.writer(handle, lineterminator="\n").writerows(different)
        else:
            handle.write(NO_REQ_DIFF + "\n")
    return different
