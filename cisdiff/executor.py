"""Task 3: map benchmark differences to Hadolint rules and scan Dockerfiles with them."""

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from .comparator import NO_NAME_DIFF, NO_REQ_DIFF

NO_DIFF = "NO DIFFERENCES FOUND"
NO_MAPPING = "NO MAPPING FOUND"
DATAFRAME_COLUMNS = ["FilePath", "Line", "RULEID", "DefaultSeverity", "Message"]
CSV_COLUMNS = ["FilePath", "DefaultSeverity", "RULEID", "COUNT"]

# DataFrame column -> key used by hadolint's JSON output.
_FINDING_KEYS = {
    "FilePath": "file",
    "Line": "line",
    "RULEID": "code",
    "DefaultSeverity": "level",
    "Message": "message",
}

# Every rule hadolint knows (DL3017, DL3031 and DL3039 no longer exist).
_RETIRED_DL30XX = {17, 31, 39}
HADOLINT_RULES = (
    ["DL1001"]
    + [f"DL30{n:02d}" for n in range(63) if n not in _RETIRED_DL30XX]
    + ["DL4000", "DL4001", "DL4003", "DL4004", "DL4005", "DL4006"]
)

# CIS Docker Benchmark recommendation -> hadolint rules that check the same thing.
CIS_TO_HADOLINT = {
    "4.1": ["DL3002"],
    "4.2": ["DL3006", "DL3007", "DL3026"],
    "4.3": ["DL3015"],
    "4.6": ["DL3012"],
    "4.7": ["DL3009", "DL3014", "DL3019"],
    "4.9": ["DL3010", "DL3020"],
    "4.11": ["DL3008", "DL3013", "DL3016", "DL3018", "DL3028"],
}

# Phrases in an element name that point at a recommendation.
KEYWORD_TO_CIS = [
    (r"\buser (for|in) the container|\bcontainer user|\bUSER instruction", "4.1"),
    (r"\bbase images?\b", "4.2"),
    (r"\bunnecessary packages?\b", "4.3"),
    (r"\bhealthcheck", "4.6"),
    (r"\bupdate instructions?\b", "4.7"),
    (r"\bCOPY\b|\bADD instruction", "4.9"),
    (r"\bverified packages?\b", "4.11"),
]

_LEADING_CIS_ID = re.compile(r"^\s*(\d+(?:\.\d+)+)\b")


# --------------------------------------------------------------------------- #
# Reading the Task-2 files and mapping them to rules
# --------------------------------------------------------------------------- #
def _check_text_file(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"text file not found: {path}")
    if path.suffix.lower() != ".txt":
        raise ValueError(f"expected a .txt file, got: {path.name}")


def _read_requirement_pairs(path):
    text = Path(path).read_text()
    if text.strip() == NO_REQ_DIFF:
        return []

    pairs = []
    non_blank = [line for line in text.splitlines() if line.strip()]
    for row in csv.reader(non_blank):
        if len(row) != 2:
            raise ValueError(f"{Path(path).name}: expected NAME,REQU but got {row}")
        pairs.append((row[0].strip(), row[1].strip()))
    return pairs


def load_diff_files(names_path, requirements_path):
    _check_text_file(names_path)
    _check_text_file(requirements_path)

    stripped = (line.strip() for line in Path(names_path).read_text().splitlines())
    names = [line for line in stripped if line]
    if names == [NO_NAME_DIFF]:
        names = []

    return names, _read_requirement_pairs(requirements_path)


def _matching_cis_ids(names, requirements):
    cis_ids = set()
    texts = list(names)
    for name, requirement in requirements:
        found = _LEADING_CIS_ID.match(requirement)
        if found:
            cis_ids.add(found.group(1))
        texts.append(name)

    for text in texts:
        cis_ids.update(
            cis_id for pattern, cis_id in KEYWORD_TO_CIS if re.search(pattern, text, flags=re.I)
        )
    return cis_ids


def map_differences_to_rules(names, requirements, output_path):
    output_path = Path(output_path)
    if len(names) == 0 and len(requirements) == 0:
        output_path.write_text(NO_DIFF + "\n")
        return []

    rules = sorted({
        rule
        for cis_id in _matching_cis_ids(names, requirements)
        for rule in CIS_TO_HADOLINT.get(cis_id, [])
    })

    output_path.write_text(("\n".join(rules) if rules else NO_MAPPING) + "\n")
    return rules


# --------------------------------------------------------------------------- #
# Finding and running hadolint
# --------------------------------------------------------------------------- #
def safe_extract(zip_path, destination):
    root = Path(destination).resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            if not (root / member.filename).resolve().is_relative_to(root):
                raise ValueError(f"unsafe path in zip: {member.filename}")
        archive.extractall(root)


def _is_dockerfile_name(filename):
    if filename.startswith("._"):
        return False
    lowered = filename.lower()
    return lowered.startswith("dockerfile") or lowered.endswith(".dockerfile")


def find_dockerfiles(folder):
    found = []
    for dirpath, dirnames, filenames in os.walk(folder):
        dirnames[:] = sorted(name for name in dirnames if name != "__MACOSX")
        found.extend(
            Path(dirpath) / filename
            for filename in sorted(filenames)
            if _is_dockerfile_name(filename)
        )
    return found


def find_hadolint():
    located = os.environ.get("HADOLINT") or shutil.which("hadolint")
    if not located:
        raise FileNotFoundError(
            "hadolint not found: install it from "
            "https://github.com/hadolint/hadolint/releases "
            "or set HADOLINT=/path/to/hadolint"
        )
    return located


def run_hadolint_once(hadolint, files, folder, ignore):
    """Run hadolint on `files`. Returns (findings, "") or (None, error text) if it crashed."""
    command = [hadolint, "--format", "json", "--no-fail"]
    for rule in ignore:
        command.extend(["--ignore", rule])
    command.extend(str(file.relative_to(folder)) for file in files)

    completed = subprocess.run(command, cwd=folder, capture_output=True, text=True)
    if completed.returncode != 0 or not completed.stdout.strip():
        return None, completed.stderr.strip()
    return json.loads(completed.stdout), ""


def lint_batch(hadolint, files, folder, ignore):
    """Lint a batch; if hadolint chokes on it, retry file by file to find the culprits."""
    findings, _ = run_hadolint_once(hadolint, files, folder, ignore)
    if findings is not None:
        return findings, []

    collected = []
    crashed = []
    for file in files:
        single, error = run_hadolint_once(hadolint, [file], folder, ignore)
        if single is None:
            crashed.append({"file": str(file.relative_to(folder)), "error": error[:300]})
        else:
            collected.extend(single)
    return collected, crashed


def scan_folder(folder, ignore, batch_size, workers):
    hadolint = find_hadolint()
    files = find_dockerfiles(folder)
    if not files:
        raise ValueError(f"no Dockerfiles found in {folder}")

    batches = [files[start:start + batch_size] for start in range(0, len(files), batch_size)]
    lint = partial(lint_batch, hadolint, folder=folder, ignore=ignore)

    findings = []
    crashed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch_findings, batch_crashed in pool.map(lint, batches):
            findings.extend(batch_findings)
            crashed.extend(batch_crashed)

    if len(crashed) == len(files):
        raise RuntimeError(f"hadolint failed on every file: {crashed[0]['error']}")
    return {"findings": findings, "failed": crashed, "files": len(files)}


def _read_rule_selection(rules_path):
    """Returns (selected_rules, ignore). selected_rules is None when every rule should run."""
    lines = [line.strip() for line in Path(rules_path).read_text().splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"{rules_path} is empty")

    if lines[0] in (NO_DIFF, NO_MAPPING):
        return None, []

    selected = set(lines)
    unknown = selected - set(HADOLINT_RULES)
    if unknown:
        raise ValueError(f"unknown hadolint rules in {rules_path}: {sorted(unknown)}")
    return selected, [rule for rule in HADOLINT_RULES if rule not in selected]


def _scan_cache_file(source, selected_rules, cache_dir):
    info = source.stat()
    key = json.dumps([str(source), info.st_size, info.st_mtime_ns, sorted(selected_rules or [])])
    short_hash = hashlib.sha256(key.encode()).hexdigest()[:16]
    return Path(cache_dir) / f"hadolint-{short_hash}.json"


def _scan_source(source, ignore, batch_size, workers):
    if source.is_file() and zipfile.is_zipfile(source):
        with tempfile.TemporaryDirectory() as scratch:
            safe_extract(source, scratch)
            return scan_folder(Path(scratch), ignore, batch_size, workers)
    if source.is_dir():
        return scan_folder(source, ignore, batch_size, workers)
    raise ValueError(f"dockerfiles must be a .zip file or a folder: {source}")


def run_hadolint(rules_path, dockerfiles, batch_size=100, workers=None, cache_dir=None):
    selected_rules, ignore = _read_rule_selection(rules_path)
    if workers is None:
        workers = os.cpu_count() or 4

    source = Path(dockerfiles).resolve()
    cache_file = _scan_cache_file(source, selected_rules, cache_dir) if cache_dir else None

    if cache_file is not None and cache_file.exists():
        scan = json.loads(cache_file.read_text())
    else:
        scan = _scan_source(source, ignore, batch_size, workers)
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(scan))

    findings = scan["findings"]
    if selected_rules is not None:
        findings = [finding for finding in findings if finding.get("code") in selected_rules]

    table = pd.DataFrame(
        {column: [finding.get(key) for finding in findings] for column, key in _FINDING_KEYS.items()},
        columns=DATAFRAME_COLUMNS,
    )
    for column in ("RULEID", "DefaultSeverity", "Message"):
        table[column] = table[column].astype("category")

    table.attrs["failed_files"] = scan["failed"]
    table.attrs["files_scanned"] = scan["files"]
    return table


def generate_csv(results, output_path):
    if results.empty:
        summary = pd.DataFrame(columns=CSV_COLUMNS)
    else:
        summary = (
            results.groupby(["FilePath", "DefaultSeverity", "RULEID"], observed=True)
            .size()
            .reset_index(name="COUNT")[CSV_COLUMNS]
            .sort_values(["FilePath", "RULEID"])
            .reset_index(drop=True)
        )

    summary.to_csv(output_path, index=False)
    return summary
