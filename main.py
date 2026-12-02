import argparse
import logging
import multiprocessing
import sys
from pathlib import Path

from cisdiff import comparator, executor, extractor


def _run_task1(doc1, doc2, out, output_dir, prompt_types):
    """Find KDEs in both documents and write their YAML files plus the LLM log."""
    client = extractor.GemmaClient(cache_dir=Path(output_dir) / ".llm_cache")
    llm_log = []
    for doc in (doc1, doc2):
        print(f"[task1] finding KDEs in {doc.name} ({len(doc.requirements)} requirements)")
        extractor.identify_kdes(doc, client=client, prompt_types=prompt_types,
                                output_dir=out, log=llm_log)
    extractor.dump_llm_outputs(llm_log, out / "llm-outputs.txt")

    yaml1 = out / f"{doc1.name}-kdes.yaml"
    yaml2 = out / f"{doc2.name}-kdes.yaml"
    if yaml1 == yaml2:
        # Comparing a document with itself: give the second side its own file.
        yaml2 = out / f"{doc2.name}-copy-kdes.yaml"
        yaml2.write_text(yaml1.read_text())
    return yaml1, yaml2


def _run_task2(yaml1, yaml2, out):
    """Compare the two KDE files; returns the two difference reports."""
    kdes1, kdes2 = comparator.load_kde_yamls(yaml1, yaml2)
    names_file = out / "element-name-differences.txt"
    requirements_file = out / "element-requirement-differences.txt"
    comparator.compare_element_names(kdes1, kdes2, names_file)
    comparator.compare_element_requirements(kdes1, kdes2, requirements_file)
    print(f"[task2] wrote {names_file.name} and {requirements_file.name}")
    return names_file, requirements_file


def _run_task3(names_file, requirements_file, dockerfiles, out, output_dir):
    """Map the differences to Hadolint rules and, if Dockerfiles were given, scan them."""
    names, requirements = executor.load_diff_files(names_file, requirements_file)
    rules_file = out / "hadolint-rules.txt"
    executor.map_differences_to_rules(names, requirements, rules_file)
    print(f"[task3] hadolint rules: {rules_file.read_text().strip()}")

    if not dockerfiles:
        print("[task3] no --dockerfiles given, so the Hadolint scan is skipped")
        return

    print("[task3] running hadolint")
    findings = executor.run_hadolint(rules_file, dockerfiles,
                                     cache_dir=Path(output_dir) / ".hadolint_cache")
    executor.generate_csv(findings, out / "hadolint-results.csv")
    print(f"[task3] {len(findings)} findings in {findings.attrs['files_scanned']} Dockerfiles "
          f"({len(findings.attrs['failed_files'])} files hadolint could not read)")


def run(pdf1, pdf2, dockerfiles=None, output_dir="output", prompt_types=extractor.PROMPT_TYPES):
    doc1, doc2 = extractor.load_documents(pdf1, pdf2)

    out = Path(output_dir) / f"{doc1.name}__{doc2.name}"
    out.mkdir(parents=True, exist_ok=True)

    yaml1, yaml2 = _run_task1(doc1, doc2, out, output_dir, prompt_types)
    names_file, requirements_file = _run_task2(yaml1, yaml2, out)
    _run_task3(names_file, requirements_file, dockerfiles, out, output_dir)
    return out


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Find changes between two CIS benchmark PDFs and run Hadolint accordingly.")
    parser.add_argument("pdf1")
    parser.add_argument("pdf2")
    parser.add_argument("--dockerfiles", help="dockerfiles.zip or a folder of Dockerfiles")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--prompt-types", nargs="+", choices=extractor.PROMPT_TYPES,
                        default=extractor.PROMPT_TYPES)
    return parser.parse_args()


def main():
    args = _parse_args()

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    try:
        out = run(args.pdf1, args.pdf2, args.dockerfiles, args.output_dir, args.prompt_types)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"done: results are in {out}")
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
