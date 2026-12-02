import argparse
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
BINARY = PROJECT / "dist" / "cisdiff" / "cisdiff"

# The five input pairs the TA will run.
INPUTS = [
    ("docker-cis-v0.pdf", "docker-cis-v1.pdf"),
    ("docker-cis-v0.pdf", "docker-cis-v2.pdf"),
    ("docker-cis-v1.pdf", "docker-cis-v2.pdf"),
    ("docker-cis-v1.pdf", "docker-cis-v1.pdf"),
    ("docker-cis-v2.pdf", "docker-cis-v2.pdf"),
]

# Packages PyInstaller must bundle completely / whose dist-info it must copy.
COLLECT_ALL = ["transformers", "tokenizers", "safetensors", "kernels"]
COPY_METADATA = ["torch", "transformers", "tokenizers", "huggingface_hub", "safetensors",
                 "accelerate", "pyyaml", "numpy", "tqdm", "regex", "filelock", "packaging",
                 "pandas", "pypdf", "requests", "hf_xet", "fsspec", "kernels"]


def run(command):
    parts = [str(part) for part in command]
    print("+", " ".join(parts), flush=True)
    subprocess.run(parts, check=True)


def is_installed(package):
    try:
        distribution(package)
    except PackageNotFoundError:
        return False
    return True


def build_binary():
    command = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir",
               "--name", "cisdiff",
               "--distpath", PROJECT / "dist",
               "--workpath", PROJECT / "build",
               "--specpath", PROJECT / "build"]
    for package in COLLECT_ALL:
        command.extend(["--collect-all", package])
    for package in COPY_METADATA:
        if is_installed(package):
            command.extend(["--copy-metadata", package])
    command.append(PROJECT / "main.py")
    run(command)


def parse_args():
    bundled_zip = PROJECT / "dockerfiles.zip"
    default_zip = bundled_zip if bundled_zip.exists() else None

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf-dir", default=str(PROJECT),
                        help="folder with docker-cis-v0.pdf, docker-cis-v1.pdf and docker-cis-v2.pdf")
    parser.add_argument("--dockerfiles", default=default_zip,
                        help="dockerfiles.zip or a folder of Dockerfiles "
                             "(default: dockerfiles.zip in the project folder, if it is there)")
    parser.add_argument("--output-dir", default=str(PROJECT / "output"))
    parser.add_argument("--skip-install", action="store_true", help="don't pip install requirements.txt")
    parser.add_argument("--rebuild", action="store_true", help="build the binary again even if it exists")
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.skip_install:
        run([sys.executable, "-m", "pip", "install", "-r", PROJECT / "requirements.txt"])
    if args.rebuild or not BINARY.exists():
        build_binary()

    pdf_dir = Path(args.pdf_dir)
    for number, (pdf1, pdf2) in enumerate(INPUTS, start=1):
        print(f"\n=== Input-{number}: {pdf1} and {pdf2}", flush=True)
        command = [BINARY, pdf_dir / pdf1, pdf_dir / pdf2, "--output-dir", args.output_dir]
        if args.dockerfiles:
            command.extend(["--dockerfiles", args.dockerfiles])
        run(command)


if __name__ == "__main__":
    main()
