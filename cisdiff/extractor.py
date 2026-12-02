"""Task 1: find key data elements (KDEs) in CIS Docker Benchmark PDFs with Gemma-3-1B."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

MODEL_NAME = "google/gemma-3-1b-it"
PROMPT_TYPES = ["zero-shot", "few-shot", "chain-of-thought"]

# The prompt type whose answers end up in the saved YAML file.
YAML_PROMPT_TYPE = "chain-of-thought"

MAX_PDF_SIZE = 50 * 1024 * 1024


# --------------------------------------------------------------------------- #
# Loading and validating the PDFs
# --------------------------------------------------------------------------- #
@dataclass(eq=False)  # plain identity equality/hash, like an ordinary class
class Document:
    name: str
    path: Path
    text: str
    requirements: list


def check_pdf_path(path):
    if path is None or not str(path).strip():
        raise ValueError("document path is empty")

    pdf = Path(path).expanduser().resolve()
    if not pdf.exists():
        raise FileNotFoundError(f"document not found: {pdf}")
    if not pdf.is_file():
        raise ValueError(f"not a file: {pdf}")
    if pdf.suffix.lower() != ".pdf":
        raise ValueError(f"expected a .pdf file, got: {pdf.name}")

    size_in_bytes = pdf.stat().st_size
    if size_in_bytes == 0:
        raise ValueError(f"document is empty: {pdf.name}")
    if size_in_bytes > MAX_PDF_SIZE:
        raise ValueError(f"document is too big (over 50 MB): {pdf.name}")

    with pdf.open("rb") as handle:
        signature = handle.read(5)
    if signature != b"%PDF-":
        raise ValueError(f"file is not really a PDF: {pdf.name}")
    return pdf


def read_pdf_text(pdf):
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(str(pdf))
        if reader.is_encrypted:
            raise ValueError(f"encrypted PDFs are not supported: {pdf.name}")
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except PdfReadError as error:
        raise ValueError(f"could not read PDF {pdf.name}: {error}")


def requirement_sort_key(req_id):
    return list(map(int, req_id.split(".")))


_REQUIREMENT_HEADING = re.compile(r"^(\d+(?:\.\d+)+)\s+(\S.*)$")
_ASSESSMENT_TAG = re.compile(r"\s*\((Manual|Automated)\)\s*$", re.I)


def _tidy_title(raw_title):
    without_tag = _ASSESSMENT_TAG.sub("", raw_title)
    return re.sub(r"\s+", " ", without_tag).strip()


def _heading_above(lines, marker_index):
    """Look up to five lines above a "Profile Applicability" marker for the
    requirement heading ("4.1 Some title (Manual)"), which may wrap over
    several lines. Returns (id, title) or None."""
    collected = []
    for j in range(marker_index - 1, max(marker_index - 6, -1), -1):
        if lines[j] == "":
            continue
        collected = [lines[j]] + collected
        match = _REQUIREMENT_HEADING.match(" ".join(collected))
        if match:
            return match.group(1), _tidy_title(match.group(2))
    return None


def parse_requirements(text):
    lines = [raw.strip() for raw in text.splitlines()]

    titles = {}
    for index, line in enumerate(lines):
        if not line.startswith("Profile Applicability"):
            continue
        heading = _heading_above(lines, index)
        if heading is not None:
            req_id, title = heading
            titles.setdefault(req_id, title)  # the first occurrence wins

    return [(req_id, titles[req_id]) for req_id in sorted(titles, key=requirement_sort_key)]


def _load_one_document(path):
    pdf = check_pdf_path(path)
    text = read_pdf_text(pdf)
    if len(text.strip()) < 100:
        raise ValueError(f"no text found in {pdf.name}")

    requirements = parse_requirements(text)
    if not requirements:
        raise ValueError(f"{pdf.name} does not look like a CIS benchmark (no requirements found)")

    return Document(pdf.stem, pdf, text, requirements)


def load_documents(path1, path2):
    first = _load_one_document(path1)
    second = _load_one_document(path2)
    return first, second


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
TASK_DESCRIPTION = (
    "You are a security analyst reading a CIS Docker security benchmark. A key "
    "data element (KDE) is the concrete object a requirement protects or "
    "configures, such as a file, a directory, a socket, a certificate, a daemon "
    "setting, a Dockerfile instruction, a user or a network resource. Name the "
    "object itself, not the property being checked (for a file, write the file "
    "name followed by \"file\", not its permissions or ownership). Use the "
    "object named in the requirement; do not invent a different one."
)

FEW_SHOT_EXAMPLES = [
    ("3.17 Ensure that the daemon.json file ownership is set to root:root", "daemon.json file"),
    ("3.10 Ensure that TLS CA certificate file permissions are set to 444 or more restrictively", "TLS CA certificate file"),
    ("2.3 Ensure the logging level is set to 'info'", "daemon logging level"),
    ("4.6 Ensure that HEALTHCHECK instructions have been added to container images", "HEALTHCHECK instruction"),
    ("5.10 Ensure that the host's network namespace is not shared", "host network namespace"),
]


def requirement_to_text(requirement):
    if not isinstance(requirement, (tuple, list)):
        return str(requirement)
    req_id, title = requirement
    return f"{req_id} {title}"


def build_zero_shot_prompt(requirement):
    return "\n".join([
        TASK_DESCRIPTION,
        "",
        "Name the key data element of the requirement below in 1 to 4 words. Answer with the name only.",
        "",
        f"Requirement: {requirement_to_text(requirement)}",
        "Key data element:",
    ])


def build_few_shot_prompt(requirement):
    worked_examples = "\n\n".join(
        f"Requirement: {req}\nKey data element: {kde}" for req, kde in FEW_SHOT_EXAMPLES
    )
    instruction = (
        "Name the key data element of the last requirement in 1 to 4 words, "
        "following the examples. Answer with the name only."
    )
    question = f"Requirement: {requirement_to_text(requirement)}\nKey data element:"
    return "\n\n".join([TASK_DESCRIPTION, instruction, worked_examples, question])


def build_chain_of_thought_prompt(requirement):
    steps = "\n".join([
        "Think step by step about the requirement below:",
        "Step 1. What does the requirement ask to be done?",
        "Step 2. Which object does that action apply to?",
        "Step 3. Name that object in 1 to 4 words.",
    ])
    worked_example = "\n".join([
        "Example:",
        "Requirement: 3.2 Ensure that docker.service file permissions are appropriately set",
        "Step 1. It asks that file permissions are set correctly.",
        "Step 2. The permissions belong to the docker.service file.",
        "Step 3. KDE: docker.service file",
    ])
    answer_format = 'Answer in the same format, ending with a line that starts with "KDE:".'
    question = f"Requirement: {requirement_to_text(requirement)}\n"
    return "\n\n".join([TASK_DESCRIPTION, steps, worked_example, answer_format, question])


PROMPT_BUILDERS = {
    "zero-shot": build_zero_shot_prompt,
    "few-shot": build_few_shot_prompt,
    "chain-of-thought": build_chain_of_thought_prompt,
}


# --------------------------------------------------------------------------- #
# The LLM
# --------------------------------------------------------------------------- #
class GemmaClient:
    def __init__(self, model_name=MODEL_NAME, cache_dir=".llm_cache", max_new_tokens=96):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.cache_dir = Path(cache_dir)
        self.pipe = None

    def load_model(self):
        import torch
        from transformers import pipeline

        use_gpu = torch.cuda.is_available()
        self.pipe = pipeline(
            "text-generation",
            model=self.model_name,
            device="cuda" if use_gpu else "cpu",
            dtype=torch.bfloat16 if use_gpu else torch.float32,
        )

    def _cache_file(self, prompt):
        cache_key = f"{self.model_name}\n{self.max_new_tokens}\n{prompt}"
        digest = hashlib.sha256(cache_key.encode()).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def generate(self, prompt):
        cache_file = self._cache_file(prompt)
        if cache_file.exists():
            return json.loads(cache_file.read_text())["output"]

        if self.pipe is None:
            self.load_model()
        chat = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        generated = self.pipe(chat, max_new_tokens=self.max_new_tokens, do_sample=False)
        answer = generated[0]["generated_text"][-1]["content"]

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({"prompt": prompt, "output": answer}))
        return answer


# --------------------------------------------------------------------------- #
# Reading the model's answer
# --------------------------------------------------------------------------- #
_KDE_LINE = re.compile(r"KDE\s*:\s*(.+)", re.I)
_STEP3_LINE = re.compile(r"Step 3\.?\s*(.+)", re.I)
_ANSWER_LABEL = re.compile(r"^\s*key data element\s*:\s*", re.I)
_MARKUP_CHARS = re.compile(r"[*`\"#]")
_LIST_MARKER = re.compile(r"^\s*([-•]|step \d+\.?)\s*", re.I)
_LEADING_ARTICLE = re.compile(r"^(the|a|an)\s+")


def _raw_kde_text(output):
    """Pick the line of the model output that most likely holds the KDE name."""
    kde_hits = _KDE_LINE.findall(output)
    if kde_hits:
        return kde_hits[-1]

    step3_hits = _STEP3_LINE.findall(output)
    if step3_hits:
        return step3_hits[-1]

    non_blank = [line for line in output.splitlines() if line.strip()]
    if not non_blank:
        return None
    return _ANSWER_LABEL.sub("", non_blank[0])


def parse_llm_output(output):
    raw = _raw_kde_text(output)
    if raw is None:
        return None

    cleaned = _MARKUP_CHARS.sub("", raw).replace("_", " ")
    cleaned = _LIST_MARKER.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" :-,.;|()'").lower()
    cleaned = _LEADING_ARTICLE.sub("", cleaned)

    too_long = len(cleaned) > 60 or len(cleaned.split()) > 8
    if not cleaned or too_long:
        return None
    return cleaned


# --------------------------------------------------------------------------- #
# Running the prompts and writing the results
# --------------------------------------------------------------------------- #
def identify_kdes(document, client=None, prompt_types=PROMPT_TYPES,
                  yaml_prompt_type=YAML_PROMPT_TYPE, output_dir=".", log=None):
    if client is None:
        client = GemmaClient()
    if yaml_prompt_type not in prompt_types:
        raise ValueError(f"{yaml_prompt_type} must be one of {prompt_types}")

    requirements_by_kde = {}
    for prompt_type in prompt_types:
        build_prompt = PROMPT_BUILDERS[prompt_type]
        for req_id, title in document.requirements:
            prompt = build_prompt((req_id, title))
            answer = client.generate(prompt)

            if log is not None:
                log.append({
                    "llm": client.model_name,
                    "prompt": prompt,
                    "prompt_type": prompt_type,
                    "output": answer,
                    "document": document.name,
                })

            if prompt_type == yaml_prompt_type:
                kde_name = parse_llm_output(answer) or "unidentified"
                requirements_by_kde.setdefault(kde_name, []).append(f"{req_id} {title}")

    kdes = {
        f"element{position}": {"name": kde_name, "requirements": requirements_by_kde[kde_name]}
        for position, kde_name in enumerate(sorted(requirements_by_kde), start=1)
    }

    yaml_path = Path(output_dir) / f"{document.name}-kdes.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with yaml_path.open("w") as handle:
        yaml.safe_dump(kdes, handle, sort_keys=False, allow_unicode=True, width=200)
    return kdes


def dump_llm_outputs(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    sections = [
        "".join([
            "*LLM Name*\n", record["llm"], "\n",
            "*Prompt Used*\n", record["prompt"], "\n",
            "*Prompt Type*\n", record["prompt_type"], "\n",
            "*LLM Output*\n", record["output"], "\n",
        ])
        for record in records
    ]
    path.write_text("\n".join(sections))
    return path
