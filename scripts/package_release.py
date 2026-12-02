"""Package only the public code allowlist; never walk clinical/output folders."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import argparse

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DIRS = ("src", "scripts", "configs", "schemas", "docs", "tests", "unity", "examples/synthetic", ".github")
PUBLIC_FILES = ("README.md", "pyproject.toml", ".gitignore", "references.bib")
SUFFIXES = {".py", ".md", ".json", ".jsonl", ".toml", ".cs", ".bib", ".yml", ".yaml"}


def public_files():
    files = [ROOT / name for name in PUBLIC_FILES if (ROOT / name).is_file()]
    for directory in PUBLIC_DIRS:
        base = ROOT / directory
        if base.exists():
            files.extend(p for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix in SUFFIXES)
    for name in (
        "system_overview.jpg", "code_structure.jpg",
        "figure0_human_sensor_training.jpg", "figure0_human_sensor_training.svg",
        "figure1_bio_transformer.jpg", "figure1_bio_transformer.svg",
        "figure2_alignment_policy.jpg", "figure2_alignment_policy.svg",
    ):
        diagram = ROOT / "docs" / "assets" / name
        if diagram.is_file():
            files.append(diagram)
    return sorted(set(files))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/gdtaid-research.zip")
    args = parser.parse_args()
    destination = Path(args.output).resolve()
    files = public_files()
    for p in files:
        if p.is_symlink() or not p.resolve().is_relative_to(ROOT):
            parser.error("public files must be regular files inside the repository")
        if p.suffix == ".jsonl" and not p.is_relative_to(ROOT / "examples/synthetic"):
            parser.error("only explicit synthetic JSONL fixtures can be packaged")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        for p in files:
            archive.write(p, "gdtaid-research/" + p.relative_to(ROOT).as_posix())
    print(f"Packaged {len(files)} public files. No PDF, private data, weights or run outputs included.")


if __name__ == "__main__":
    main()
