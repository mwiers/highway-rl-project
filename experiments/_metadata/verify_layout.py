"""Audit relocated links, saved artifact references and unchanged numerical data."""
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
from urllib.parse import unquote
import csv
import hashlib
import io
import json
import math
import re
import yaml

from reorganize import ROOT, HERE, TEXT, numeric_csv, replace_paths


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    before = json.loads((HERE / "before.json").read_text())
    failures, missing = [], []
    binary, csv_files, numeric_cells, json_numbers, links, references = 0, 0, 0, 0, 0, 0
    with ZipFile(HERE / "original_text.zip") as archive:
        for item in before["files"]:
            if item["after"] is None:
                assert hashlib.sha256(archive.read(item["before"])).hexdigest() == item["sha256"]
                continue
            path = ROOT / item["after"]
            if not path.is_file():
                failures.append(f"Missing relocated file: {item['after']}")
                continue
            if path.suffix not in TEXT and path.name != ".gitignore":
                binary += 1
                if sha(path) != item["sha256"]:
                    failures.append(f"Changed binary artifact: {item['after']}")
            if path.suffix == ".csv":
                csv_files += 1
                actual = numeric_csv(path.read_bytes())
                numeric_cells += actual["cells"]
                if actual != item["numeric_csv"]:
                    failures.append(f"Changed numerical CSV cells: {item['after']}")
            if path.suffix == ".json":
                original = json.loads(archive.read(item["before"]))
                current = json.loads(path.read_text())

                def compare_numbers(old, new, location=""):
                    nonlocal json_numbers
                    if isinstance(old, dict):
                        for key, value in old.items():
                            new_key = replace_paths(key)
                            if new_key in new:
                                compare_numbers(value, new[new_key], location + "/" + key)
                            elif isinstance(value, (int, float, bool)):
                                failures.append(f"Removed numeric JSON field: {path}:{location}/{key}")
                    elif isinstance(old, list):
                        for i, value in enumerate(old):
                            compare_numbers(value, new[i], location + f"/{i}")
                    elif isinstance(old, (int, float, bool)):
                        json_numbers += 1
                        if old != new and not (isinstance(old, float) and isinstance(new, float) and math.isnan(old) and math.isnan(new)):
                            failures.append(f"Changed numeric JSON field: {path}:{location}")
                compare_numbers(original, current)

    active = [ROOT / "README.md"]
    for name in ("docs", "scripts", "src", "tests", "experiments"):
        active.extend(p for p in (ROOT / name).rglob("*")
                      if p.is_file() and p.suffix in TEXT and "_metadata" not in p.parts
                      and "__pycache__" not in p.parts)
    old_results = [name for name in before["moves"] if name.startswith("results/")]
    for path in active:
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            continue
        for old in old_results:
            if old in text or old.replace("/", "\\") in text:
                failures.append(f"Stale results prefix: {path.relative_to(ROOT)}: {old}")
        if path.suffix == ".md":
            for raw in re.findall(r"\[[^\]]*\]\((<[^>]+>|[^)]+)\)", text):
                target = raw.strip("<>").split("#")[0]
                if not target or re.match(r"https?://|mailto:", target):
                    continue
                links += 1
                resolved = (path.parent / unquote(target)).resolve()
                if not resolved.exists():
                    missing.append(dict(file=str(path.relative_to(ROOT)), field="markdown", target=target))
        if path.suffix in (".json", ".yaml", ".yml", ".csv"):
            if path.suffix == ".csv":
                data = list(csv.reader(io.StringIO(text)))
            elif path.suffix == ".json":
                data = json.loads(text)
            else:
                data = yaml.safe_load(text)

            def check(value, field=""):
                nonlocal references
                if isinstance(value, dict):
                    for key, item in value.items():
                        check(key, field + "/<key>")
                        check(item, field + "/" + key)
                elif isinstance(value, list):
                    for i, item in enumerate(value):
                        check(item, field + f"/{i}")
                elif isinstance(value, str) and (value.startswith(str(ROOT)) or value.startswith("experiments/")):
                    if any(x in value for x in ("\n", "*", "<", ">")):
                        return
                    references += 1
                    resolved = Path(value) if Path(value).is_absolute() else ROOT / value
                    if not resolved.exists():
                        missing.append(dict(file=str(path.relative_to(ROOT)), field=field, target=value))
            check(data)

    final = ROOT / "experiments/06_pretrained_finetuning_100k/results"
    index = json.loads((final / "evaluation/index.json").read_text())
    for key, entry in index.items():
        for target, expected in ((entry["model"], entry["model_sha256"]),
                                 (entry["csv"], entry["csv_sha256"]),
                                 (Path(entry["csv"]).with_suffix(".json"), entry["metadata_sha256"])):
            if sha(target) != expected:
                failures.append(f"Evaluation hash mismatch: {key}: {target}")
    protocol = json.loads((final / "protocol.json").read_text())
    for name, expected in protocol["source_hashes"].items():
        if sha(ROOT / name) != expected:
            failures.append(f"Current source hash mismatch: {name}")
    assert len(index) == 56
    assert len(list((ROOT / "docs").glob("*.md"))) == 1
    assert all((ROOT / "experiments" / name / "README.md").is_file() for name in
               ("01_native_ppo", "02_fast_ppo", "03_behavior_pilots", "04_pretrained_baseline",
                "05_pretrained_finetuning_5k", "06_pretrained_finetuning_100k"))
    record = dict(status="passed" if not (failures or missing) else "needs_attention",
                  preserved_binary_artifacts=binary, csv_files=csv_files, unchanged_numeric_csv_cells=numeric_cells,
                  unchanged_numeric_json_fields=json_numbers, markdown_links=links, artifact_path_references=references,
                  failures=failures, unresolved_paths=missing, full_study_retraining_or_evaluation_regeneration=False)
    (HERE / "verification.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({**record, "unresolved_paths": missing[:20]}, indent=2))
    return record


if __name__ == "__main__":
    verify()
