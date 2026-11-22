"""One-time, workspace-contained study relocation with an original-text backup."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from datetime import datetime, timezone
import csv
import hashlib
import io
import json
import os
import re
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MOVES = {
    "results/pretrained_finetuning_100k/provenance/final_review.py": "experiments/06_pretrained_finetuning_100k/scripts/final_review.py",
    "results/native_ppo": "experiments/01_native_ppo/results",
    "results/fast_study": "experiments/02_fast_ppo/results",
    "results/behavior_pilots": "experiments/03_behavior_pilots/results",
    "results/pretrained_candidates": "experiments/04_pretrained_baseline/inputs",
    "results/pretrained_audit": "experiments/04_pretrained_baseline/results",
    "results/pretrained_finetuning_5k": "experiments/05_pretrained_finetuning_5k/results",
    "results/pretrained_finetuning_100k": "experiments/06_pretrained_finetuning_100k/results",
    "results/_metadata": "experiments/_metadata/previous_layout",
    "configs/experiment.yaml": "experiments/01_native_ppo/configs/experiment.yaml",
    "configs/fast.yaml": "experiments/02_fast_ppo/configs/fast.yaml",
    "configs/behavior_pilots.yaml": "experiments/03_behavior_pilots/configs/behavior_pilots.yaml",
    "configs/pretrained.yaml": "experiments/05_pretrained_finetuning_5k/configs/pretrained.yaml",
    "configs/report.yaml": "experiments/06_pretrained_finetuning_100k/configs/report.yaml",
    "docs/fast_study.md": "experiments/02_fast_ppo/docs/fast_study.md",
    "docs/behavior_pilots.md": "experiments/03_behavior_pilots/docs/behavior_pilots.md",
    "docs/pretrained_baseline.md": "experiments/04_pretrained_baseline/docs/pretrained_baseline.md",
    "docs/pretrained_results.md": "experiments/05_pretrained_finetuning_5k/docs/pretrained_results.md",
    "docs/pretrained_repeats.md": "experiments/05_pretrained_finetuning_5k/docs/pretrained_repeats.md",
    "docs/report_study_protocol.md": "experiments/06_pretrained_finetuning_100k/docs/report_study_protocol.md",
    "scripts/run_fast_study.py": "experiments/02_fast_ppo/scripts/run_fast_study.py",
    "scripts/run_behavior_pilots.py": "experiments/03_behavior_pilots/scripts/run_behavior_pilots.py",
    "scripts/fetch_pretrained.py": "experiments/04_pretrained_baseline/scripts/fetch_pretrained.py",
    "scripts/run_report_study.py": "experiments/06_pretrained_finetuning_100k/scripts/run_report_study.py",
    "scripts/review_report_study.py": "experiments/06_pretrained_finetuning_100k/scripts/review_report_study.py",
    "scripts/watch_report_development.py": "experiments/06_pretrained_finetuning_100k/scripts/watch_report_development.py",
}
TEXT = {".py", ".md", ".yaml", ".yml", ".json", ".csv", ".txt", ".log", ".toml"}


def relocated(path):
    path = str(path).replace("\\", "/")
    for old, new in sorted(MOVES.items(), key=lambda item: -len(item[0])):
        if path == old or path.startswith(old + "/"):
            return new + path[len(old):]
    return path


def replace_paths(value):
    if "/" not in value and "\\" not in value:
        return value
    protected = {}
    # A new path may end with an old config filename; protect it on repeat use.
    for new in sorted(MOVES.values(), key=len, reverse=True):
        for form in (new, *(new.replace("/", "\\" * n) for n in (1, 2, 4))):
            token = f"@@RELOCATED{len(protected)}@@"
            if form in value:
                value = value.replace(form, token)
                protected[token] = form
    for old, new in sorted(MOVES.items(), key=lambda item: -len(item[0])):
        # Absolute repo paths and standalone repo-relative paths need different
        # boundaries: a valid ../docs/file.md link is not a root docs/file.md.
        value = value.replace((ROOT / old).as_posix(), (ROOT / new).as_posix())
        value = re.sub(r"(?<![\w/\\])" + re.escape(old), lambda _: new, value)
        for n in (4, 2, 1):
            absolute_old = str(ROOT / old).replace("\\", "\\" * n)
            absolute_new = str(ROOT / new).replace("\\", "\\" * n)
            value = value.replace(absolute_old, absolute_new)
            pattern = r"(?<![\w/\\])" + re.escape(old.replace("/", "\\" * n))
            value = re.sub(pattern, lambda _: new.replace("/", "\\" * n), value)
    for token, form in protected.items():
        value = value.replace(token, form)
    return value


def replace_object(value):
    if isinstance(value, str):
        return replace_paths(value)
    if isinstance(value, list):
        return [replace_object(item) for item in value]
    if isinstance(value, dict):
        return {replace_paths(key): replace_object(item) for key, item in value.items()}
    return value


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def numeric_csv(data):
    digest = hashlib.sha256()
    count = 0
    for i, row in enumerate(csv.reader(io.StringIO(data.decode("utf-8-sig")))):
        for j, cell in enumerate(row):
            try:
                float(cell)
            except ValueError:
                continue
            digest.update(f"{i}:{j}:{cell}\n".encode())
            count += 1
    return dict(cells=count, sha256=digest.hexdigest())


def begin():
    if (HERE / "before.json").exists():
        raise RuntimeError("Relocation already started; do not repeat moves")
    candidates = [ROOT / name for name in ("README.md", ".gitignore", "pyproject.toml", "requirements.txt")]
    for name in ("configs", "docs", "scripts", "src", "tests", "results"):
        candidates.extend(p for p in (ROOT / name).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    records = []
    with ZipFile(HERE / "original_text.zip", "w", ZIP_DEFLATED) as archive:
        for path in candidates:
            relative = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            record = dict(before=relative, after=relocated(relative), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
            if path.suffix in TEXT or path.name == ".gitignore":
                archive.writestr(relative, data)
            if path.suffix == ".csv":
                record["numeric_csv"] = numeric_csv(data)
            records.append(record)
    (HERE / "before.json").write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), moves=MOVES, files=records), indent=2) + "\n")
    for old, new in MOVES.items():
        source, target = (ROOT / old).resolve(), (ROOT / new).resolve()
        assert source.is_relative_to(ROOT) and target.is_relative_to(ROOT)
        assert source.exists() and not target.exists(), (source, target)
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(20):
            try:
                source.rename(target)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.25)
    print(f"Moved {len(MOVES)} study directories/files; backed up original text and {len(records)} file hashes.")


def rewrite():
    records = json.loads((HERE / "before.json").read_text())["files"]
    changed = 0
    for record in records:
        if record["after"] is None:
            continue
        path = ROOT / record["after"]
        if not path.is_file() or path.suffix not in TEXT:
            continue
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            continue
        if path.suffix == ".json":
            data = json.loads(text)
            replaced = replace_object(data)
            output = json.dumps(replaced, indent=2) + "\n" if replaced != data else text
        elif path.suffix == ".csv":
            rows = list(csv.reader(io.StringIO(text)))
            replaced = [[replace_paths(cell) for cell in row] for row in rows]
            if replaced == rows:
                continue
            stream = io.StringIO(newline="")
            csv.writer(stream, lineterminator="\r\n" if b"\r\n" in raw else "\n").writerows(replaced)
            output = stream.getvalue()
        else:
            output = replace_paths(text)
        if output != text:
            path.write_bytes(output.encode("utf-8"))
            changed += 1
    print(f"Rebased paths in {changed} active text files. Binary artifacts were not edited.")


def refresh_hashes():
    """Refresh active references after relocation; retain historical hash chains."""
    manifest = json.loads((HERE / "before.json").read_text())
    report_root = ROOT / "experiments/06_pretrained_finetuning_100k/results"
    protocol_path = report_root / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    previous = dict(protocol["source_hashes"])
    current = {name: sha(ROOT / name) for name in previous}
    protocol["source_hashes"] = current
    if "layout_migration" not in protocol:
        protocol["layout_migration"] = dict(utc=datetime.now(timezone.utc).isoformat(),
            reason="Study-local folders and concise documentation; path/default/report-format edits only. No training or formal evaluation rerun.",
            before_source_hashes=previous, after_source_hashes=current,
            original_text_archive="experiments/_metadata/original_text.zip")
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    records = [item for item in manifest["files"] if item["after"] is not None
               and (ROOT / item["after"]).is_file() and Path(item["after"]).suffix in TEXT
               and not item["after"].startswith("experiments/_metadata/")]
    history_path = HERE / "hash_history.json"
    saved = json.loads(history_path.read_text()) if history_path.exists() else {}
    histories = {item["after"]: set(saved.get(item["after"], [])) | {item["sha256"]} for item in records}
    json_paths = [p for p in (ROOT / "experiments").rglob("*.json") if "_metadata" not in p.parts]
    for path in json_paths:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            continue
        for field in ("source_hashes", "analysis_source_hashes"):
            for name, expected in data.get(field, {}).items():
                relative = Path(name).relative_to(ROOT).as_posix() if Path(name).is_absolute() else name
                if relative in histories:
                    histories[relative].add(expected)
        if "report_sha256" in data:
            histories["experiments/06_pretrained_finetuning_100k/results/report.md"].add(data["report_sha256"])
        if "final_review" in data:
            histories["experiments/06_pretrained_finetuning_100k/results/report.md"].add(data["final_review"]["report_sha256"])
    for iteration in range(20):
        substitutions = {}
        for name, history in histories.items():
            current_hash = sha(ROOT / name)
            for old in history:
                if old != current_hash:
                    if old in substitutions and substitutions[old] != current_hash:
                        raise RuntimeError(f"Ambiguous metadata hash relocation: {name}")
                    substitutions[old] = current_hash
            history.add(current_hash)

        def update(value, key=""):
            if key in ("original_source_hashes", "execution_amendments", "layout_migration"):
                return value
            if isinstance(value, str):
                return substitutions.get(value, value)
            if isinstance(value, list):
                return [update(item) for item in value]
            if isinstance(value, dict):
                return {name: update(item, name) for name, item in value.items()}
            return value

        changes = 0
        for path in json_paths:
            data = json.loads(path.read_text()); replaced = update(data)
            if data != replaced:
                path.write_text(json.dumps(replaced, indent=2) + "\n")
                changes += 1
        if not changes:
            break
    else:
        raise RuntimeError("Metadata hash dependencies did not settle")
    history_path.write_text(json.dumps({key: sorted(value) for key, value in histories.items()}, indent=2) + "\n")
    print(f"Reconciled active metadata hashes in {iteration + 1} passes; original hash chains remain archived.")


if __name__ == "__main__":
    import sys
    {"begin": begin, "rewrite": rewrite, "hashes": refresh_hashes}[sys.argv[1]]()
