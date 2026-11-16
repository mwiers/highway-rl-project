"""Fetch public Hugging Face metadata and explicitly selected checkpoint files.

Downloads are pinned to the repository commit and saved with SHA256 provenance.
This script never imports or executes downloaded code.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import Request, urlopen


def read_url(url):
    request = Request(url, headers={"User-Agent": "highway-rl-baseline-audit/0.1"})
    with urlopen(request, timeout=60) as response:
        data = response.read(100_000_001)
    if len(data) > 100_000_000:
        raise ValueError("Download exceeds the 100 MB per-file audit limit")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", action="append", required=True)
    parser.add_argument("--file", action="append", default=[])
    parser.add_argument("--revision", help="pin a specific 40-character model repository commit")
    args = parser.parse_args()
    root = (Path(__file__).resolve().parents[1] / "results/pretrained_candidates").resolve()
    if args.revision and not re.fullmatch(r"[a-f0-9]{40}", args.revision):
        raise ValueError("revision must be a full hexadecimal commit hash")
    for repo in args.repo:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
            raise ValueError("Use a public Hugging Face owner/model identifier")
        revision = f"/revision/{args.revision}" if args.revision else ""
        api_url = f"https://huggingface.co/api/models/{repo}{revision}?blobs=true"
        metadata = json.loads(read_url(api_url))
        commit = metadata["sha"]
        if args.revision and commit != args.revision:
            raise ValueError("Repository API did not return the requested revision")
        destination = root / repo.replace("/", "__") / commit
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "model_info.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        files = {item["rfilename"]: item for item in metadata.get("siblings", [])}
        print(json.dumps({"repo": repo, "commit": commit, "card": metadata.get("cardData"),
                          "files": list(files.values())}, indent=2), flush=True)
        for filename in args.file:
            if filename not in files:
                raise ValueError(f"{filename} is not listed by {repo}")
            path = (destination / filename).resolve()
            if not path.is_relative_to(destination.resolve()):
                raise ValueError("File must stay inside the candidate directory")
            data = read_url(f"https://huggingface.co/{repo}/resolve/{commit}/{quote(filename, safe='/')}")
            digest = hashlib.sha256(data).hexdigest()
            expected = files[filename].get("lfs", {}).get("sha256")
            if expected and digest != expected:
                raise ValueError("Checkpoint SHA256 does not match repository metadata")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            manifest = {"repo": repo, "commit": commit, "filename": filename,
                        "sha256": digest, "size": len(data)}
            path.with_name(path.name + ".provenance.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            print(f"Saved {path} ({len(data)} bytes, SHA256 {digest})", flush=True)


if __name__ == "__main__":
    main()
