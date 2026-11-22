# Layout provenance

This folder records documentation and path relocation, not a training experiment.

- `original_text.zip`: original docs, scripts, configs and text results before this cleanup.
- `before.json`: original file hashes, CSV numeric fingerprints and move map.
- `previous_layout/`: provenance of the earlier results-only cleanup.
- `reorganize.py`: one-time relocation and path-rewriting procedure.
- `verification.json`: final path, artifact and numeric-preservation checks.
- `runtime_verification.json`: command, policy reload and sample-replay checks.
- `verify_layout.py` / `verify_runtime.py`: repeat these read-only checks locally.

Historical records and ZIP members retain their original names and paths as
execution evidence. Current study files and commands point to the numbered
folders. Local backup archives and detailed manifests are ignored by Git.
