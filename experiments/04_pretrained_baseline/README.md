# 04 - Pretrained baseline selection

Find and validate a functional traffic-aware initialization for reward
fine-tuning. [Source, compatibility and findings](docs/pretrained_baseline.md).

| Location | Contents |
|---|---|
| [inputs/](inputs/) | Pinned public checkpoint, model card, checksums and download provenance |
| [configs/audit.yaml](configs/audit.yaml) | Native fast-task audit settings |
| [scripts/fetch_pretrained.py](scripts/fetch_pretrained.py) | Pinned download utility |
| [scripts/audit.py](scripts/audit.py) | Local entry point to the shared audit tool |
| [results/](results/) | Initial screen, confirmation and smoke verification |
| [results/confirmation/](results/confirmation/) | Selected frozen model, 50-case comparison and probes |

From the repository root, the retained source can be fetched with:

```powershell
python experiments/04_pretrained_baseline/scripts/fetch_pretrained.py --repo manuelFabiano/highway-fast-v0 --revision c15ab742d51e240e094f426e4a4fe878396bd540 --file dqn_highway_fast.zip --file README.md
```

The audit entry point accepts `--checkpoint`, `--episodes`, `--seed-start` and
`--output-dir`; use a new output directory for another audit. Shared observation
probes remain in [scripts/audit_pretrained.py](../../scripts/audit_pretrained.py).
Both fine-tuning studies reference this study's original input and frozen model.
