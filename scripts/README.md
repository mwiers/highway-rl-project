# Shared diagnostic tools

These implementations stay central because more than one study uses them.
Use the study-local entry points documented in each experiment folder.

| File | Shared responsibility |
|---|---|
| [audit_pretrained.py](audit_pretrained.py) | Baseline evaluation and native-observation action/Q probes |
| [review_pretrained_results.py](review_pretrained_results.py) | Seed-specific review and controlled emergency fixtures |
| [review_pretrained_repeats.py](review_pretrained_repeats.py) | Three-seed combination and reward-signal audit |

Training, evaluation, safety calculations, plotting and playback remain in
[src/highway_rl](../src/highway_rl/). Study-specific runners live under
[experiments](../experiments/README.md).
