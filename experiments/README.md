# Experiment folders

Folders are numbered by study chronology. The seven methodology steps include
both the initial and repeated 5k stages, which share folder 05.

| Folder | Scope |
|---|---|
| [01_native_ppo](01_native_ppo/README.md) | Original native-task PPO comparison |
| [02_fast_ppo](02_fast_ppo/README.md) | Fast-task PPO comparison and speed-reward pilot |
| [03_behavior_pilots](03_behavior_pilots/README.md) | Empty road, rollout, discount and entropy diagnostics |
| [04_pretrained_baseline](04_pretrained_baseline/README.md) | Downloaded source checkpoint and compatibility/behavior audit |
| [05_pretrained_finetuning_5k](05_pretrained_finetuning_5k/README.md) | Seed-0 pilot, seeds 1/2 repeats and shared analysis |
| [06_pretrained_finetuning_100k](06_pretrained_finetuning_100k/README.md) | Final fixed-budget study, evaluation and playback artifacts |

Each folder's README maps its configuration, scripts, documentation and results.
Study-specific runners live with their study. Shared implementations remain in
[the package](../src/highway_rl/) and [scripts](../scripts/); small study-local
entry points call the shared diagnostic implementations.

Cross-study dependencies are intentional: the 5k and 100k studies use the
checkpoint audited in 04; behavior pilots reuse controls from 02. Follow their
saved manifests for the exact input model.

[_metadata](_metadata/README.md) retains relocation backups and verification.
Original source archives remain historical snapshots; active references use the
current folder layout. Run commands from the repository root.
