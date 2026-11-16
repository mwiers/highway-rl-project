# Pretrained traffic-aware baseline

The selected **starting point for reward fine-tuning** is the public
[manuelFabiano/highway-fast-v0 DQN checkpoint](https://huggingface.co/manuelFabiano/highway-fast-v0).
Its model card declares Apache-2.0. This is a usable behavioral baseline, with
remaining safety weaknesses; it is not a validated safe-driving policy.

## Source and compatibility

- Repository commit: `c15ab742d51e240e094f426e4a4fe878396bd540`.
- File: `dqn_highway_fast.zip`, 1,207,107 bytes.
- SHA256: `4b261cb3272aeeee0d420360a63a0514d8157e1dc51166fd46ba9344b42c98c3`.
- Checkpoint records 460,000 pretraining steps and training seed 1042.
- SB3 DQN, ReLU MLP with two 256-unit hidden layers; native (5,5) kinematics
  and five discrete actions. Discount 0.9; original learning rate 0.0005;
  replay capacity 100,000; batch 64; one update per step after warmup;
  target-network update interval 1,000 steps.
- Publisher used SB3 2.9.0, PyTorch 2.12.0, Gymnasium 1.2.3, Python 3.12.3
  and NumPy 2.5.1 on Linux with CUDA. Our tensor import and evaluation work
  with the project's installed versions, on CPU and HighwayEnv 1.12.1.

**Provenance limitation:** the model card contains only the license declaration.
Original HighwayEnv version, complete environment configuration, reward design,
training code, training curves and original evaluation seeds are not supplied.
We cannot claim its pretraining used the native M0 reward, or reproduce its
pretraining. The fast-task defaults are an explicit audit assumption, tested
locally. Future reward comparisons study adaptation from this fixed checkpoint,
not learning from scratch or a controlled comparison of RL algorithms.

`scripts/fetch_pretrained.py` saves pinned repository metadata, the publisher's
license declaration, file hashes and download provenance. `import_dqn` imports
only tensor weights into the inspected standard SB3 architecture. External
cloudpickled classes, optimizer and runtime objects are not executed/restored.

Other leads were not selected: `ashishpandian/highway_attention_ppo` contained
no weights at inspection. The public Naga Sri Ram highway PPO repository has
weights but no explicit reuse license was found. The official HighwayEnv
attention PPO script is useful training code, but a matching downloadable
checkpoint was not established. No claim is made that all public models were searched.

## Behavioral evidence

An initial 10-episode screen on seeds 40000–40009 gave 28.88 m/s and one
collision. An independent 50-episode confirmation used seeds 41000–41049,
shared across all policies, native `highway-fast-v0` physics and base reward
(`high_speed_reward=0.4`). No training occurred during these evaluations.

| Policy | Mean episode speed | Collisions | Mean lane changes | Mean duration |
|---|---:|---:|---:|---:|
| Frozen pretrained DQN | 28.743 m/s | 4/50 | 8.26 | 29.10 s |
| Previous M0 PPO, training seed 0 | 19.989 m/s | 4/50 | 0 | 28.96 s |
| Always choose SLOWER | 19.989 m/s | 4/50 | 0 | 28.96 s |
| Always choose FASTER | 28.673 m/s | 50/50 | 0 | 9.78 s |

The DQN improves mean episode speed by 43.8% over the previous PPO on this
seed set. Equal observed collision counts do not establish equal underlying
safety; the two policies crash on different seeds. The previous PPO was trained
with speed reward 0.8 and 30,720 steps. Its diagnostic evaluation here uses the
common native 0.4 reward, which does not affect deterministic decisions or physics.
These are baseline diagnostics with different training histories, not a fair
PPO-versus-DQN experiment.

The DQN's action fractions were left 20.76%, idle 41.24%, right 22.96%, faster
6.87%, slower 8.18%. Controlled native observations also show a traffic response:
at ego speed 25 m/s, with both adjacent lanes occupied, it chooses IDLE for a
distant leader and SLOWER for a 20 m/s leader with 5 m bumper clearance. This
holds at ego x=150 m (near native starting positions) and x=500 m. At 20 m/s
with a distant leader and occupied adjacent lanes it chooses FASTER.

Remaining patterns worth monitoring during fine-tuning:

- Low-TTC exposure averages **11.05%**, and low-THW exposure **93.54%**.
  These are means of episode fractions among physically applicable states,
  using TTC <1.5 s and THW <3 s. They are not fractions of all simulated frames.
- Frequent lane changes may reflect passing or unnecessary switching; lane
  counts alone do not distinguish them. Do not reward lane-changing itself.
- Some stress probes suggest unsafe lateral choices. At x=50 m, ego 25 m/s,
  a close leader and occupied neighboring lanes, it chooses RIGHT instead of
  braking. At x=150/500 m it brakes in that same relative scene. This reveals
  sensitivity to the observer's absolute ego-position feature. The x=50 fixture
  is outside the 148.96–156.11 m starting-position range in these 50 seeds.
- TTC/THW shaping measures forward interactions in physically occupied lanes.
  It does not guarantee rear/lateral collision avoidance or eliminate weaving.

Raw episodes, Q-value probes and summary:
`results/pretrained_audit/confirmation/`. The original 36 probes are retained;
`probes_extended.csv` adds the x=150 m fixtures for 54 total states. The
comparison figure is `figures/baseline_comparison.png` (also PDF).

## Methodology for fine-tuning

Use `configs/pretrained.yaml`; this is separate from the earlier PPO studies.

1. Change the algorithm to **DQN**, initialize every arm from the pinned online
   and target networks, and report the 460,000 source steps separately.
2. Keep native fast-task defaults and native speed reward **0.4** common to all
   arms. Earlier 0.8 experiments remain separate. This choice does not claim
   0.4 is an optimized reward weight.
3. Fine-tune M0 as well as M1/M2 for equal additional budgets. Retain the frozen
   checkpoint as a reference. A frozen M0 versus updated M1/M2 would confound
   reward shaping with additional training.
4. Start each arm with an empty replay buffer, fresh optimizer and fresh
   exploration schedule. No transitions with old reward labels are reused.
   Record initial tensor hashes, source checksum, steps, updates and settings.
5. Start with a **5,000-step, seed-0 development pilot** for each arm, with
   learning rate 0.0001 and exploration 0.1 → 0.03 over the first 20% of steps.
   The first 100 transitions use SB3's random replay warmup. These are practical
   starting settings, not demonstrated optimal hyperparameters.

Evaluation seeds 42000–42049 are for development. If behavior remains responsive
and the safety/efficiency tradeoff is useful, confirm across fine-tuning seeds
0, 1 and 2 with identical settings and budgets. Freeze the settings before a
final evaluation on untouched seeds 50000–50099. Do not tune against the final
set. Shared initialization permits a conditional reward comparison; it does
not measure variation across independently pretrained models.

The 5,000-step three-arm pilot should take roughly 10–15 minutes including
evaluation, estimated from the short local checks. This is a runtime estimate,
not a convergence guarantee. The seed-0 pilot is now complete; measured runtime,
results and the controlled braking regressions are recorded in
[pretrained_results.md](pretrained_results.md).

## Commands

Run from `highway-rl/` with the existing virtual environment activated. The
checkpoint is already downloaded. To fetch it on a fresh checkout:

```powershell
python scripts/fetch_pretrained.py --repo manuelFabiano/highway-fast-v0 --revision c15ab742d51e240e094f426e4a4fe878396bd540 --file dqn_highway_fast.zip --file README.md
```

Run the proposed development experiment:

```powershell
python -m highway_rl.fine_tune --config configs/pretrained.yaml --reward all --seed 0 --steps 5000
python -m highway_rl.evaluate --config configs/pretrained.yaml --reward all --seed 0
python -m highway_rl.plots --config configs/pretrained.yaml --seed 0
```

The comparison checks algorithm settings, source checkpoint, initial tensor
hashes, task, budgets, safety parameters and evaluation seeds/thresholds.

Verification completed: 256 additional steps per arm, 156 gradient updates
each, identical starting tensors and empty replay/optimizer state, three
distinct saved policies, reload/evaluation/plotting, and rejection of a
comparison with mismatched initialization. The 2-episode smoke evaluations
only verify software operation; they do not establish a safety improvement.
All 15 automated checks passed. Smoke artifacts are isolated in
`results/pretrained_audit/smoke/`; the selected baseline remains unmodified.
