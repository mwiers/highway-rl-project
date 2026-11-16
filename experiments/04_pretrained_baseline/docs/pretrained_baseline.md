# Public DQN baseline: source and validation

## Selected source

[manuelFabiano/highway-fast-v0](https://huggingface.co/manuelFabiano/highway-fast-v0),
commit `c15ab742d51e240e094f426e4a4fe878396bd540`, file `dqn_highway_fast.zip`.
The model card declares Apache-2.0. Recorded SHA256:
`4b261cb3272aeeee0d420360a63a0514d8157e1dc51166fd46ba9344b42c98c3`.

The checkpoint records 460,000 training steps, seed 1042 and an SB3 DQN with two
256-unit ReLU layers, (5,5) observations and five actions. A tensor-only importer
loads inspected online/target weights into local SB3; external cloudpickled
runtime objects and the original optimizer are not restored.

**Limitation:** the publisher did not provide the original full task/reward
configuration, HighwayEnv version or training code. Its pretraining cannot be
reproduced from the supplied material. Subsequent comparisons are conditional
adaptation from this one checkpoint, not PPO-versus-DQN benchmarks.

## Behavioral confirmation

After a 10-case screen, confirmation used 50 different shared cases,
41000-41049, native fast-task physics and native speed weight 0.4:

| Policy | Mean speed | Collisions |
|---|---:|---:|
| Frozen public DQN | 28.743 m/s | 4/50 |
| Previous minimum-speed PPO | 19.989 m/s | 4/50 |
| Always SLOWER | 19.989 m/s | 4/50 |
| Always FASTER | 28.673 m/s | 50/50 |

The DQN used all five actions and changed its action between distant-leader and
close-leader fixtures. Equal collision counts with PPO do not establish equal
safety, and their training histories differ.

The baseline still followed closely, changed lanes frequently and showed
absolute-position sensitivity in synthetic probes. Low-TTC and low-THW exposure
were about 11.05% and 93.54% among applicable states. It was a usable starting
point, not a validated safe controller.

[Confirmation artifacts](../results/confirmation/) contain raw episodes, model,
probes and figures. Fine-tuning returned to native speed weight **0.4**, common
to all arms; the earlier PPO study's 0.8 choice was not carried forward.
