# Inspected native baseline

Verified on 2026-11-10 by reading the installed Python source with
`inspect.getsource` and exercising `gym.make("highway-v0")`. These findings
describe the local installation, not assumed upstream documentation. The full
inherited/default configuration is recorded in `../configs/experiment.yaml`;
a test compares it against the installed `HighwayEnv.default_config()`.

## Runtime and dependencies

| Component | Observed version/status |
|---|---|
| Python | CPython 3.10.11, 64-bit AMD64 |
| Gymnasium | 1.4.0 |
| HighwayEnv (`highway-env`) | 1.12.1 |
| NumPy | 1.26.4 |
| PyYAML | 6.0.3 |
| pandas | 2.3.3 |
| matplotlib | 3.10.8 |
| pygame runtime / pygame-ce | 2.5.8 (SDL 2.32.10) |
| pygame distribution metadata | 2.6.1 also installed; imported runtime is pygame-ce |
| SciPy | 1.15.3 |
| pytest | 9.2.0; added only to the project-local `.venv` |
| Stable-Baselines3 | Not installed |
| PyTorch | Not installed |
| setuptools | 65.5.0 |
| pip | Global 26.2.1; project `.venv` 23.0.1 |

Host: Windows, reported by Python as `Windows-10-10.0.26200-SP0`;
Intel64 Family 6 Model 154 Stepping 3 CPU; 20 logical CPUs. No GPU or training
performance assessment was performed. The existing interpreter is
`C:\Users\Mason\AppData\Local\Programs\Python\Python310\python.exe`.
The project `.venv` was created with `--system-site-packages` to reuse that
installation. Simulator packages were not upgraded. Stable-Baselines3/PyTorch
compatibility remains unverified until the next phase.
HighwayEnv declares a `pygame-ce` dependency. Both pygame distributions have
metadata in this interpreter, but `pygame.version.ver` reports the pygame-ce
runtime recorded above; no rendering package was changed.

## Interface and observation

- Entry point: `highway_env.envs.highway_env:HighwayEnv`, registered by importing
  `highway_env`. No Gymnasium `max_episode_steps` is registered; the environment
  implements its own simulated-time truncation.
- `reset(seed=...) -> (observation, info)`;
  `step(action) -> (observation, reward, terminated, truncated, info)`.
  Stop when either ending flag is true. `render_mode=None` is headless.
- `Box(-inf, inf, (5, 5), float32)` observation space. The actual default
  observations are normalized and clipped; the Box declaration itself is
  unbounded.
- Kinematic columns: `presence, x, y, vx, vy`. First row is the ego vehicle;
  at most four nearby objects follow, sorted by absolute longitudinal distance.
  Missing rows are zero-padded. Other-object position/velocity are relative to
  ego (`absolute=False`), but the ego row uses its own absolute state.
- Normalization maps x from `[-200, 200]` m, y from `[-16, 16]` m for four lanes,
  and vx/vy from `[-80, 80]` m/s into `[-1, 1]`. Presence stays 0/1. Values
  outside the ranges are clipped. These are observation scales, not safety
  thresholds. Perception distance is 200 m.
- `see_behind=False` still allows vehicles up to two ego lengths behind in the
  nearby-object filter. The observation includes obstacles if present. It is
  not a complete list of traffic or a same-lane leader measurement.
- Info includes ego `speed`, `crashed`, `action`, and the unweighted `rewards`
  components. On reset, `action` is a sampled placeholder, not an executed
  control decision.

## Actions, road, traffic, and timing

`Discrete(5)` mapping:

| ID | Action |
|---|---|
| 0 | LANE_LEFT |
| 1 | IDLE |
| 2 | LANE_RIGHT |
| 3 | FASTER |
| 4 | SLOWER |

The ego is an `MDPVehicle` using built-in low-level controllers, with default
target speeds `[20, 25, 30]` m/s and initial speed 25 m/s. IDLE maintains the
current target, including any ongoing lane change. All five IDs belong to the
action space; `env.unwrapped.get_available_actions()` reports which lane/speed
changes are currently feasible. IDLE is always available. Boundary lane changes
and speed changes beyond the target-speed endpoints do not add new states to
the discrete control range.

The road contains four parallel, straight, 4 m lanes, 10,000 m long, with a
30 m/s speed limit. Lane indices are `("0", "1", lane_id)`, with lane IDs 0-3
increasing toward the right. The ego's initial lane is random
(`initial_lane_id=None`). There is one controlled vehicle plus 50 surrounding
`highway_env.vehicle.behavior.IDMVehicle` vehicles: **51 total**.
The surrounding IDM vehicles use built-in longitudinal and lane-change
behavior; initial speeds are sampled from 70-80% of the lane speed limit
(21-24 m/s), and `randomize_behavior()` samples each IDM acceleration exponent.
`ego_spacing=2`, `vehicles_density=1`; the latter affects random spawn spacing,
not a vehicle count per kilometre.

Simulation frequency is 15 Hz and policy frequency is 1 Hz: each default step
advances one simulated second through 15 physics ticks. Duration is 40 simulated
seconds, giving 40 decisions if no earlier termination occurs. `terminated` is
true on ego crash, or on off-road travel only if `offroad_terminal=True`.
The default is false. `truncated` is true when simulated time reaches 40 s;
both flags can be true on the same step.

Collision handling uses vehicle rectangle/polygon intersection after a fast
distance precheck, with swept motion also used to calculate imminent impact.
Current solid-object intersection sets `crashed=True`. Nominal vehicle length
and width are 5 m and 2 m. Off-road status comes from the current lane's
`on_lane` check, not a TTC/THW threshold.

## Exact native reward

For the default four-lane road, let:

```text
C = float(ego.crashed)
L = ego.target_lane_index[2] / 3
V = clip((ego.speed * cos(ego.heading) - 20) / (30 - 20), 0, 1)
O = float(ego.on_road)

raw_reward = -1 * C + 0.1 * L + 0.4 * V
M0_reward = ((raw_reward - (-1)) / (0.4 + 0.1 - (-1))) * O
          = ((raw_reward + 1) / 1.5) * O
```

`_rewards(action)` returns `collision_reward`, `right_lane_reward`,
`high_speed_reward`, and `on_road_reward`. `_reward(action)` weights these by
matching config keys (missing keys have weight zero), then linearly maps the
sum from `[-1, 0.5]` to `[0, 1]` when `normalize_reward=True`, then multiplies
by the on-road indicator. Speed is forward speed, not scalar speed alone.
Lane preference uses the **target lane** for this controlled vehicle, even
during a lane change. In general its denominator is
`max(number_of_side_lanes - 1, 1)`.

`lane_change_reward=0` exists in the config, but this installed implementation
does **not** return a lane-change component from `_rewards`; changing that config
key alone would not introduce a penalty. There is no configured additive
on-road coefficient. The final multiplication supplies its effect.
Only the speed component is explicitly clipped; the final normalization is a
linear map, not a generic final reward clip. Default states still yield rewards
in `[0, 1]`.

Hand-checked examples on-road: lane 0 at 25 m/s gives `1.2/1.5 = 0.8`;
lane 3 at 30 m/s gives `1`; a crashed ego in lane 0 at 30 m/s still gives
`0.4/1.5`, not necessarily zero. Off-road reward is zero, even though the
default does not terminate for that reason. Tests verify these examples,
speed clipping, and equality with a separately instantiated native environment.

## Seeding and configuration behavior

Repeated explicit `reset(seed=...)` reproduces the initial observation and
every vehicle's position, speed, and heading in this installation. A fixed
action sequence also reproduces rollout observations, rewards, and flags across
separate native/project instances. This is local reproducibility evidence,
not a guarantee across package versions or platforms.

`reset(seed=...)` does not seed action sampling. HighwayEnv recreates its action
space during reset, and reset info samples a placeholder action. For random
rollouts, call `env.action_space.seed(action_seed)` **after reset**. Full reset
info equality is not claimed. Test seeds are separate from the pending
experimental seed lists.

`AbstractEnv.configure` updates the top-level dictionary; nested observation
and action dictionaries are replaced, not recursively merged.
`offscreen_rendering=None` is a native automatic value: it becomes true for
headless/rgb_array modes and false for human mode. The project's factory passes
the inspected config directly to `gym.make`; it uses no custom reward class,
wrapper, reward normalization, or training code.

## Future reward integration and physical-state access

A suitable future additive integration is a Gymnasium reward/step wrapper
around the native environment: obtain the unchanged native step result and add
only approved safety terms to its returned reward. A narrow `HighwayEnv`
subclass overriding `_reward(action)` and calling `super()._reward(action)` is
another source-supported option. Preserve the normalized native contribution;
adding components inside `_rewards` would also subject them to native weighting,
normalization, and on-road gating. No extension is implemented in Step 1.

Physical state is accessible through `env.unwrapped.vehicle` and
`env.unwrapped.road.vehicles`. `road.neighbour_vehicles(ego, ego.lane_index)`
finds preceding/following objects by lane projection and lateral membership
(including a built-in margin); `lane.local_coordinates(position)` supplies
longitudinal coordinates. `ego.lane_distance_to(other)` is **center-to-center**
longitudinal separation, not a bumper gap. Geometry and heading must be
considered before choosing a future gap/leader definition. The current-lane
and target-lane distinction also needs an explicit policy during lane changes.
Those choices, undefined-value representation, and literature-supported safety
parameters remain pending; this inspection does not implement or approve them.

## Source locations inspected

Paths are relative to the installed Python `Lib/site-packages/`:

- `highway_env/envs/highway_env.py`: defaults, road/traffic creation, reward,
  termination, truncation.
- `highway_env/envs/common/abstract.py`: inherited defaults, configure,
  reset/step, action-space recreation, simulator timing, info.
- `highway_env/envs/common/action.py` and `observation.py`: discrete actions,
  available actions, kinematic rows/features/scales.
- `highway_env/vehicle/controller.py`, `kinematics.py`, `behavior.py`, and
  `objects.py`: targets, spawning, state/geometry, behavior randomization,
  collision handling.
- `highway_env/road/road.py`, `road/lane.py`, and `utils.py`: lane network,
  neighbour lookup, lane width, linear reward mapping.
