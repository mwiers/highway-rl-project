"""Shared configuration validation. No environment construction or execution."""

from copy import deepcopy
from pathlib import Path
from math import isfinite

import yaml

TREATMENTS = ("M0", "M1", "M2")
PPO_FIELDS = {
    "learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda",
    "clip_range", "clip_range_vf", "normalize_advantage", "ent_coef", "vf_coef",
    "max_grad_norm", "use_sde", "sde_sample_freq", "target_kl", "stats_window_size",
}


class ConfigError(ValueError):
    """A missing approval or invalid experimental setting."""


def load_config(path):
    """Load YAML, retaining null values; resolve paths only at the call site."""
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ConfigError("The experiment config must be a YAML mapping.")
    return config


def require_authorized(config):
    """Must run before gym.make: HighwayEnv.__init__ itself calls reset()."""
    if config.get("execution", {}).get("authorized") is not True:
        raise ConfigError("execution.authorized is false; real simulation is not authorized.")


def positive(value, label, *, integer=False, zero=False):
    """Check finite numbers without accepting booleans as integers."""
    minimum = 0 if zero else 0.0
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or (value < minimum if zero else value <= minimum)
            or (integer and not isinstance(value, int))):
        raise ConfigError(f"{label} must be an explicit finite {'integer' if integer else 'number'} {'>= 0' if zero else '> 0'}.")
    return value


def seed_list(value, label):
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{label} needs an approved nonempty seed list.")
    for seed in value:
        positive(seed, label, integer=True, zero=True)
        if seed >= 2**32:
            raise ConfigError(f"{label} seeds must be < 2**32.")
    if len(set(value)) != len(value):
        raise ConfigError(f"{label} must not contain duplicate seeds.")
    return value


def validate_structure(config):
    """Validate fixed controls without approving pending experimental values."""
    for key in ("config_version", "environment", "ppo", "training", "evaluation", "reward", "output", "execution"):
        if key not in config:
            raise ConfigError(f"Missing required field: {key}")
        if key != "config_version" and not isinstance(config[key], dict):
            raise ConfigError(f"{key} must be a configuration mapping.")
    if config["config_version"] != 2:
        raise ConfigError("Unsupported config_version; expected 2.")
    if config.get("algorithm") != {"name": "PPO", "policy": "MlpPolicy"}:
        raise ConfigError("The shared algorithm must remain PPO / MlpPolicy.")
    # Class-method inspection is safe: do not instantiate this class here.
    from highway_env.envs.highway_env import HighwayEnv
    if (config["environment"].get("id") != "highway-v0"
            or config["environment"].get("config") != HighwayEnv.default_config()):
        raise ConfigError("environment must preserve the complete installed highway-v0 defaults.")
    if config["training"].get("seeds") is not None:
        raise ConfigError("Use training.training_seeds; legacy training.seeds must stay null.")
    reward = config["reward"]
    if reward.get("active_model") != "M0" or reward.get("leader_selection") is not None or reward.get("gap_definition") is not None:
        raise ConfigError("Legacy active_model must stay M0; select CLI treatment and reward.geometry.convention explicitly.")
    if reward.get("undefined_measurement_representation") != "python_none_csv_blank_json_null":
        raise ConfigError("Undefined metrics must remain Python None / CSV blank / JSON null.")
    if config["training"].get("checkpoint_selection") != "final_step":
        raise ConfigError("Model selection must be final_step.")
    evaluation = config["evaluation"]
    if (evaluation.get("sampling") != "post_policy_step"
            or evaluation.get("lane_changes") != "occupied_lane_index_transitions"
            or evaluation.get("deterministic_actions") is not True):
        raise ConfigError("Evaluation requires deterministic actions, post-policy-step samples and occupied-lane transitions.")
    if not isinstance(config["output"].get("root"), str) or not config["output"]["root"].strip():
        raise ConfigError("output.root must be a nonempty path.")


def validate_measurement(config):
    geometry = config["reward"].get("geometry", {})
    if geometry.get("approved") is not True or geometry.get("convention") != "occupied_lane_projected_rectangles_v1":
        raise ConfigError("reward.geometry requires approval of the documented physical gap/lane convention.")
    for name in ("ttc_threshold_s", "thw_threshold_s"):
        positive(config["evaluation"].get(name), f"evaluation.{name}")


def validate_treatment(config, treatment):
    if treatment not in TREATMENTS:
        raise ConfigError(f"Unknown treatment: {treatment}")
    if treatment == "M0":
        return
    reward = config["reward"]
    if reward.get("approved") is not True or reward.get("missing_value_handling") != "neutral":
        raise ConfigError("Safety rewards need approval, including explicit missing_value_handling='neutral'.")
    for name in (("ttc",) if treatment == "M1" else ("ttc", "thw")):
        term = reward[name]
        positive(term.get("threshold_s"), f"reward.{name}.threshold_s")
        positive(term.get("penalty_weight"), f"reward.{name}.penalty_weight")
        if not term.get("shape") or not term.get("reference"):
            raise ConfigError(f"reward.{name} needs an approved shape and literature reference.")
    # No numerical curve is inferred from a name in YAML.
    raise ConfigError("M1/M2 penalty curves are intentionally unimplemented until the literature-supported function is approved.")


def validate_run(config, treatment, seed, *, purpose, split="validation", timesteps=None):
    """Fail closed before files, model loading, environment creation or seeding."""
    require_authorized(config)
    validate_structure(config)
    validate_treatment(config, treatment)
    validate_measurement(config)
    mode = config["execution"].get("mode")
    if mode not in ("verification", "experiment"):
        raise ConfigError("execution.mode must be explicitly approved as verification or experiment.")
    if mode == "experiment" and config["execution"].get("integration_verified") is not True:
        raise ConfigError("Real integration verification must pass before experiment mode.")
    training, evaluation, ppo = (config[k] for k in ("training", "evaluation", "ppo"))
    for label, block in (("training", training), ("evaluation", evaluation), ("ppo", ppo)):
        if block.get("approved") is not True:
            raise ConfigError(f"{label}.approved must be true after Prompter approval.")
    seeds = seed_list(training.get("training_seeds"), "training.training_seeds")
    positive(seed, "selected training seed", integer=True, zero=True)
    if seed not in seeds:
        raise ConfigError("The selected training seed is not in training.training_seeds.")
    validation = seed_list(evaluation.get("validation_scenario_seeds"), "evaluation.validation_scenario_seeds")
    final = seed_list(evaluation.get("final_scenario_seeds"), "evaluation.final_scenario_seeds")
    if set(seeds) & (set(validation) | set(final)) or set(validation) & set(final):
        raise ConfigError("Training, validation and final scenario seeds must be disjoint.")
    for name, scenarios in (("validation_episodes", validation), ("final_episodes", final)):
        positive(evaluation.get(name), f"evaluation.{name}", integer=True)
        if evaluation.get(name) != len(scenarios):
            raise ConfigError(f"evaluation.{name} must equal its scenario seed list length.")
    positive(evaluation.get("eval_frequency"), "evaluation.eval_frequency", integer=True)
    positive(training.get("checkpoint_frequency"), "training.checkpoint_frequency", integer=True, zero=True)
    if ppo.get("n_envs") != 1 or type(ppo.get("n_envs")) is not int:
        raise ConfigError("Only explicitly approved ppo.n_envs=1 is supported.")
    if ppo.get("device") not in ("cpu", "cuda", "auto"):
        raise ConfigError("Select an explicit ppo.device: cpu, cuda or auto.")
    params = ppo.get("hyperparameters")
    if not isinstance(params, dict) or set(params) != PPO_FIELDS:
        raise ConfigError(f"ppo.hyperparameters must explicitly contain {sorted(PPO_FIELDS)}.")
    for name in ("n_steps", "batch_size", "n_epochs", "stats_window_size"):
        positive(params.get(name), f"ppo.hyperparameters.{name}", integer=True)
    for name in ("learning_rate", "clip_range", "max_grad_norm"):
        positive(params.get(name), f"ppo.hyperparameters.{name}")
    for name in ("gamma", "gae_lambda"):
        positive(params.get(name), f"ppo.hyperparameters.{name}")
        if params[name] > 1:
            raise ConfigError(f"{name} must be <= 1.")
    for name in ("ent_coef", "vf_coef"):
        positive(params.get(name), f"ppo.hyperparameters.{name}", zero=True)
    for name in ("clip_range_vf", "target_kl"):
        if params.get(name) is not None:
            positive(params[name], f"ppo.hyperparameters.{name}")
    if not isinstance(params["normalize_advantage"], bool) or params["use_sde"] is not False or params["sde_sample_freq"] != -1:
        raise ConfigError("Explicit normalize_advantage and discrete-action use_sde=false/sde_sample_freq=-1 are required.")
    if params["batch_size"] <= 1 or params["n_steps"] < params["batch_size"] or params["n_steps"] % params["batch_size"]:
        raise ConfigError("n_steps must be a multiple of batch_size (> 1) for the single-env PPO rollout.")
    policy = ppo.get("policy_kwargs")
    if (not isinstance(policy, dict) or set(policy) != {"net_arch", "activation_fn", "optimizer_class", "optimizer_kwargs", "ortho_init"}
            or policy["activation_fn"] != "Tanh" or policy["optimizer_class"] != "Adam"
            or not isinstance(policy["ortho_init"], bool)):
        raise ConfigError("Explicit MLP net_arch, Tanh, Adam, optimizer_kwargs and ortho_init are required.")
    if not isinstance(policy["net_arch"], dict) or set(policy["net_arch"]) != {"pi", "vf"}:
        raise ConfigError("net_arch requires pi and vf layer lists.")
    for layers in policy["net_arch"].values():
        if not isinstance(layers, list) or not layers:
            raise ConfigError("MLP layers must be a nonempty list.")
        for width in layers:
            positive(width, "MLP layer width", integer=True)
    if not isinstance(policy["optimizer_kwargs"], dict) or set(policy["optimizer_kwargs"]) != {"eps"}:
        raise ConfigError("Explicit Adam optimizer_kwargs.eps is required.")
    positive(policy["optimizer_kwargs"]["eps"], "Adam eps")
    budget = positive(training.get("total_timesteps"), "training.total_timesteps", integer=True)
    if purpose == "train" and mode == "verification":
        limit = positive(training.get("short_run_max_timesteps"), "training.short_run_max_timesteps", integer=True)
        if timesteps is None:
            raise ConfigError("Verification training requires an explicit --timesteps short-run override.")
        positive(timesteps, "--timesteps", integer=True)
        if timesteps > limit or timesteps > budget:
            raise ConfigError("--timesteps exceeds the approved short-run limit or full budget.")
        budget = timesteps
    elif timesteps is not None:
        raise ConfigError("--timesteps is only allowed for an approved verification short run.")
    if budget % params["n_steps"]:
        raise ConfigError("Budget must be an exact multiple of n_steps; PPO must not silently overshoot.")
    if split not in ("validation", "final"):
        raise ConfigError("Evaluation split must be validation or final.")
    if split == "final" and (mode != "experiment" or evaluation.get("protocol_frozen") is not True or evaluation.get("final_authorized") is not True):
        raise ConfigError("Held-out final evaluation needs experiment mode, a frozen protocol and final_authorized=true.")
    return budget


def output_root(config, config_path):
    """Relative output roots are anchored at the repository containing configs/."""
    root = Path(config["output"]["root"])
    return root if root.is_absolute() else Path(config_path).resolve().parent.parent / root


def ppo_kwargs(config):
    """Translate explicitly selected policy class names without defaulting values."""
    import torch
    values = deepcopy(config["ppo"]["hyperparameters"])
    policy = deepcopy(config["ppo"]["policy_kwargs"])
    policy["activation_fn"] = torch.nn.Tanh
    policy["optimizer_class"] = torch.optim.Adam
    values["policy_kwargs"] = policy
    return values
