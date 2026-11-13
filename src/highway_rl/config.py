"""Shared configuration validation. No environment construction or execution."""

from copy import deepcopy
from pathlib import Path
from math import isfinite

import yaml

TREATMENTS = ("M0", "M1", "M2")
CONFIG_VERSION = 3
METHOD_ID = "bounded_linear_ttc_thw_v1"
METRIC_VERSION = "footprint_exposure_v1"
PPO_FIELDS = {
    "learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda",
    "clip_range", "clip_range_vf", "normalize_advantage", "ent_coef", "vf_coef",
    "max_grad_norm", "use_sde", "sde_sample_freq", "target_kl", "stats_window_size",
    "rollout_buffer_class", "rollout_buffer_kwargs", "tensorboard_log", "verbose",
}
POLICY_FIELDS = {"net_arch", "activation_fn", "optimizer_class", "optimizer_kwargs", "ortho_init",
                 "features_extractor_class", "features_extractor_kwargs", "share_features_extractor",
                 "normalize_images", "log_std_init", "full_std", "use_expln", "squash_output"}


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
    """Validate fixed scientific controls without granting execution permission."""
    for key in ("config_version", "environment", "ppo", "training", "evaluation", "reward", "output", "execution"):
        if key not in config:
            raise ConfigError(f"Missing required field: {key}")
        if key != "config_version" and not isinstance(config[key], dict):
            raise ConfigError(f"{key} must be a configuration mapping.")
    if config["config_version"] != CONFIG_VERSION:
        raise ConfigError("Unsupported config_version; expected 3 (footprint/exposure schema).")
    if config.get("method_id") != METHOD_ID or config.get("metric_version") != METRIC_VERSION:
        raise ConfigError("Missing/unsupported method_id or metric_version.")
    if not config.get("source_specification"):
        raise ConfigError("source_specification must identify the Prompter's method specification.")
    references = config.get("references")
    if not isinstance(references, dict) or any(not str(references.get(f"R{i}", "")).startswith("https://") for i in range(1, 7)):
        raise ConfigError("references must include source URLs R1 through R6.")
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
    """Validate the selected metric conventions independently of execution permission."""
    geometry = config["reward"].get("geometry", {})
    if geometry.get("approved") is not True or geometry.get("convention") != "occupied_lane_projected_rectangles_v1":
        raise ConfigError("reward.geometry requires approval of the documented physical gap/lane convention.")
    for name in ("ttc_threshold_s", "thw_threshold_s"):
        positive(config["evaluation"].get(name), f"evaluation.{name}")
    if geometry.get("overlap_ttc_policy") != "zero_margin":
        raise ConfigError("geometry.overlap_ttc_policy must implement the Prompter's zero_margin decision.")
    evaluation = config["evaluation"]
    if (evaluation.get("ttc_denominator") != "eligible_leader_geometry_including_not_closing"
            or evaluation.get("thw_denominator") != "eligible_leader_geometry_positive_ego_speed"):
        raise ConfigError("Exposure denominators must match the selected leader/geometry convention.")
    if evaluation.get("threshold_references") != {"ttc": "R2", "thw": "R3"}:
        raise ConfigError("Evaluation threshold_references must identify R2 (TTC) and R3 (THW).")


def validate_treatment(config, treatment):
    """Validate native M0 or the selected bounded-linear M1/M2 reward terms."""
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
        if term["shape"] != "bounded_linear" or term["reference"] not in config.get("references", {}):
            raise ConfigError(f"reward.{name} needs the implemented bounded_linear shape and a defined reference.")
        if term["penalty_weight"] > 1:
            raise ConfigError(f"reward.{name}.penalty_weight must be <= 1.")
    if reward.get("final_floor") != 0:
        raise ConfigError("M1/M2 final_floor must be zero; M0 is never clipped.")


def validate_completeness(config, treatment):
    """Check the complete scientific configuration without granting execution."""
    validate_structure(config)
    validate_treatment(config, treatment)
    validate_measurement(config)
    training, evaluation, ppo = (config[k] for k in ("training", "evaluation", "ppo"))
    for label, block in (("training", training), ("evaluation", evaluation), ("ppo", ppo)):
        if block.get("approved") is not True:
            raise ConfigError(f"{label}.approved must be true after Prompter approval.")
    seeds = seed_list(training.get("training_seeds"), "training.training_seeds")
    validation = seed_list(evaluation.get("validation_scenario_seeds"), "evaluation.validation_scenario_seeds")
    final = seed_list(evaluation.get("final_scenario_seeds"), "evaluation.final_scenario_seeds")
    if set(seeds) & (set(validation) | set(final)) or set(validation) & set(final):
        raise ConfigError("Training, validation and final scenario seeds must be disjoint.")
    for name, scenarios in (("validation_episodes", validation), ("final_episodes", final)):
        positive(evaluation.get(name), f"evaluation.{name}", integer=True)
        if evaluation.get(name) != len(scenarios):
            raise ConfigError(f"evaluation.{name} must equal its scenario seed list length.")
    positive(evaluation.get("eval_frequency"), "evaluation.eval_frequency", integer=True)
    if training.get("checkpoint_frequency") is not None:
        positive(training["checkpoint_frequency"], "training.checkpoint_frequency", integer=True, zero=True)
    if ppo.get("n_envs") != 1 or type(ppo.get("n_envs")) is not int:
        raise ConfigError("Only explicitly approved ppo.n_envs=1 is supported.")
    if ppo.get("device") not in ("cpu", "cuda", "auto"):
        raise ConfigError("Select an explicit ppo.device: cpu, cuda or auto.")
    from importlib.metadata import version
    if ppo.get("library_version") != version("stable-baselines3"):
        raise ConfigError("ppo.library_version differs from the installed SB3 version.")
    params = ppo.get("hyperparameters")
    if not isinstance(params, dict) or set(params) != PPO_FIELDS:
        raise ConfigError(f"ppo.hyperparameters must explicitly contain {sorted(PPO_FIELDS)}.")
    for name in ("n_steps", "batch_size", "n_epochs", "stats_window_size"):
        positive(params.get(name), f"ppo.hyperparameters.{name}", integer=True)
    for name in ("learning_rate", "clip_range", "max_grad_norm"):
        positive(params.get(name), f"ppo.hyperparameters.{name}")
    if params["clip_range"] >= 1:
        raise ConfigError("PPO clip_range must be < 1.")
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
    if (not isinstance(policy, dict) or set(policy) != POLICY_FIELDS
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
    for name in ("rollout_buffer_class", "rollout_buffer_kwargs", "tensorboard_log"):
        if params[name] is not None:
            raise ConfigError(f"Unselected PPO customization: {name} must remain null.")
    positive(params["verbose"], "PPO verbose", integer=True, zero=True)
    if params["verbose"] > 2:
        raise ConfigError("PPO verbose must be 0, 1 or 2.")
    if (policy["features_extractor_class"] != "FlattenExtractor" or policy["features_extractor_kwargs"] != {}
            or policy["share_features_extractor"] is not True or policy["normalize_images"] is not True
            or policy["log_std_init"] != 0 or policy["full_std"] is not True
            or policy["use_expln"] is not False or policy["squash_output"] is not False):
        raise ConfigError("Unspecified policy settings must preserve the recorded native MLP defaults.")
    budget = positive(training.get("total_timesteps"), "training.total_timesteps", integer=True)
    if budget % params["n_steps"]:
        raise ConfigError("Budget must be an exact multiple of n_steps; PPO must not silently overshoot.")
    if evaluation["eval_frequency"] % params["n_steps"]:
        raise ConfigError("eval_frequency must align with complete PPO rollouts.")
    return budget


def validate_run(config, treatment, seed, *, purpose, split="validation", timesteps=None):
    """Gate actual execution before files, model loading or simulator construction."""
    require_authorized(config)
    budget = validate_completeness(config, treatment)
    training, evaluation = config["training"], config["evaluation"]
    positive(seed, "selected training seed", integer=True, zero=True)
    if seed not in training["training_seeds"]:
        raise ConfigError("The selected training seed is not in training.training_seeds.")
    mode = config["execution"].get("mode")
    if mode not in ("verification", "experiment"):
        raise ConfigError("execution.mode must be explicitly approved as verification or experiment.")
    if mode == "verification" and treatment not in config["execution"].get("verification_treatments", []):
        raise ConfigError(f"Treatment {treatment} is not authorized for verification checks.")
    if mode == "experiment":
        if config["execution"].get("integration_verified") is not True:
            raise ConfigError("Real integration verification must pass before experiment mode.")
        if evaluation.get("protocol_frozen") is not True:
            raise ConfigError("Freeze the scientific protocol before experiment execution.")
        if purpose == "train" and config["execution"].get("full_training_authorized") is not True:
            raise ConfigError("Full training requires explicit authorization after timing/budget review.")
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
    if budget % config["ppo"]["hyperparameters"]["n_steps"]:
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
    from stable_baselines3.common.torch_layers import FlattenExtractor
    policy["features_extractor_class"] = FlattenExtractor
    values["policy_kwargs"] = policy
    return values
