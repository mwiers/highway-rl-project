"""Run the frozen report protocol; completed 100k models are reused on restart."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

from highway_rl.config import REWARDS, load_config, seed_value, timestamp
from highway_rl.fine_tune import fine_tune_model, write_json as _write_json


def write_json(path, value):
    """Allow brief Windows/OneDrive file locks during atomic status replacement."""
    for attempt in range(40):
        try:
            return _write_json(path, value)
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.25)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ExistingWorker:
    """Observe an existing Windows worker without restarting its training."""

    @classmethod
    def attach(cls, pid, started_utc):
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            error = ctypes.get_last_error()
            if error == 5:
                raise PermissionError("Cannot inspect the existing study worker")
            return None
        creation, exited, system, user = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, ctypes.byref(creation), ctypes.byref(exited), ctypes.byref(system), ctypes.byref(user)):
            kernel.CloseHandle(handle)
            raise OSError("Cannot read worker creation time")
        created = (((creation.dwHighDateTime << 32) | creation.dwLowDateTime) - 116444736000000000) / 10000000
        expected = datetime.strptime(started_utc, "%Y%m%dT%H%M%S%fZ").replace(tzinfo=timezone.utc).timestamp()
        if abs(created - expected) > 15:
            kernel.CloseHandle(handle)
            return None  # The PID was reused by an unrelated process.
        value = cls()
        value.kernel, value.handle, value.pid, value.exit_code = kernel, handle, pid, None
        return value if value.poll() is None else None

    def poll(self):
        import ctypes
        from ctypes import wintypes
        if self.exit_code is not None:
            return self.exit_code
        code = wintypes.DWORD()
        if not self.kernel.GetExitCodeProcess(self.handle, ctypes.byref(code)):
            raise OSError("Cannot inspect study worker exit status")
        if code.value == 259:  # STILL_ACTIVE
            return None
        self.exit_code = int(code.value)
        self.kernel.CloseHandle(self.handle)
        return self.exit_code


@contextmanager
def exclusive_lock(path):
    """Windows releases the lock if a process exits, including after a crash."""
    import msvcrt
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a+b")
    if stream.tell() == 0:
        stream.write(b"0")
        stream.flush()
    stream.seek(0)
    try:
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        stream.close()
        raise RuntimeError(f"Another process holds {path}")
    try:
        yield
    finally:
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        stream.close()


def completed_model(root, config, reward, seed):
    expected = deepcopy(config)
    expected["training"]["seed"] = seed
    for path in sorted((root / "models").glob(f"{reward}_seed{seed}_*.zip"), reverse=True):
        sidecar = path.with_suffix(".json")
        if not sidecar.exists():
            continue
        meta = json.loads(sidecar.read_text())
        if meta["config"] != expected or meta["actual_steps"] != config["training"]["steps"]:
            continue
        assert meta["gradient_updates"] == meta["actual_steps"] - config["pretrained"]["learning_starts"]
        assert meta["initial_replay_size"] == meta["initial_optimizer_states"] == 0
        assert meta["source"]["sha256"] == config["pretrained"]["sha256"]
        assert digest(path) == meta["model_sha256"]
        assert digest(meta["replay_buffer"]) == meta["replay_buffer_sha256"]
        assert set(meta["intermediate_checkpoints"]) == set(map(str, config["training"]["checkpoint_steps"]))
        for step, filename in meta["intermediate_checkpoints"].items():
            checkpoint = Path(filename)
            snapshot = json.loads(checkpoint.with_suffix(".json").read_text())
            assert snapshot["actual_steps"] == int(step)
            assert snapshot["gradient_updates"] == int(step) - config["pretrained"]["learning_starts"]
            assert digest(checkpoint) == snapshot["model_sha256"]
        return path
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/06_pretrained_finetuning_100k/configs/report.yaml"))
    parser.add_argument("--task", choices=REWARDS)
    parser.add_argument("--seed", type=seed_value, default=0)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[3]
    os.chdir(project)
    config = load_config(args.config)
    root = Path(config["output_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.task:
        with exclusive_lock(root / "provenance" / "locks" / f"{args.task}_seed{args.seed}.lock"):
            fine_tune_model(config, args.task, seed=args.seed)
        return
    with exclusive_lock(root / "provenance" / "study.lock"):
        provenance = root / "provenance"
        provenance.mkdir(exist_ok=True)
        protocol_path, state_path = root / "protocol.json", root / "study.json"
        sources = ["src/highway_rl/" + name + ".py" for name in (
            "fine_tune", "pretrained", "environment", "rewards", "safety", "config", "evaluate", "plots")]
        sources += ["experiments/06_pretrained_finetuning_100k/scripts/run_report_study.py", "experiments/06_pretrained_finetuning_100k/configs/report.yaml", "pyproject.toml", "requirements.txt"]
        source_hashes = {path: digest(project / path) for path in sources}
        if protocol_path.exists():
            protocol = json.loads(protocol_path.read_text())
            if protocol["config"] != config or protocol["source_hashes"] != source_hashes:
                raise ValueError("The frozen report configuration or training code changed; use a separate study directory")
        else:
            protocol = dict(frozen_utc=timestamp(), config=config, source_hashes=source_hashes,
                            python=platform.python_version(), platform=platform.platform(),
                            logical_cpu_count=os.cpu_count(), source_checkpoint_sha256=digest(config["pretrained"]["checkpoint"]),
                            versions={name: version(name) for name in (
                                "stable-baselines3", "highway-env", "torch", "gymnasium", "numpy", "pandas")},
                            primary_comparison="All final 100000-step models on reserved test seeds; no checkpoint selection",
                            restart_policy="Reuse complete verified models; restart interrupted arms from the pinned source",
                            checkpoint_capture="Post-SB3-update observer; same learning tensors as standard DQN in the verification test")
            assert protocol["source_checkpoint_sha256"] == config["pretrained"]["sha256"]
            write_json(protocol_path, protocol)
            (provenance / "config.yaml").write_bytes(args.config.read_bytes())
            with ZipFile(provenance / "training_source.zip", "w", ZIP_DEFLATED) as archive:
                for source in sources:
                    archive.write(project / source, source)
        frozen_config = provenance / "config.yaml"
        control_path = root / "worker_control.json"
        if not control_path.exists():
            write_json(control_path, dict(workers=1, reason="Original project default: sequential training"))
        state = json.loads(state_path.read_text()) if state_path.exists() else dict(
            started_utc=timestamp(), runs={}, worker_history=[], protocol=str(protocol_path))
        pending, active = [], {}
        for seed in config["study"]["training_seeds"]:
            for reward in REWARDS:
                key = f"{reward}_seed{seed}"
                path = completed_model(root, config, reward, seed)
                if path:
                    state["runs"][key] = dict(stage="complete", model=str(path))
                else:
                    previous = state["runs"].get(key, {})
                    existing = (ExistingWorker.attach(previous["pid"], previous["started_utc"])
                                if previous.get("stage") == "training" else None)
                    if existing:
                        active[key] = dict(process=existing, log=None, reward=reward, seed=seed)
                        previous["adopted_utc"] = timestamp()
                        print(f"ADOPT {key}: existing PID {existing.pid}; uninterrupted training retained", flush=True)
                    else:
                        pending.append((key, reward, seed))
        logs = root / "console"
        logs.mkdir(exist_ok=True)
        failures, last_workers = [], None
        last_print = 0.0
        child_environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                                 OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        while pending or active:
            control = json.loads(control_path.read_text())
            workers = int(control["workers"])
            if not 1 <= workers <= 9:
                raise ValueError("Use one to nine independent worker processes")
            if workers != last_workers:
                state["worker_history"].append(dict(utc=timestamp(), **control))
                last_workers = workers
            for key, job in list(active.items()):
                code = job["process"].poll()
                if code is None:
                    continue
                if job["log"] is not None:
                    job["log"].close()
                path = completed_model(root, config, job["reward"], job["seed"]) if code == 0 else None
                if path:
                    state["runs"][key] = dict(stage="complete", model=str(path), completed_utc=timestamp())
                    print(f"COMPLETE {key}: 100000 steps; saved {path.name}", flush=True)
                else:
                    failures.append(key)
                    state["runs"][key] = dict(stage="failed", exit_code=code, console=str(logs / f"{key}.log"))
                del active[key]
            while pending and len(active) < workers and not failures:
                if {path: digest(project / path) for path in sources} != protocol["source_hashes"]:
                    raise ValueError("Frozen training source changed during the study")
                key, reward, seed = pending.pop(0)
                stream = (logs / f"{key}.log").open("ab", buffering=0)
                stream.write(f"\nREPORT RUN {timestamp()}\n".encode())
                command = [sys.executable, "-u", str(Path(__file__).resolve()), "--config", str(frozen_config),
                           "--task", reward, "--seed", str(seed)]
                process = subprocess.Popen(command, cwd=project, env=child_environment, stdout=stream,
                                           stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
                active[key] = dict(process=process, log=stream, reward=reward, seed=seed)
                state["runs"][key] = dict(stage="training", pid=process.pid, started_utc=timestamp(),
                                         console=str(logs / f"{key}.log"))
                print(f"START {key}; workers={workers}", flush=True)
            state.update(stage="training" if not failures else "training_failure", updated_utc=timestamp())
            write_json(state_path, state)
            if time.monotonic() - last_print >= 45:
                statuses = []
                for key in active:
                    matches = sorted((root / "training").glob(f"{key}_*/status.json"))
                    if matches:
                        value = json.loads(matches[-1].read_text())
                        statuses.append(f"{key}: {value['steps']}/100000")
                    else:
                        statuses.append(f"{key}: initializing")
                done = sum(run["stage"] == "complete" for run in state["runs"].values())
                print(f"PROGRESS {done}/9 complete; " + "; ".join(statuses), flush=True)
                last_print = time.monotonic()
            if failures and not active:
                raise RuntimeError(f"Training failed for {failures}; inspect console logs and resume after fixing the cause")
            if pending or active:
                time.sleep(5)
        state.update(stage="evaluating", training_complete_utc=timestamp(), primary_budget_frozen=True)
        write_json(state_path, state)
        print("ALL TRAINING COMPLETE. Starting development convergence and final held-out evaluations.", flush=True)
        subprocess.run([sys.executable, "-u", "experiments/06_pretrained_finetuning_100k/scripts/review_report_study.py", "--config", str(frozen_config)],
                       cwd=project, check=True, creationflags=subprocess.CREATE_NO_WINDOW)


if __name__ == "__main__":
    main()
