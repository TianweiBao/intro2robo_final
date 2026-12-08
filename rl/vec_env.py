"""Lightweight multiprocessing vectorized wrapper for PourEnv (supports headless EGL RGB rendering)."""
from __future__ import annotations

import multiprocessing as mp
import os
from typing import Any, Callable

import numpy as np


def _worker(remote, parent_remote, env_fn_kwargs: dict[str, Any], seed: int) -> None:
    parent_remote.close()
    os.environ.setdefault("MUJOCO_GL", "egl")
    # Prevent numpy/OMP thread oversubscription across worker processes
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    from pour_sim.env import PourEnv

    env = PourEnv(seed=seed, **env_fn_kwargs)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, reward, terminated, truncated, info = env.step(data)
                done = terminated or truncated
                final_info = dict(info)
                if done:
                    obs, _ = env.reset()
                remote.send((obs, reward, terminated, truncated, final_info))
            elif cmd == "reset":
                obs, info = env.reset(seed=data)
                remote.send((obs, info))
            elif cmd == "close":
                env.close()
                remote.close()
                break
            else:
                raise ValueError(f"Unknown command: {cmd}")
    except KeyboardInterrupt:
        env.close()


class SubprocPourVecEnv:
    """Synchronous step across N parallel PourEnv processes."""

    def __init__(self, num_envs: int, env_kwargs: dict[str, Any], base_seed: int = 0):
        self.num_envs = int(num_envs)
        ctx = mp.get_context("spawn")
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(self.num_envs)])
        self.processes = []
        for idx, (work_remote, remote) in enumerate(zip(self.work_remotes, self.remotes)):
            p = ctx.Process(
                target=_worker,
                args=(work_remote, remote, env_kwargs, base_seed + idx * 1009),
                daemon=True,
            )
            p.start()
            work_remote.close()
            self.processes.append(p)
        self._closed = False

    def reset(self, seeds: list[int | None] | None = None) -> tuple[dict[str, np.ndarray], list[dict]]:
        seeds = seeds or [None] * self.num_envs
        for remote, s in zip(self.remotes, seeds):
            remote.send(("reset", s))
        results = [remote.recv() for remote in self.remotes]
        obs_list, infos = zip(*results)
        return self._stack_obs(obs_list), list(infos)

    def step(self, actions: np.ndarray):
        for remote, act in zip(self.remotes, actions):
            remote.send(("step", act))
        results = [remote.recv() for remote in self.remotes]
        obs_list, rews, terms, truncs, infos = zip(*results)
        return (
            self._stack_obs(obs_list),
            np.asarray(rews, dtype=np.float32),
            np.asarray(terms, dtype=bool),
            np.asarray(truncs, dtype=bool),
            list(infos),
        )

    @staticmethod
    def _stack_obs(obs_list: tuple[dict[str, np.ndarray], ...]) -> dict[str, np.ndarray]:
        keys = obs_list[0].keys()
        return {k: np.stack([o[k] for o in obs_list], axis=0) for k in keys}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except Exception:
                pass
        for p in self.processes:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()
