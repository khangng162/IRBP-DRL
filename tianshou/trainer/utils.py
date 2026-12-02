import time
from typing import Any, Callable, Dict, Optional, Union

import numpy as np

from tianshou.data import Collector
from tianshou.policy import BasePolicy
from tianshou.utils import BaseLogger


def test_episode(
    policy: BasePolicy,
    collector: Collector,
    test_fn: Optional[Callable[[int, Optional[int]], None]],
    epoch: int,
    n_episode: int,
    logger: Optional[BaseLogger] = None,
    global_step: Optional[int] = None,
    reward_metric: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> Dict[str, Any]:
    """A simple wrapper of testing policy in collector."""
    collector.reset_env()
    collector.reset_buffer()
    policy.eval()
    if test_fn:
        test_fn(epoch, global_step)
    result = collector.collect(n_episode=n_episode)
    collector._last_test_result = result
    if reward_metric:
        rew = reward_metric(result["rews"])
        result.update(rews=rew, rew=rew.mean(), rew_std=rew.std())
    if logger and global_step is not None:
        logger.log_test_data(result, global_step)
    return result


def gather_info(
    start_time: float,
    train_collector: Optional[Collector],
    test_collector: Optional[Collector],
    best_reward: float,
    best_reward_std: float,
) -> Dict[str, Union[float, str]]:
    """A simple wrapper of gathering information from collectors.

    :return: A dictionary with the following keys:

        * ``duration`` the total elapsed time;
        * ``train_step`` the total collected step of training collector;
        * ``train_episode`` the total collected episode of training collector;
        * ``train_time/collector`` the time for collecting transitions in the \
            training collector;
        * ``train_time/model`` the time for training models;
        * ``train_speed`` the speed of training (env_step per second);
        * ``test_step`` the total collected step of test collector;
        * ``test_episode`` the total collected episode of test collector;
        * ``test_time`` the time for testing;
        * ``test_speed`` the speed of testing (env_step per second);
        * ``best_reward`` the best reward over the test results;
        * ``best_result`` best reward ± std string;
        * ``average_reward`` the mean reward over all test episodes;
        * ``average_space_utilization`` mean space utilization ratio;
        * ``best_space_utilization`` best space utilization ratio;
        * ``space_utilization_std`` std of space utilization;
        * ``average_packed_items`` mean number of packed items;
        * ``best_packed_items`` best number of packed items;
        * ``average_gap_ratio`` mean gap ratio (if available);
        * ``best_gap_ratio`` best (min) gap ratio (if available);
        * ``average_max_height`` mean max height (if available);
        * ``average_avg_height`` mean average height (if available);
        * ``average_decision_time`` mean inference time per step (seconds);
        * ``fastest_decision_time`` fastest inference time per step (seconds).
    """
    duration = max(0, time.time() - start_time)
    model_time = duration

    # ── 1. Compute all timing ───────────────────────────────────────────────
    if test_collector is not None:
        model_time = max(0, duration - test_collector.collect_time)
        test_speed = test_collector.collect_step / max(test_collector.collect_time, 1e-9)

    train_speed = None
    if train_collector is not None:
        train_model_time = max(0, model_time - train_collector.collect_time)
        if test_collector is not None:
            train_speed = train_collector.collect_step / max(
                duration - test_collector.collect_time, 1e-9
            )
        else:
            train_speed = train_collector.collect_step / max(duration, 1e-9)

    # ── 2. Build ordered result dict ────────────────────────────────────────
    result: Dict[str, Union[float, str]] = {}

    # --- General timing ---
    result["duration"] = f"{duration:.2f}s"

    # --- Train info ---
    if train_collector is not None:
        result["train_step"] = train_collector.collect_step
        result["train_episode"] = train_collector.collect_episode
        result["train_time/collector"] = f"{train_collector.collect_time:.2f}s"
        result["train_time/model"] = f"{train_model_time:.2f}s"
        result["train_speed"] = f"{train_speed:.2f} step/s"
    else:
        result["train_time/model"] = f"{model_time:.2f}s"

    # --- Test info ---
    if test_collector is not None:
        result["test_step"] = test_collector.collect_step
        result["test_episode"] = test_collector.collect_episode
        result["test_time"] = f"{test_collector.collect_time:.2f}s"
        result["test_speed"] = f"{test_speed:.2f} step/s"

        # --- Reward ---
        result["best_reward"] = best_reward
        result["best_result"] = f"{best_reward:.2f} \u00b1 {best_reward_std:.2f}"

        # --- Custom packing metrics from PackCollector ---
        if hasattr(test_collector, '_last_test_result'):
            res = test_collector._last_test_result

            if "rew" in res:
                result["average_reward"] = float(f"{res['rew']:.6f}")

            if "ratio" in res and res["ratio"] > 0:
                result["average_space_utilization"] = float(f"{res['ratio']:.6f}")
                result["best_space_utilization"] = float(f"{np.max(res['ratios']):.6f}")
                result["space_utilization_std"] = float(f"{res['ratio_std']:.6f}")
                result["average_packed_items"] = float(f"{res['num']:.6f}")
                result["best_packed_items"] = float(f"{np.max(res['nums']):.6f}")

                if 'gap' in res and len(res['gaps']) > 0 and np.any(res['gaps']):
                    result['average_gap_ratio'] = float(f"{res['gap']:.6f}")
                    result['best_gap_ratio'] = float(f"{np.min(res['gaps']):.6f}")

                if 'max_height' in res and len(res['max_heights']) > 0 and np.any(res['max_heights']):
                    result['average_max_height'] = float(f"{res['max_height']:.6f}")

                if 'avg_height' in res and len(res['avg_heights']) > 0 and np.any(res['avg_heights']):
                    result['average_avg_height'] = float(f"{res['avg_height']:.6f}")

                if 'avg_decision_time' in res:
                    result['average_decision_time(s)'] = float(f"{res['avg_decision_time']:.6f}")
                    result['fastest_decision_time(s)'] = float(f"{res['fastest_decision_time']:.6f}")
                else:
                    time_per_step = test_collector.collect_time / res["n/st"] if res.get("n/st", 0) > 0 else 0.0
                    result['average_decision_time(s)'] = float(f"{time_per_step:.6f}")

                if 'avg_step_time' in res:
                    result['average_step_time(s)'] = float(f"{res['avg_step_time']:.6f}")
                    result['fastest_step_time(s)'] = float(f"{res['fastest_step_time']:.6f}")

    return result
