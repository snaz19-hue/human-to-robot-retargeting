"""Compatibility helpers for the installed robomimic version."""

import numpy as np
import torch


def enable_broadcast_observation_normalization() -> None:
    from robomimic.utils import obs_utils

    def normalize_obs(obs_dict, obs_normalization_stats):
        missing = set(obs_dict).difference(obs_normalization_stats)
        if missing:
            raise KeyError(f"Missing normalization statistics for: {sorted(missing)}")

        for key, obs in obs_dict.items():
            mean = obs_normalization_stats[key]["mean"]
            std = obs_normalization_stats[key]["std"]
            feature_shape = tuple(mean.shape[1:])
            if not feature_shape or tuple(obs.shape[-len(feature_shape) :]) != feature_shape:
                raise ValueError(
                    f"Observation {key!r} has shape {tuple(obs.shape)}; "
                    f"expected trailing shape {feature_shape}"
                )
            if obs.ndim == len(feature_shape):
                mean = mean.reshape(feature_shape)
                std = std.reshape(feature_shape)

            if isinstance(obs, torch.Tensor):
                mean = torch.as_tensor(mean, dtype=obs.dtype, device=obs.device)
                std = torch.as_tensor(std, dtype=obs.dtype, device=obs.device)
            else:
                mean = np.asarray(mean)
                std = np.asarray(std)
            obs_dict[key] = (obs - mean) / std

        return obs_dict

    obs_utils.normalize_obs = normalize_obs
