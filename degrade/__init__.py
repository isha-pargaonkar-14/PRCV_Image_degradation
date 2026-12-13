"""
Synthetic image degradations (blur, low light, haze, noise, JPEG) with severities 1..5 for the
motion-vs-degradation experiments. Parameters live in configs/degradations.yaml.

Usage:
    from degrade import degrade_sequence, DEGRADATIONS, condition_name, mode_suffix
    imgs, mask = degrade_sequence(images, "haze", 3, mode="all", seed=0, depths=depths)
"""
from degrade.pipeline import (DEGRADATIONS, MAX_SEVERITY, MODES, condition_mode, condition_name,
                              default_per_frame, degrade_sequence, load_config, mode_suffix, parse_condition,
                              parse_mode_suffix, patch_box, severity_params)

__all__ = ["DEGRADATIONS", "MAX_SEVERITY", "MODES", "condition_mode", "condition_name", "default_per_frame",
           "degrade_sequence", "load_config", "mode_suffix", "parse_condition", "parse_mode_suffix", "patch_box",
           "severity_params"]
