# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import Miislab_humanoid_gait_race.tasks  # noqa: F401


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    expected = {
        "Miislab-Humanoid-Gait-Race-G1-Direct-v1": {
            "entry_point": "Miislab_humanoid_gait_race.tasks.humanoid_gait_race_direct.config.g1.env:HumanoidGaitRaceEnv",
            "env_cfg_entry_point": "Miislab_humanoid_gait_race.tasks.humanoid_gait_race_direct.config.g1.env_cfg:HumanoidGaitRaceEnvCfg",
            "default_agent": "skrl",
        },
        "Miislab-Humanoid-Gait-Rl-G1-Race-Final-Test": {
            "entry_point": "Miislab_humanoid_gait_race.tasks.humanoid_gait_race_direct.config.g1.race_loop_env:HumanoidGaitLoopRaceEnv",
            "env_cfg_entry_point": "Miislab_humanoid_gait_race.tasks.humanoid_gait_race_direct.config.g1.race_env_cfg:HumanoidGaitLoopRaceEnvCfg",
            "default_agent": "skrl",
        },
        "Miislab-Humanoid-Gait-Rl-G1-Race-Final-V1": {
            "entry_point": "Miislab_humanoid_gait_race.tasks.humanoid_gait_race_direct.config.g1.race_loop_env:HumanoidGaitLoopRaceEnv",
            "env_cfg_entry_point": "Miislab_humanoid_gait_race.tasks.humanoid_gait_race_direct.config.g1.race_env_cfg:HumanoidGaitLoopRaceV1EnvCfg",
            "default_agent": "skrl",
        },
        "Miislab-Humanoid-Gait-Rl-G1-Race-Final-V2": {
            "entry_point": "Miislab_humanoid_gait_race.tasks.humanoid_gait_race_direct.config.g1.race_loop_env:HumanoidGaitLoopRaceEnv",
            "env_cfg_entry_point": "Miislab_humanoid_gait_race.tasks.humanoid_gait_race_direct.config.g1.race_env_cfg:HumanoidGaitLoopRaceV2EnvCfg",
            "default_agent": "skrl",
        },
        "Miislab-Humanoid-Gait-Rl-G1-Race-Final-V3": {
            "entry_point": "Miislab_humanoid_gait_race.tasks.humanoid_gait_race_direct.config.g1.race_loop_env:HumanoidGaitLoopRaceEnv",
            "env_cfg_entry_point": "Miislab_humanoid_gait_race.tasks.humanoid_gait_race_direct.config.g1.race_env_cfg:HumanoidGaitLoopRaceV3EnvCfg",
            "default_agent": "skrl",
        },
        "Miislab-Humanoid-Gait-Rl-G1-Race-Final-Straight": {
            "entry_point": "Miislab_humanoid_gait_race.tasks.humanoid_gait_race_direct.config.g1.race_env:HumanoidGaitRaceTrackEnv",
            "env_cfg_entry_point": "Miislab_humanoid_gait_race.tasks.humanoid_gait_race_direct.config.g1.race_env_cfg:HumanoidGaitRaceTrackEnvCfg",
            "default_agent": "skrl",
        },
        "Miislab-Humanoid-Gait-Rl-G1-Race-Midterm": {
            "entry_point": "Miislab_humanoid_gait_race.tasks.humanoid_gait_race_direct.config.g1.race_env:HumanoidGaitRaceTrackEnv",
            "env_cfg_entry_point": "Miislab_humanoid_gait_race.tasks.humanoid_gait_race_direct.config.g1.race_env_cfg:HumanoidGaitRaceTrackMidtermEnvCfg",
            "default_agent": "skrl",
        },
        "Miislab-Humanoid-Gait-Rl-G1-Race-Midterm-Plus": {
            "entry_point": "Miislab_humanoid_gait_race.tasks.humanoid_gait_race_direct.config.g1.race_env:HumanoidGaitRaceTrackEnv",
            "env_cfg_entry_point": "Miislab_humanoid_gait_race.tasks.humanoid_gait_race_direct.config.g1.race_env_cfg:HumanoidGaitRaceTrackMidtermPlusEnvCfg",
            "default_agent": "skrl",
        },
    }

    for task_id, expected_values in expected.items():
        spec = gym.spec(task_id)
        assert spec.entry_point == expected_values["entry_point"]
        assert spec.kwargs["env_cfg_entry_point"] == expected_values["env_cfg_entry_point"]
        if "default_agent" in expected_values:
            assert spec.kwargs["default_agent"] == expected_values["default_agent"]


def test_loop_courses():
    """Every loop course closes, fits its obstacles and does not run into itself."""
    from Miislab_humanoid_gait_race.tasks.humanoid_gait_race_direct.config.g1 import race_env_cfg

    for cfg_class in (
        race_env_cfg.HumanoidGaitLoopRaceEnvCfg,
        race_env_cfg.HumanoidGaitLoopRaceV1EnvCfg,
        race_env_cfg.HumanoidGaitLoopRaceV2EnvCfg,
        race_env_cfg.HumanoidGaitLoopRaceV3EnvCfg,
    ):
        course = cfg_class().course
        course.center_line()
        course.obstacle_layout()
        course.check_clearance()
        names = {name for name, _, _ in course.segments()}
        assert set(course.sand_segments) <= names and set(course.mud_segments) <= names
