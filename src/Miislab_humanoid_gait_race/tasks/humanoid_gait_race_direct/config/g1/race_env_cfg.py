# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from .env_cfg import HumanoidGaitRaceEnvCfg, HumanoidGaitRaceSceneCfg
from .loop_course import LoopCourseCfg
from .loop_terrain import LoopTerrainGeneratorCfg
from .loop_track import LoopTrackCfg
from .race_course import RaceCourseCfg
from .race_terrain import RaceTerrainGeneratorCfg
from .race_track import RaceTrackCfg


@configclass
class HumanoidGaitRaceTrackSceneCfg(HumanoidGaitRaceSceneCfg):
    """Race course with obstacles, guard rails between the lanes, a start arch and a finish gantry."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=RaceTerrainGeneratorCfg(),
        use_terrain_origins=False,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        # no visual material: the terrain mesh carries its own colors (track, obstacles, grass)
        visual_material=None,
        debug_vis=False,
    )
    race_track = AssetBaseCfg(prim_path="/World/RaceTrack", spawn=RaceTrackCfg())


@configclass
class HumanoidGaitRaceTrackEnvCfg(HumanoidGaitRaceEnvCfg):
    """Race of G1 walking policies: every robot runs down its own lane, the first across the finish line wins."""

    # race time limit: the race ends when every robot has finished or after this time [s]
    episode_length_s = 60.0

    scene: HumanoidGaitRaceTrackSceneCfg = HumanoidGaitRaceTrackSceneCfg(
        num_envs=2, env_spacing=2.5, replicate_physics=True
    )

    # course geometry and obstacles, shared with the terrain and the decorations
    course: RaceCourseCfg = RaceCourseCfg()

    # commands: run forward along the lane (+x) at this speed, stand still after the finish
    race_lin_vel_x = 1.0  # [m/s]
    # heading: face straight down the track (+x), with a firmer yaw-rate command than in training
    heading_control_stiffness = 1.0
    # a robot whose heading is off by more than this gets no forward command and turns in place [rad]
    turn_in_place_angle = math.pi / 2
    is_play = True

    # start: robots stand this far behind the start line, facing down the track [m]
    start_offset = 0.5
    reset_pose_range = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}

    # rules: a robot that falls races on and may get up; with out_on_fall, a robot whose torso touches anything is
    # out of the race instead, and lies where it fell
    out_on_fall = False
    # height-scan rays this close to a fence line hit a rail, which is 0.25 m thick, and see the ground instead [m]
    rail_scan_band = 0.2
    # a torso contact within this distance of a fence line [m], with the body tilted less than this [rad], is a robot
    # walking into a rail, not a fall: it races on
    rail_contact_distance = 0.5
    rail_contact_max_tilt = math.pi / 4
    terrain_curriculum = False

    # name labels floating above the robots, facing the camera
    show_labels = True

    # follow camera: looks at the middle of the robots still racing, from the side of the track, down at this
    # angle [deg], far enough away to frame the whole track width and every robot still racing, with this margin [m]
    camera_follow = True
    # direction the camera looks along, around z [deg]: 90 from the side (standing at -y), 0 from behind the start
    camera_azimuth_deg = 90.0
    camera_pitch_deg = 50.0
    camera_margin = 1.5
    camera_min_distance = 6.0
    # robots more than this far behind the leader are left out of the picture [m]
    camera_max_spread = 15.0
    camera_smoothing_time = 0.5  # [s]
    # field of view of the visualizer camera: Kit's default perspective camera, in a 16:9 viewport
    camera_fov_h_deg = 60.0
    camera_aspect = 16.0 / 9.0
    label_height = 0.9  # above the robot's root [m]
    label_pixel = 0.05  # size of one letter pixel [m], smaller for long names
    label_max_width_ratio = 0.8  # widest label, relative to the lane width
    # bold glowing letters on a white plate, readable against the red-brown track
    label_color = (1.0, 0.0, 0.0)
    label_plate_color: tuple[float, float, float] | None = (1.0, 1.0, 1.0)

    # start the next race as soon as one ends; off, the robots stay where they are until the env is reset
    auto_restart = True

    def __post_init__(self) -> None:
        """Look down the track from behind the start arch, and keep the height scan below the decorations."""
        super().__post_init__()
        # the scan value is ``torso height - hit height - 0.5`` whatever the ray start, so it matches training;
        # starting the rays 1 m above the torso keeps the arch and the gantry out of the scan
        self.scene.height_scanner.offset.pos = (0.0, 0.0, 1.0)
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(-7.0, -9.0, 6.0), lookat=(6.0, 0.0, 0.0))
        # the collision buffers of training are sized for thousands of robots; a race needs a small part of them,
        # and leaves the GPU memory to other jobs
        for physics in (self.sim.physics.newton_mjwarp, self.sim.physics.default):
            physics.collision_cfg.max_triangle_pairs = 100_000

    def play_mode(self):
        """Keep the race setup; only apply the generic play defaults."""
        DirectRLEnvCfg.play_mode(self)


@configclass
class HumanoidGaitRaceTrackMidtermEnvCfg(HumanoidGaitRaceTrackEnvCfg):
    """Midterm race: the same course as the final race, without obstacles, a straight sprint on flat ground."""

    course: RaceCourseCfg = RaceCourseCfg(obstacles=())


@configclass
class HumanoidGaitRaceTrackMidtermPlusEnvCfg(HumanoidGaitRaceTrackEnvCfg):
    """Midterm-plus race: the same course, rough ground from start to finish, no stairs.

    The ground is rougher than in the final race: bumps of 2 to 20 cm instead of 2 to 10 cm, on every metre between
    the flat start and the flat finish.
    """

    course: RaceCourseCfg = RaceCourseCfg(obstacles=("rough",), rough_fill=True, rough_noise_range=(0.02, 0.20))


@configclass
class HumanoidGaitLoopRaceSceneCfg(HumanoidGaitRaceSceneCfg):
    """Loop course: track, obstacles and grass as the terrain; sand, mud and the start gantry as decorations."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=LoopTerrainGeneratorCfg(),
        use_terrain_origins=False,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=None,
        debug_vis=False,
    )
    race_track = AssetBaseCfg(prim_path="/World/RaceTrack", spawn=LoopTrackCfg())


@configclass
class HumanoidGaitLoopRaceEnvCfg(HumanoidGaitRaceTrackEnvCfg):
    """Final race: laps of a closed loop with hairpins over sand, a muddy S chicane and obstacles on the straights.

    All robots share the track and run through each other. The yaw-rate command steers every robot along the track
    center line, so the bends test how well a policy follows yaw-rate commands while walking.
    """

    # race time limit of every loop course [s]; robots not back at the line by then are ranked by distance
    episode_length_s = 200.0

    scene: HumanoidGaitLoopRaceSceneCfg = HumanoidGaitLoopRaceSceneCfg(
        num_envs=2, env_spacing=2.5, replicate_physics=True
    )
    course: LoopCourseCfg = LoopCourseCfg()

    # steering along the center line: toward the point this far ahead on it [m], plus the yaw rate of the bend
    lookahead = 1.5
    # a robot that turned away keeps walking while it turns back, which policies do better than turning in place;
    # only one facing fully backwards (the error is unwrapped, so after more than a half turn) stops to turn
    turn_in_place_angle = math.pi
    # except next to a guard rail [m], facing more than this away [rad]: walking on would push it into the rail
    rail_turn_distance = 0.8
    rail_turn_angle = math.pi / 3
    curvature_feed_forward = True
    # forward command in the sharp bends [m/s], None for the same speed everywhere: from corner_preview before a
    # center line curvature of corner_curvature [1/m] or more, to its end
    corner_speed: float | None = None
    corner_curvature = 0.3
    corner_preview = 1.5
    # forward command in the pillar forest [m/s], None for no slowdown: from pillar_preview [m] before it to its end;
    # the yaw-rate command still follows the center line, the policy has to walk around the pillars itself
    pillar_speed: float | None = 0.5
    pillar_preview = 1.5
    # a robot moves less than this along the track between two steps [m]
    progress_window = 3.0

    # follow camera: from the side, higher up, framing the leading robots
    camera_pitch_deg = 55.0
    camera_min_distance = 8.0
    label_max_width = 2.0  # [m]

    def __post_init__(self) -> None:
        super().__post_init__()
        # overview of the whole loop from the south
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(18.0, -28.0, 30.0), lookat=(18.0, 6.0, 0.0))


def _overview(course: LoopCourseCfg) -> VisualizerCfg:
    """Camera over the whole loop, from the south."""
    x_min, x_max, y_min, y_max = course.bounds()
    cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2
    size = max(x_max - x_min, y_max - y_min)
    return VisualizerCfg(eye=(cx, y_min - 0.5 * size, 0.8 * size), lookat=(cx, cy, 0.0))


# race loops: obstacles longer than on the test course and on most straights, about half of the lap
_LONG_OBSTACLES = {
    "flat_margin": 1.5,
    "rough_length": 5.5,
    "wave_count": 4,
    "box_count": 12,
    "stair_count": 5,
    "slope_length": 2.0,
}


@configclass
class HumanoidGaitLoopRaceV1EnvCfg(HumanoidGaitLoopRaceEnvCfg):
    """Final race V1 (easy): a five-sided loop with a right-angle corner, obstacles on every straight."""

    course: LoopCourseCfg = LoopCourseCfg(
        corners=((0.0, 0.0, 4.0), (46.0, 0.0, 2.0), (46.0, 16.0, 5.0), (20.0, 26.0, 5.0), (-6.0, 14.0, 4.0)),
        straight_obstacles=(
            ("bottom", ("slope", "wave", "pillars", "rough")),
            ("edge_1", ("rough",)),
            ("edge_2", ("stairs_up", "boxes", "wave")),
            ("edge_3", ("rough", "wave", "boxes")),
            ("edge_4", ("boxes",)),
        ),
        sand_segments=("bend_2",),
        mud_segments=("bend_4",),
        difficulty=0.4,
        seed=1,
        sand_friction=0.45,
        **_LONG_OBSTACLES,
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.sim.default_visualizer_cfg = _overview(self.course)


@configclass
class HumanoidGaitLoopRaceV2EnvCfg(HumanoidGaitLoopRaceEnvCfg):
    """Final race V2 (medium): a right-angle corner, tight bends and an S bend turning right through mud, higher
    obstacles, four rows of pillars, two lift slabs, slipperier sand and mud."""

    course: LoopCourseCfg = LoopCourseCfg(
        corners=(
            (0.0, 0.0, 3.5),
            (42.0, 0.0, 2.0),
            (42.0, 20.0, 3.5),
            (28.0, 26.0, 3.0),
            (22.0, 16.0, 3.0),
            (10.0, 24.0, 3.5),
            (-6.0, 14.0, 3.5),
        ),
        straight_obstacles=(
            ("bottom", ("slope", "wave", "pillars", "rough")),
            ("edge_1", ("lift", "boxes")),
            ("edge_2", ("rough",)),
            ("edge_4", ("boxes",)),
            ("edge_5", ("rough", "stairs_up")),
            ("edge_6", ("stairs_up",)),
        ),
        sand_segments=("bend_2",),
        mud_segments=("bend_3", "bend_4"),
        difficulty=0.6,
        seed=2,
        rough_noise_range=(0.02, 0.18),
        stair_height_range=(0.05, 0.25),
        box_height_range=(0.05, 0.35),
        slope_range=(0.0, 0.45),
        wave_amplitude_range=(0.04, 0.3),
        pillar_rows=(2, 1, 2, 1),
        pillar_gap=0.9,
        lift_amplitude=0.15,
        lift_count=2,
        sand_friction=0.4,
        sand_solref=(0.05, 1.0),
        mud_friction=0.25,
        **_LONG_OBSTACLES,
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.sim.default_visualizer_cfg = _overview(self.course)


@configclass
class HumanoidGaitLoopRaceV3EnvCfg(HumanoidGaitLoopRaceEnvCfg):
    """Final race V3 (hard): a long loop of tight bends, three of them to the right, the hardest obstacles, five rows
    of pillars, three lift slabs moving twice as far as in V2, sand and mud over two bends each. Not every policy is
    expected to finish: the distance counts."""

    episode_length_s = 250.0

    course: LoopCourseCfg = LoopCourseCfg(
        corners=(
            (0.0, 0.0, 3.0),
            (36.0, 0.0, 3.0),
            (36.0, 10.0, 3.0),
            (22.0, 10.0, 2.5),
            (22.0, 18.0, 3.0),
            (44.0, 18.0, 3.0),
            (44.0, 30.0, 3.0),
            (10.0, 30.0, 3.0),
            (14.0, 20.0, 3.0),
            (-6.0, 14.0, 3.0),
        ),
        straight_obstacles=(
            ("bottom", ("slope", "wave", "pillars")),
            ("edge_2", ("boxes",)),
            ("edge_4", ("rough", "boxes")),
            ("edge_6", ("stairs_up", "lift", "wave")),
            ("edge_8", ("boxes", "rough")),
            ("edge_9", ("rough",)),
        ),
        sand_segments=("bend_5", "bend_6"),
        mud_segments=("bend_7", "bend_8"),
        difficulty=1.0,
        seed=3,
        rough_noise_range=(0.02, 0.22),
        stair_height_range=(0.05, 0.28),
        box_height_range=(0.05, 0.4),
        slope_range=(0.0, 0.5),
        wave_amplitude_range=(0.04, 0.35),
        pillar_rows=(2, 1, 2, 1, 2),
        pillar_gap=0.8,
        lift_amplitude=0.3,
        lift_count=3,
        sand_friction=0.35,
        sand_solref=(0.05, 1.0),
        mud_friction=0.2,
        mud_solref=(0.05, 1.0),
        **_LONG_OBSTACLES,
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.sim.default_visualizer_cfg = _overview(self.course)
