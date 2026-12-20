# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.spatial import cKDTree

from isaaclab.utils.math import wrap_to_pi

from .env import HumanoidGaitRaceEnv
from .loop_track import lift_cfg
from .race_env import HumanoidGaitRaceTrackEnv
from .race_labels import RaceLabels

if TYPE_CHECKING:
    from .race_env_cfg import HumanoidGaitLoopRaceEnvCfg


class HumanoidGaitLoopRaceEnv(HumanoidGaitRaceTrackEnv):
    """G1 robots racing laps of a closed loop with bends, sand, mud and obstacles; the first back at the line wins.

    All robots share one track and start side by side on the start line. Robots of different environments do not
    collide: they run through each other.

    Rules:

    * every robot gets the same forward-velocity command; its yaw-rate command steers it along the track center
      line: toward a point :attr:`~HumanoidGaitLoopRaceEnvCfg.lookahead` ahead on the center line, plus the
      center line's curvature times the forward command. A robot facing more than ``turn_in_place_angle`` away
      from that point, or more than ``rail_turn_angle`` next to a guard rail, turns in place,
    * progress is measured along the center line; a robot finishes when it has run ``laps`` laps,
    * a lift is a row of slabs of the track that rise and sink all race long, neighbors out of step, in step for
      every robot; the height scan sees each slab where it is,
    * a robot that falls is not reset and races on, as in the straight race (``out_on_fall`` puts it out instead),
    * a robot whose simulation blows up (NaN) is out of the race,
    * the race ends when every robot has finished or is out, or after ``episode_length_s``. Finishers are ranked by
      time, the others by the distance they ran along the track.
    """

    cfg: HumanoidGaitLoopRaceEnvCfg

    def __init__(self, cfg: HumanoidGaitLoopRaceEnvCfg, render_mode: str | None = None, **kwargs):
        # the terrain and the decorations are built with the scene, from the course they share
        cfg.course.num_lanes = cfg.scene.num_envs
        cfg.scene.terrain.terrain_generator.course = cfg.course
        cfg.scene.race_track.spawn.course = cfg.course
        lifts = cfg.course.lifts()
        for i in range(len(lifts)):
            setattr(cfg.scene, f"lift_{i}", lift_cfg(cfg.course, i))
        HumanoidGaitRaceEnv.__init__(self, cfg, render_mode, **kwargs)
        self._setup_lifts(lifts)
        course = self.cfg.course
        self.track_length = course.track_length
        self._lap_length = course.lap_length()

        # center line of one lap
        line = course.center_line()
        self._line_s = torch.tensor(line["s"], dtype=torch.float32, device=self.device)
        self._line_xy = torch.tensor(line["xy"], dtype=torch.float32, device=self.device)
        self._line_curvature = torch.tensor(line["curvature"], dtype=torch.float32, device=self.device)
        self._sample_spacing = self._lap_length / len(line["s"])
        # samples where the forward command drops to corner_speed: a sharp bend, or just before one
        sharp = np.abs(line["curvature"]) >= self.cfg.corner_curvature
        preview = round(self.cfg.corner_preview / self._sample_spacing)
        slow = np.zeros_like(sharp)
        for shift in range(preview + 1):
            slow |= np.roll(sharp, -shift)
        self._slow = torch.tensor(slow & (self.cfg.corner_speed is not None), device=self.device)
        # samples where the forward command drops to pillar_speed: from pillar_preview before a pillar forest to its end
        forest = np.zeros_like(sharp)
        for kind, start, length in course.obstacle_layout():
            if kind == "pillars":
                forest |= (line["s"] >= start - self.cfg.pillar_preview) & (line["s"] <= start + length)
        self._pillar_slow = torch.tensor(forest & (self.cfg.pillar_speed is not None), device=self.device)
        self._lookahead_samples = max(1, round(self.cfg.lookahead / self._sample_spacing))
        # a robot moves less than this along the track in one step: its nearest sample is searched around the last
        window = max(4, round(self.cfg.progress_window / self._sample_spacing))
        self._window = torch.arange(-window, window + 1, device=self.device)

        # start positions: side by side on the track, behind the start line
        origins = torch.zeros(self.num_envs, 3, device=self.device)
        origins[:, 0] = course.start_x - self.cfg.start_offset
        origins[:, 1] = torch.tensor(course.start_positions(), device=self.device)
        self._terrain.env_origins = origins
        self._build_rail_distance()

        # race state, as in the straight race
        self._labels: RaceLabels | None = None
        self._lane_names = [f"lane {i}" for i in range(self.num_envs)]
        self._active = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.race_count = 0
        self.race_results: list[list[dict]] = []
        self._race_step = 0
        self._race_over = False
        self._finish_time = torch.full((self.num_envs,), math.nan, device=self.device)
        # distance along the track where each robot went out of the race, NaN while it is still racing [m]
        self._fall_x = torch.full((self.num_envs,), math.nan, device=self.device)
        self._broken = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._max_distance = torch.zeros(self.num_envs, device=self.device)
        # nearest center-line sample of every robot, and its distance along the track, over all laps [m]
        self._index = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._progress = torch.zeros(self.num_envs, device=self.device)
        # heading error, unwrapped from step to step [rad]
        self._heading_error = torch.zeros(self.num_envs, device=self.device)
        self._locate_start()
        # follow camera: (look-at x, look-at y, distance) [m], None until the first step
        self._camera: tuple[float, float, float] | None = None
        self.camera_follow = self.cfg.camera_follow

    # ------------------------------------------------------------------------------------------------------------------
    # lifts

    def _setup_lifts(self, lifts: list[dict[str, float]]):
        self._lifts = [self.scene[f"lift_{i}"] for i in range(len(lifts))]
        self._lift_time = 0.0
        if not lifts:
            return

        def column(key: str) -> torch.Tensor:
            return torch.tensor([lift[key] for lift in lifts], dtype=torch.float32, device=self.device)

        # center of each slab's part of the pit, and of the slab
        self._lift_xy = torch.stack([column("x"), column("y")], dim=1)
        yaw = column("yaw")
        self._lift_cos, self._lift_sin = torch.cos(yaw), torch.sin(yaw)
        offset = column("offset")
        self._lift_slab_xy = self._lift_xy + offset.unsqueeze(1) * torch.stack([self._lift_cos, self._lift_sin], dim=1)
        self._lift_half = torch.stack([column("length"), column("width")], dim=1) / 2
        self._lift_phase = column("phase")
        zero = torch.zeros_like(yaw)
        self._lift_quat = torch.stack([zero, zero, torch.sin(yaw / 2), torch.cos(yaw / 2)], dim=1)

    def _lift_top(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Height [m] and vertical speed [m/s] of the top of every slab, now."""
        course = self.cfg.course
        omega = 2 * math.pi / course.lift_period
        angle = omega * self._lift_time + self._lift_phase
        return course.lift_amplitude * torch.sin(angle), course.lift_amplitude * omega * torch.cos(angle)

    def _move_lifts(self):
        """Put every slab where it is at :attr:`_lift_time`, moving at its speed through the next physics step."""
        if not self._lifts:
            return
        top, speed = self._lift_top()
        n = self.num_envs
        for i, lift in enumerate(self._lifts):
            pose = torch.zeros(n, 7, device=self.device)
            pose[:, :2] = self._lift_slab_xy[i]
            pose[:, 2] = top[i] - self.cfg.course.lift_thickness / 2
            pose[:, 3:] = self._lift_quat[i]
            velocity = torch.zeros(n, 6, device=self.device)
            velocity[:, 2] = speed[i]
            lift.write_root_pose_to_sim_index(root_pose=pose)
            lift.write_root_velocity_to_sim_index(root_velocity=velocity)

    def _apply_action(self) -> None:
        super()._apply_action()
        # once per physics step
        self._move_lifts()
        self._lift_time += self.physics_dt

    # ------------------------------------------------------------------------------------------------------------------
    # guard rails

    def _build_rail_distance(self, resolution: float = 0.05):
        """Grid of the distance from the ground to the nearest guard rail, over the course [m], capped at 1 m."""
        course, track = self.cfg.course, self.cfg.scene.race_track.spawn
        x_min, x_max, y_min, y_max = course.bounds()
        self._grid_origin = (x_min, y_min)
        self._grid_resolution = resolution
        nx, ny = round((x_max - x_min) / resolution) + 1, round((y_max - y_min) / resolution) + 1
        distance = np.full((nx, ny), np.inf, dtype=np.float32)
        if getattr(track, "fences", False):
            points = []
            for x, y, yaw, length in course.rail_pieces(track.fence_length):
                t = np.linspace(-length / 2, length / 2, max(2, math.ceil(length / 0.02) + 1))
                points.append(np.stack([x + t * math.cos(yaw), y + t * math.sin(yaw)], axis=1))
            xx, yy = np.meshgrid(x_min + np.arange(nx) * resolution, y_min + np.arange(ny) * resolution, indexing="ij")
            grid = np.stack([xx.ravel(), yy.ravel()], axis=1)
            found, _ = cKDTree(np.concatenate(points)).query(grid, distance_upper_bound=1.0)
            distance = found.reshape(nx, ny).astype(np.float32)
        self._rail_distance = torch.tensor(distance, device=self.device)

    def _distance_to_rail(self, xy: torch.Tensor) -> torch.Tensor:
        """Distance from points ``(..., 2)`` to the nearest guard rail [m]; inf beyond 1 m or off the course."""
        index = torch.round(
            (torch.nan_to_num(xy, nan=-1e6) - torch.tensor(self._grid_origin, device=self.device))
            / self._grid_resolution
        ).long()
        nx, ny = self._rail_distance.shape
        inside = (index[..., 0] >= 0) & (index[..., 0] < nx) & (index[..., 1] >= 0) & (index[..., 1] < ny)
        distance = self._rail_distance[index[..., 0].clamp(0, nx - 1), index[..., 1].clamp(0, ny - 1)]
        return torch.where(inside, distance, torch.inf)

    # ------------------------------------------------------------------------------------------------------------------
    # position along the track

    def _locate_start(self):
        """Nearest center-line sample of every start position, searched over the whole lap."""
        start = self._terrain.env_origins[:, :2]
        index = torch.cdist(start, self._line_xy).argmin(dim=1)
        s = self._line_s[index]
        self._index = index
        # behind the start line: a little less than zero, not a lap minus a little
        self._progress = torch.where(s > self._lap_length / 2, s - self._lap_length, s)

    def _update_progress(self):
        """Follow every robot along the center line, from its last nearest sample; NaN positions are skipped."""
        xy = self._robot.data.root_pos_w.torch[:, :2]
        valid = torch.isfinite(xy).all(dim=1)
        n = len(self._line_s)
        candidates = (self._index.unsqueeze(1) + self._window) % n
        distance = (self._line_xy[candidates] - torch.nan_to_num(xy).unsqueeze(1)).square().sum(dim=-1)
        index = candidates.gather(1, distance.argmin(dim=1, keepdim=True)).squeeze(1)
        delta = self._line_s[index] - self._line_s[self._index]
        # across the start line, the samples wrap around
        delta = torch.remainder(delta + self._lap_length / 2, self._lap_length) - self._lap_length / 2
        self._progress = torch.where(valid, self._progress + delta, self._progress)
        self._index = torch.where(valid, index, self._index)

    # ------------------------------------------------------------------------------------------------------------------
    # commands

    def _update_yaw_rate_command(self):
        data = self._robot.data
        n = len(self._line_s)
        target = self._line_xy[(self._index + self._lookahead_samples) % n]
        to_target = target - data.root_pos_w.torch[:, :2]
        raw_error = torch.nan_to_num(wrap_to_pi(torch.atan2(to_target[:, 1], to_target[:, 0]) - data.heading_w.torch))
        # unwrapped from the last step: a robot facing backwards keeps turning the way it started, instead of
        # switching direction whenever the error crosses 180 degrees
        heading_error = self._heading_error + wrap_to_pi(raw_error - self._heading_error)
        self._heading_error = heading_error
        running = (
            self._active
            & torch.isnan(self._finish_time)
            & torch.isnan(self._fall_x)
            & (heading_error.abs() < self.cfg.turn_in_place_angle)
        )
        # against a rail and facing away from the track: walking on would push into the rail, so turn in place
        near_rail = self._distance_to_rail(data.root_pos_w.torch[:, :2]) < self.cfg.rail_turn_distance
        running &= ~(near_rail & (heading_error.abs() > self.cfg.rail_turn_angle))
        speed = torch.where(running, self.cfg.race_lin_vel_x, 0.0)
        if self.cfg.corner_speed is not None:
            speed = torch.where(self._slow[self._index], speed.clamp(max=self.cfg.corner_speed), speed)
        if self.cfg.pillar_speed is not None:
            speed = torch.where(self._pillar_slow[self._index], speed.clamp(max=self.cfg.pillar_speed), speed)
        # follow the bend: the yaw rate that keeps a robot on the center line at the commanded speed
        feed_forward = self._line_curvature[self._index] * speed if self.cfg.curvature_feed_forward else 0.0
        yaw_rate = feed_forward + heading_error * self.cfg.heading_control_stiffness
        self._commands[:, 2] = torch.clamp(yaw_rate, min=-1.0, max=1.0)
        self._commands[:, 0] = speed

    def _height_scan_hit_heights(self) -> torch.Tensor:
        # rays on a rail see the ground under it, which is flat at z = 0: the obstacles stop short of the rails
        hits = self._height_scanner.data.ray_hits_w.torch
        on_rail = self._distance_to_rail(hits[..., :2]) < self.cfg.rail_scan_band
        heights = torch.where(on_rail, 0.0, hits[..., 2])
        # the slabs belong to the robots' own environments, out of the height scan's view: it sees their pits.
        # Rays into a pit (its walls lie on the 10 cm ground grid, up to a cell outside it) see the top of the slab
        # over that part of it
        if self._lifts:
            top, _ = self._lift_top()
            margin = self.cfg.course.horizontal_scale
            in_pit = hits[..., 2] < -0.02
            for i in range(len(self._lifts)):
                d = hits[..., :2] - self._lift_xy[i]
                u = self._lift_cos[i] * d[..., 0] + self._lift_sin[i] * d[..., 1]
                v = -self._lift_sin[i] * d[..., 0] + self._lift_cos[i] * d[..., 1]
                inside = (u.abs() <= self._lift_half[i, 0] + margin) & (v.abs() <= self._lift_half[i, 1] + margin)
                heights = torch.where(inside & in_pit, top[i], heights)
        return heights

    # ------------------------------------------------------------------------------------------------------------------
    # race

    def _create_labels(self, names: list[str]) -> RaceLabels:
        viewer = self.cfg.sim.default_visualizer_cfg
        if self.cfg.camera_follow:
            yaw = math.radians(self.cfg.camera_azimuth_deg)
        else:
            yaw = math.atan2(viewer.lookat[1] - viewer.eye[1], viewer.lookat[0] - viewer.eye[0])
        return RaceLabels(
            names,
            max_width=self.cfg.label_max_width,
            pixel=self.cfg.label_pixel,
            yaw=yaw,
            color=self.cfg.label_color,
            height=self.cfg.label_height,
            plate_color=self.cfg.label_plate_color,
        )

    def _out(self) -> torch.Tensor:
        return ~self._active | ~torch.isnan(self._finish_time) | ~torch.isnan(self._fall_x)

    def refresh_view(self):
        """Move the labels and the follow camera to the robots, without stepping, e.g. while they wait at the start."""
        if self._labels is not None:
            self._labels.update(self._robot.data.root_pos_w.torch)
        if self.camera_follow:
            out = self._out()
            if bool(out.all()):
                out = ~self._active
            self._follow(out)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        died, _ = HumanoidGaitRaceEnv._get_dones(self)
        if self._race_over:
            return torch.zeros_like(died), torch.zeros_like(died)
        self._race_step += 1
        self._park()
        root_pos = self._robot.data.root_pos_w.torch
        broken = ~torch.isfinite(root_pos).all(dim=1) & self._active
        if self._labels is not None:
            self._labels.update(
                torch.where(broken.unsqueeze(1), torch.tensor([0.0, 0.0, -100.0], device=self.device), root_pos)
            )
        self._update_progress()
        progress = self._progress
        self._max_distance = torch.fmax(self._max_distance, progress.clamp(max=self.track_length))
        finished = ~torch.isnan(self._finish_time)
        fallen = ~torch.isnan(self._fall_x)
        died &= self._active
        if not self.cfg.out_on_fall:
            died[:] = False
        died &= ~finished & ~fallen
        # an upright robot next to a rail touched it, it did not fall
        near_rail = self._distance_to_rail(root_pos[:, :2]) < self.cfg.rail_contact_distance
        upright = self._robot.data.projected_gravity_b.torch[:, 2] < -math.cos(self.cfg.rail_contact_max_tilt)
        died &= ~(near_rail & upright)
        self._fall_x[died] = progress[died]
        self._commands[died, 0] = 0.0
        for i in died.nonzero().flatten().tolist():
            print(f"[RACE] {self.lane_names[i]} fell at {progress[i].item():.1f} m, out of the race")
        fallen |= died
        broken &= ~finished & ~fallen
        self._fall_x[broken] = self._max_distance[broken]
        self._broken |= broken
        for i in broken.nonzero().flatten().tolist():
            print(f"[RACE] {self.lane_names[i]} produced NaN (broken checkpoint?), out of the race")
        fallen |= broken

        crossed = (progress >= self.track_length) & ~finished & ~fallen & self._active
        if torch.any(crossed):
            # interpolate the crossing time within the step from the distance past the line and the speed
            speed = torch.nan_to_num(self._robot.data.root_lin_vel_b.torch[:, 0], nan=1.0).clamp(min=0.1)
            behind = ((progress - self.track_length) / speed).clamp(max=self.step_dt)
            self._finish_time[crossed] = self.race_time - behind[crossed]
            self._commands[crossed, 0] = 0.0
            place = int(finished.sum().item())
            for i in sorted(crossed.nonzero().flatten().tolist(), key=lambda i: self._finish_time[i].item()):
                place += 1
                finish_time = self._finish_time[i].item()
                print(f"[RACE] {self.lane_names[i]} crossed the finish line in {finish_time:.2f} s (place {place})")

        out = self._out()
        if self.camera_follow:
            self._follow(out)
        self._race_over = bool(torch.all(out)) or self._race_step >= self.max_episode_length
        if self._race_over:
            self._report_results()
        time_out = torch.full_like(died, self._race_over and self.cfg.auto_restart)
        return torch.zeros_like(died), time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        # robots are reset together, when a new race starts
        if self._race_over or self._race_step == 0:
            self._race_step = 0
            self._race_over = False
            self._finish_time.fill_(math.nan)
            self._fall_x.fill_(math.nan)
            self._broken[:] = False
            env_ids = None
        self._locate_start()
        self._heading_error.zero_()
        self._max_distance = self._progress.clone()
        HumanoidGaitRaceEnv._reset_idx(self, env_ids)
        self._park()
        # the lifts start over with every race, flush with the track
        self._lift_time = 0.0
        self._move_lifts()

    # ------------------------------------------------------------------------------------------------------------------
    # follow camera

    def _follow(self, out: torch.Tensor):
        """Follow the robots still racing, from the side and above, far enough away to keep them in view.

        Robots more than ``camera_max_spread`` behind the leader, along the track, are not followed.
        """
        if not self.sim.visualizers:
            return
        xy = self._robot.data.root_pos_w.torch[:, :2]
        racing = ~out & torch.isfinite(xy).all(dim=1)
        # a robot lying on the ground is not followed, unless every robot racing is down
        upright = self._robot.data.projected_gravity_b.torch[:, 2] < -0.5
        if bool((racing & upright).any()):
            racing &= upright
        if bool(racing.any()):
            lead = self._progress[racing].max()
            followed = racing & (self._progress >= lead - self.cfg.camera_max_spread)
            points = xy[followed]
            low, high = points.min(dim=0)[0].tolist(), points.max(dim=0)[0].tolist()
            center = ((low[0] + high[0]) / 2, (low[1] + high[1]) / 2)
            half = ((high[0] - low[0]) / 2, (high[1] - low[1]) / 2)
            target = (*center, self._frame_distance(half))
            if self._camera is None or self._race_step <= 1:
                self._camera = target
            else:
                alpha = 1.0 - math.exp(-self.step_dt / self.cfg.camera_smoothing_time)
                self._camera = tuple(c + alpha * (t - c) for c, t in zip(self._camera, target, strict=True))
        if self._camera is None:
            return
        cx, cy, distance = self._camera
        forward = self._camera_forward()
        eye = (cx - distance * forward[0], cy - distance * forward[1], -distance * forward[2])
        self.sim.set_camera_view(eye, (cx, cy, 0.0))

    def _frame_distance(self, half: tuple[float, float]) -> float:
        """Smallest camera distance that frames a box of half extents ``half`` around the look-at point."""
        cfg = self.cfg
        azimuth = math.radians(cfg.camera_azimuth_deg)
        pitch = math.radians(cfg.camera_pitch_deg)
        tan_h = math.tan(math.radians(cfg.camera_fov_h_deg) / 2)
        tan_v = tan_h / cfg.camera_aspect
        extra = cfg.camera_margin + cfg.course.track_width / 2
        corners = [
            (sx * (half[0] + extra), sy * (half[1] + extra), z)
            for sx in (-1, 1)
            for sy in (-1, 1)
            for z in (0.0, cfg.label_height + 1.0)
        ]
        forward = self._camera_forward()
        right = (math.sin(azimuth), -math.cos(azimuth), 0.0)
        up = (math.sin(pitch) * math.cos(azimuth), math.sin(pitch) * math.sin(azimuth), math.cos(pitch))
        distance = cfg.camera_min_distance
        while distance < 500.0:
            eye = tuple(-distance * f for f in forward)
            fits = True
            for corner in corners:
                d = [c - e for c, e in zip(corner, eye, strict=True)]
                depth = sum(a * b for a, b in zip(d, forward, strict=True))
                horizontal = sum(a * b for a, b in zip(d, right, strict=True))
                vertical = sum(a * b for a, b in zip(d, up, strict=True))
                if depth <= 0.1 or abs(horizontal) > depth * tan_h or abs(vertical) > depth * tan_v:
                    fits = False
                    break
            if fits:
                return distance
            distance *= 1.05
        return distance
