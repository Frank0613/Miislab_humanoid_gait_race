# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Layout of the loop course of the final race, shared by the terrain, the decorations and the environment.

A closed loop, run counterclockwise (seen from above), made of::

    start line -> bottom straight (bottom obstacles) -> left hairpin (sand)
    -> top straight (top obstacles) -> S chicane (mud)
    -> square end: left right-angle corner, side straight, left right-angle corner -> start line

The bottom straight runs along +x at y = 0, the start line at x = :attr:`LoopCourseCfg.start_x`. The hairpin is a
half circle; the chicane (left, right, left) ends on the line it started from, and the square end comes down as far
as the hairpin went up, so the loop closes.

Other shapes are set by :attr:`LoopCourseCfg.corners`: a polygon with rounded corners, run counterclockwise, whose first
edge runs along +x from the origin through the start line. Its straights are named ``bottom`` (from the start line),
``edge_1``, ``edge_2``, ... and ``home`` (back to the start line), its bends ``bend_0``, ``bend_1``, ...
"""

from __future__ import annotations

import math

import numpy as np

from isaaclab.utils import configclass

OBSTACLE_KINDS = ("rough", "stairs_up", "stairs_down", "boxes", "slope", "wave", "pillars", "lift")

# surface types of the ground, see LoopCourseCfg.surface()
GRASS, TRACK, OBSTACLE, SAND, MUD = range(5)


@configclass
class LoopCourseCfg:
    """Geometry of the loop course."""

    num_lanes: int | None = None
    """Number of robots. The race environment sets it to the number of environments."""

    laps: int = 1
    """Laps to run; the finish line is the start line."""

    # shape of the loop
    straight_length: float = 50.0
    """Length of the bottom and top straights, from one hairpin to the other [m]."""

    turn_radius: float = 6.0
    """Radius of the hairpin, at the track center line [m]; the square end is as wide (2 x turn_radius)."""

    chicane_radius: float = 4.0
    """Radius of the three bends of the S chicane [m]."""

    chicane_angle_deg: float = 60.0
    """Angle of the first and last bend of the chicane; the middle bend turns twice as far [deg]."""

    chicane_exit: float = 2.5
    """Straight between the chicane and the square end [m]."""

    corner_radius: float = 2.5
    """Radius of the two right-angle corners of the square end, at the track center line [m]; the inner track edge
    turns on ``corner_radius - track_width / 2``."""

    start_x: float = 6.0
    """Position of the start (and finish) line along the bottom straight [m]."""

    corners: tuple[tuple[float, float, float], ...] | None = None
    """Another shape: ``(x, y, radius)`` of the corners of a polygon, counterclockwise, the first at the origin and the
    second on the +x axis, rounded with the given radius at the track center line [m]. A corner turning right makes an
    S bend with its neighbors. None: the shape above (hairpin, chicane, square end)."""

    track_width: float = 3.0
    """Width of the track [m]."""

    start_spacing: float = 0.6
    """Distance between two robots side by side on the start line [m]; less if they do not fit on the track."""

    # obstacles, on the straights, each spread evenly between flat ends
    bottom_obstacles: tuple[str, ...] = ("slope", "wave", "pillars")
    """Obstacles of the bottom straight, after the start line, any of :data:`OBSTACLE_KINDS`."""

    top_obstacles: tuple[str, ...] = ("rough", "stairs_up", "boxes")
    """Obstacles of the top straight, before the chicane."""

    straight_obstacles: tuple[tuple[str, tuple[str, ...]], ...] | None = None
    """``(straight name, obstacles)`` of every straight with obstacles, in race order, instead of
    :attr:`bottom_obstacles` and :attr:`top_obstacles`."""

    flat_margin: float = 3.0
    """Flat track at both ends of a straight's obstacles, and after the start line [m]."""

    obstacle_overhang: float = 0.35
    """Obstacles reach this far beyond the track edges, up to the guard rails, so no gap is left between them [m]."""

    difficulty: float = 0.4
    """Obstacle difficulty from 0 (easiest) to 1 (hardest), like the training terrain levels."""

    seed: int = 0
    """Seed of the random obstacles."""

    # obstacle parameters (difficulty interpolates the ranges): stairs and slope as in the training terrain; the
    # bumps (rough, boxes, waves) higher than in training
    rough_length: float = 4.0
    rough_noise_range: tuple[float, float] = (0.02, 0.15)
    rough_noise_step: float = 0.02
    stair_height_range: tuple[float, float] = (0.05, 0.23)
    stair_width: float = 0.3
    stair_count: int = 4
    stair_platform: float = 1.2
    box_height_range: tuple[float, float] = (0.05, 0.3)
    box_size: float = 0.45
    box_count: int = 6
    slope_range: tuple[float, float] = (0.0, 0.4)
    slope_length: float = 1.5
    slope_platform: float = 1.0
    wave_amplitude_range: tuple[float, float] = (0.04, 0.25)
    wave_length: float = 2.0
    wave_count: int = 3
    # pillar forest: rows of square pillars to walk around, not scaled by the difficulty
    pillar_rows: tuple[int, ...] = (2, 1, 2)
    """Number of pillars in each row, centered on the track (but see :attr:`pillar_offset`)."""
    pillar_offset: float = 0.3
    """A row with a pillar on the center line (an odd number of pillars) moves this far sideways, the first such row
    to the left, the next to the right, and so on [m]: a robot on the center line brushes it with a shoulder instead
    of walking into it head on."""
    pillar_size: float = 0.3
    """Side of a square pillar [m]."""
    pillar_height: float = 1.2
    """Height of the pillars [m]: below the start of the height-scan rays, so the scan sees their tops."""
    pillar_gap: float = 1.0
    """Gap between two pillars of a row [m]."""
    pillar_row_spacing: float = 2.0
    """Distance between two rows, center to center [m]."""
    # lift: slabs of the track in a row, rising and sinking all race long in a pit; not scaled by the difficulty
    lift_count: int = 1
    """Number of slabs in a row along the track."""
    lift_length: float = 2.0
    """Length of one slab's part of the pit along the track [m]; the slabs span the track and the overhangs."""
    lift_amplitude: float = 0.1
    """The top of the slab moves this far above and below the track [m]."""
    lift_period: float = 2.0
    """Time of one rise and fall [s]; the slabs start flush with the track when the race starts."""
    lift_phase: float = math.pi
    """Phase between neighboring slabs [rad]: pi makes them alternate, one up while the next is down."""
    lift_thickness: float = 0.2
    """Thickness of the slab [m]."""
    lift_gap: float = 0.1
    """Gap between the slabs and the walls of their pit [m]."""
    lift_seam: float = 0.05
    """Gap between two neighboring slabs [m]."""

    # surfaces: sand on the hairpin, mud on the chicane, both on the track
    sand_segments: tuple[str, ...] = ("hairpin",)
    """Segments (bends) covered with sand."""

    mud_segments: tuple[str, ...] = ("chicane",)
    """Segments (bends) covered with mud."""

    sand_margin: float = 0.15
    """The sand covers the hairpin track but this much along each edge, which stays track under the edge lines [m]."""

    sand_depth: float = 0.03
    """The sand lies this much lower than the track [m]."""

    sand_bumps: float = 0.04
    """The sand surface is uneven by up to this much [m]."""

    sand_friction: float = 0.5
    sand_solref: tuple[float, float] = (0.04, 1.0)
    """MuJoCo contact time constant [s] and damping ratio of the sand: a softer contact than the track (0.02 s).
    Softer still (0.06 s) lets a standing robot sink through the sand."""

    mud_friction: float = 0.3
    mud_solref: tuple[float, float] = (0.04, 1.0)

    floor_depth: float = 0.15
    """Under the sand and the mud, the terrain mesh lies this much lower: a solid floor below them [m]."""

    curb_width: float = 0.3
    """Red and white curbs along both edges of the hairpins and the chicane, flush with the track [m]."""

    rail_clearance: float = 0.25
    """Guard rails run along both sides of the track, this far outside the curb line [m]. Rails are 0.25 m thick."""

    margin: float = 3.0
    """Grass around everything else, inside the border [m]."""

    # height field, as in the training terrain
    horizontal_scale: float = 0.1
    vertical_scale: float = 0.005
    slope_threshold: float = 0.75

    sample_spacing: float = 0.05
    """Distance between two samples of the center line [m]."""

    # ------------------------------------------------------------------------------------------------------------------
    # center line

    def segments(self) -> list[tuple[str, float, float]]:
        """``(kind, length, curvature)`` of every piece of the center line from the start line, around the loop."""
        if self.corners is not None:
            return self._polygon_segments()
        r, rc, rq = self.turn_radius, self.chicane_radius, self.corner_radius
        a = math.radians(self.chicane_angle_deg)
        chicane_advance = 4.0 * rc * math.sin(a)
        top_straight = self.straight_length - chicane_advance - self.chicane_exit
        if top_straight < 0.0 or not 0.0 <= self.start_x <= self.straight_length:
            raise ValueError("The chicane or the start line does not fit on the straights: lengthen straight_length.")
        if rq > r:
            raise ValueError("corner_radius must not exceed turn_radius: the square end is 2 x turn_radius wide.")
        return [
            ("bottom", self.straight_length - self.start_x, 0.0),
            ("hairpin", math.pi * r, 1.0 / r),
            ("top", top_straight, 0.0),
            ("chicane", rc * a, 1.0 / rc),
            ("chicane", rc * 2 * a, -1.0 / rc),
            ("chicane", rc * a, 1.0 / rc),
            ("exit", self.chicane_exit, 0.0),
            ("corner_1", math.pi / 2 * rq, 1.0 / rq),
            ("side", 2 * (r - rq), 0.0),
            ("corner_2", math.pi / 2 * rq, 1.0 / rq),
            ("home", self.start_x, 0.0),
        ]

    def _polygon_segments(self) -> list[tuple[str, float, float]]:
        """Segments of the rounded polygon :attr:`corners`: straights along its edges, arcs at its corners."""
        points = np.array([(x, y) for x, y, _ in self.corners], dtype=float)
        radii = [r for _, _, r in self.corners]
        n = len(points)
        if n < 3 or np.linalg.norm(points[0]) > 1e-9 or abs(points[1][1]) > 1e-9 or points[1][0] <= 0.0:
            raise ValueError("corners: at least 3, the first at the origin, the second on the +x axis.")
        edges = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(edges, axis=1)
        heading = np.arctan2(edges[:, 1], edges[:, 0])
        # turn at every corner, from the edge into it to the edge out of it
        turn = (heading - np.roll(heading, 1) + math.pi) % (2 * math.pi) - math.pi
        if abs(turn.sum() - 2 * math.pi) > 1e-6:
            raise ValueError("corners: the polygon must run counterclockwise.")
        tangent = [r * math.tan(abs(a) / 2) for r, a in zip(radii, turn, strict=True)]
        straight = [lengths[i] - tangent[i] - tangent[(i + 1) % n] for i in range(n)]
        if min(straight) < -1e-9:
            raise ValueError("corners: a corner radius is too large for its edges.")
        if not tangent[0] <= self.start_x <= lengths[0] - tangent[1]:
            raise ValueError("corners: the start line must lie on the straight part of the first edge.")

        def arc(i: int) -> tuple[str, float, float]:
            return (f"bend_{i}", radii[i] * abs(turn[i]), math.copysign(1.0 / radii[i], turn[i]))

        pieces = [("bottom", lengths[0] - tangent[1] - self.start_x, 0.0)]
        for i in range(1, n):
            pieces += [arc(i), (f"edge_{i}", straight[i], 0.0)]
        pieces += [arc(0), ("home", self.start_x - tangent[0], 0.0)]
        return [piece for piece in pieces if piece[1] > 1e-9]

    def check_clearance(self, spacing: float = 0.3) -> float:
        """Smallest distance between the center line and its parts further than a bend away [m]; raises an error
        when two parts of the track, with their curbs and guard rails, would overlap."""
        line = self.center_line()
        step = max(1, round(spacing / self.sample_spacing))
        xy, s = line["xy"][::step], line["s"][::step]
        lap = self.lap_length()
        need = 2 * (self.track_width / 2 + self.curb_width + self.rail_clearance) + 0.5
        diff = np.abs(s[:, None] - s[None, :])
        along = np.minimum(diff, lap - diff)
        dist = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
        far = along > math.pi * need
        smallest = float(dist[far].min()) if far.any() else math.inf
        if smallest < need:
            raise ValueError(f"The track comes within {smallest:.2f} m of itself, it needs {need:.2f} m.")
        return smallest

    def lap_length(self) -> float:
        """Length of one lap along the center line [m]."""
        return sum(length for _, length, _ in self.segments())

    @property
    def track_length(self) -> float:
        """Race distance along the center line, all laps [m]."""
        return self.laps * self.lap_length()

    def center_line(self) -> dict[str, np.ndarray]:
        """Samples of one lap of the center line: ``s`` [m], ``xy`` [m], ``heading`` [rad], ``curvature`` [1/m],
        ``segment`` (index into :meth:`segments`)."""
        s_list, xy_list, heading_list, curvature_list, segment_list = [], [], [], [], []
        x, y, heading, s0 = self.start_x, 0.0, 0.0, 0.0
        for index, (_, length, curvature) in enumerate(self.segments()):
            n = max(1, round(length / self.sample_spacing))
            t = np.arange(n) * (length / n)
            if curvature == 0.0:
                px, py, ph = x + t * math.cos(heading), y + t * math.sin(heading), np.full(n, heading)
            else:
                r = 1.0 / curvature
                ph = heading + curvature * t
                px = x + r * (np.sin(ph) - math.sin(heading))
                py = y - r * (np.cos(ph) - math.cos(heading))
            s_list.append(s0 + t)
            xy_list.append(np.stack([px, py], axis=1))
            heading_list.append(ph)
            curvature_list.append(np.full(n, curvature))
            segment_list.append(np.full(n, index))
            # end of the piece
            if curvature == 0.0:
                x, y = x + length * math.cos(heading), y + length * math.sin(heading)
            else:
                r = 1.0 / curvature
                end = heading + curvature * length
                x, y = x + r * (math.sin(end) - math.sin(heading)), y - r * (math.cos(end) - math.cos(heading))
                heading = end
            s0 += length
        if math.hypot(x - self.start_x, y) > 1e-6:
            raise RuntimeError(f"The loop does not close: it ends at ({x:.3f}, {y:.3f}).")
        return {
            "s": np.concatenate(s_list),
            "xy": np.concatenate(xy_list),
            "heading": np.unwrap(np.concatenate(heading_list)),
            "curvature": np.concatenate(curvature_list),
            "segment": np.concatenate(segment_list),
        }

    def start_positions(self) -> list[float]:
        """Lateral offset (y) of every robot on the start line, lane 0 first, at the right edge (y < 0) [m]."""
        n = self.num_lanes or 1
        spacing = min(self.start_spacing, (self.track_width - 0.6) / max(n - 1, 1))
        return [(i - (n - 1) / 2) * spacing for i in range(n)]

    def offset_points(self, s: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Points at ``s`` along one lap of the center line and ``d`` to its left (right if negative) [m]."""
        line = self.center_line()
        lap = self.lap_length()
        s_line = np.append(line["s"], lap)
        x = np.interp(s, s_line, np.append(line["xy"][:, 0], line["xy"][0, 0]))
        y = np.interp(s, s_line, np.append(line["xy"][:, 1], line["xy"][0, 1]))
        heading = np.interp(s, s_line, np.append(line["heading"], line["heading"][0] + 2 * math.pi))
        return np.stack([x - np.sin(heading) * d, y + np.cos(heading) * d], axis=-1)

    # ------------------------------------------------------------------------------------------------------------------
    # guard rails

    def rail_lines(self, spacing: float = 0.1) -> list[np.ndarray]:
        """Closed polylines of the two guard rails, inside and outside the loop [m]."""
        lap = self.lap_length()
        s = np.linspace(0.0, lap, max(2, round(lap / spacing)) + 1)
        offset = self.track_width / 2 + self.curb_width + self.rail_clearance
        return [self.offset_points(s, np.full_like(s, side * offset)) for side in (1, -1)]

    def rail_pieces(self, piece_length: float, max_sag: float = 0.08) -> list[tuple[float, float, float, float]]:
        """``(x, y, yaw, length)`` of straight rail pieces, at most ``piece_length`` long, along the rail lines.

        A piece ends where the rail line bends away from it by more than ``max_sag``; in tight bends, the pieces are
        shorter."""
        pieces = []
        for points in self.rail_lines():
            i, n = 0, len(points)
            while i < n - 1:
                j = i + 1
                while j + 1 < n:
                    chord = points[j + 1] - points[i]
                    length = np.hypot(*chord)
                    if length > piece_length:
                        break
                    between = points[i + 1 : j + 1] - points[i]
                    sag = np.abs(chord[0] * between[:, 1] - chord[1] * between[:, 0]).max() / max(length, 1e-9)
                    if sag > max_sag:
                        break
                    j += 1
                start, end = points[i], points[j]
                length = float(np.hypot(*(end - start)))
                count = max(1, math.ceil(length / piece_length - 1e-6))
                yaw = math.atan2(end[1] - start[1], end[0] - start[0])
                for k in range(count):
                    center = start + (end - start) * (k + 0.5) / count
                    pieces.append((float(center[0]), float(center[1]), yaw, length / count))
                i = j
        return pieces

    # ------------------------------------------------------------------------------------------------------------------
    # obstacles

    def obstacle_length(self, kind: str) -> float:
        """Length of an obstacle along the track [m]."""
        if kind == "rough":
            return self.rough_length
        if kind in ("stairs_up", "stairs_down"):
            return 2 * self.stair_count * self.stair_width + self.stair_platform
        if kind == "boxes":
            return self.box_count * self.box_size
        if kind == "slope":
            return 2 * self.slope_length + self.slope_platform
        if kind == "wave":
            return self.wave_count * self.wave_length
        if kind == "pillars":
            return (len(self.pillar_rows) - 1) * self.pillar_row_spacing + self.pillar_size
        if kind == "lift":
            return self.lift_count * self.lift_length
        raise ValueError(f"Unknown obstacle '{kind}', expected one of {OBSTACLE_KINDS}.")

    def obstacle_layout(self) -> list[tuple[str, float, float]]:
        """``(kind, start s, length)`` of every obstacle, s along the center line from the start line."""
        segments = self.segments()
        starts = np.concatenate([[0.0], np.cumsum([length for _, length, _ in segments])])
        layout = []
        for name, kinds in self._straight_obstacles():
            if not kinds:
                continue
            index = [n for n, _, _ in segments].index(name)
            begin, length = starts[index] + self.flat_margin, segments[index][1] - 2 * self.flat_margin
            lengths = [self.obstacle_length(kind) for kind in kinds]
            free = length - sum(lengths)
            if free < 0.0:
                raise ValueError(
                    f"The {name} obstacles need {sum(lengths) + 2 * self.flat_margin:.1f} m, the {name} straight is"
                    f" {segments[index][1]:.1f} m long: lengthen straight_length or remove obstacles."
                )
            gap = free / (len(kinds) + 1)
            s = begin + gap
            for kind, kind_length in zip(kinds, lengths, strict=True):
                layout.append((kind, s, kind_length))
                s += kind_length + gap
        return layout

    @property
    def lift_pit_depth(self) -> float:
        """Depth of the pit under a lift [m]: the slab, at its lowest, stays clear of its floor."""
        return self.lift_amplitude + self.lift_thickness + 0.05

    def lifts(self) -> list[dict[str, float]]:
        """Every slab, in race order: ``x``, ``y`` [m] and ``yaw`` [rad] of the center of its part of the pit, that
        part's ``length`` along the track and ``width`` across it [m], the ``slab_length`` [m] of the slab and its
        ``offset`` along the track from that center [m] (the end slabs keep :attr:`lift_gap` from the pit walls, the
        others :attr:`lift_seam` from each other), and its ``phase`` [rad]."""
        line = self.center_line()
        lap = self.lap_length()
        heading = np.append(line["heading"], line["heading"][0] + 2 * math.pi)
        width = self.track_width + 2 * self.obstacle_overhang
        lifts = []
        for kind, start, _ in self.obstacle_layout():
            if kind != "lift":
                continue
            for k in range(self.lift_count):
                s = start + (k + 0.5) * self.lift_length
                x, y = self.offset_points(np.array([s]), np.zeros(1))[0]
                yaw = float(np.interp(s, np.append(line["s"], lap), heading))
                back = self.lift_gap if k == 0 else self.lift_seam / 2
                front = self.lift_gap if k == self.lift_count - 1 else self.lift_seam / 2
                lifts.append(
                    {
                        "x": float(x),
                        "y": float(y),
                        "yaw": yaw,
                        "length": self.lift_length,
                        "width": width,
                        "slab_length": self.lift_length - back - front,
                        "offset": (back - front) / 2,
                        "phase": k * self.lift_phase,
                    }
                )
        return lifts

    def _straight_obstacles(self) -> list[tuple[str, tuple[str, ...]]]:
        if self.straight_obstacles is not None:
            return [(name, tuple(kinds)) for name, kinds in self.straight_obstacles]
        return [("bottom", tuple(self.bottom_obstacles)), ("top", tuple(self.top_obstacles))]

    @property
    def obstacles(self) -> tuple[str, ...]:
        """All obstacles in race order."""
        return tuple(kind for _, kinds in self._straight_obstacles() for kind in kinds)

    # ------------------------------------------------------------------------------------------------------------------
    # surfaces

    def zones(self) -> dict[str, tuple[float, float]]:
        """``s`` range of every bend along one lap, by name (the three arcs of the chicane are one bend) [m]."""
        segments = self.segments()
        starts = np.concatenate([[0.0], np.cumsum([length for _, length, _ in segments])])
        zones: dict[str, tuple[float, float]] = {}
        for i, (name, _, curvature) in enumerate(segments):
            if curvature != 0.0:
                zones[name] = (zones[name][0] if name in zones else starts[i], starts[i + 1])
        return zones

    def bounds(self) -> tuple[float, float, float, float]:
        """``(x_min, x_max, y_min, y_max)`` of the ground with its surfaces, without the border [m]."""
        if self.corners is not None:
            # from the center line, on the 10 cm grid of the height field
            xy = self.center_line()["xy"]
            pad = self.track_width / 2 + self.curb_width + self.rail_clearance + self.margin
            low = np.floor((xy.min(axis=0) - pad) / self.horizontal_scale) * self.horizontal_scale
            high = np.ceil((xy.max(axis=0) + pad) / self.horizontal_scale) * self.horizontal_scale
            return (float(low[0]), float(high[0]), float(low[1]), float(high[1]))
        outer = self.turn_radius + self.track_width / 2 + self.curb_width + self.rail_clearance + self.margin
        return (-outer, self.straight_length + outer, self.turn_radius - outer, self.turn_radius + outer)

    def width(self) -> float:
        """Track width [m]; the race environment frames the follow camera with it."""
        return self.track_width
