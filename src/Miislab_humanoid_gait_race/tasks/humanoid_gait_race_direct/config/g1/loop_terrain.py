# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ground of the loop course: one height field over the whole course, cut into one mesh per surface.

The track, the obstacles and the grass form the terrain mesh (:class:`LoopTerrainGenerator`, the ``terrain_generator``
of the :class:`~isaaclab.terrains.TerrainImporterCfg`); the sand of the hairpin and the mud of the chicane are
separate meshes with their own friction and contact softness, spawned by :class:`~.loop_track.LoopTrackCfg`. All of
them are static colliders of the global world, so the height scan sees them all.
"""

from __future__ import annotations

import functools
import json
import math

import numpy as np
import trimesh
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from isaaclab.terrains.height_field.utils import convert_height_field_to_mesh
from isaaclab.terrains.trimesh.utils import make_border
from isaaclab.utils import configclass

from .loop_course import GRASS, MUD, OBSTACLE, SAND, TRACK, LoopCourseCfg

# colors of the ground [0-255]
COLORS = {
    GRASS: (70, 125, 60),
    TRACK: (165, 72, 52),
    OBSTACLE: (150, 150, 155),
    SAND: (222, 196, 140),
    MUD: (95, 66, 45),
}
LINE_COLOR = (240, 240, 240)
CURB_RED = (200, 30, 30)
CHECKER_DARK = (20, 20, 20)


def _locate(course: LoopCourseCfg, x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Nearest center-line sample of every point: its ``s``, ``segment``, and the signed offset ``d`` (left > 0)."""
    line = course.center_line()
    tree = cKDTree(line["xy"])
    points = np.stack([x.ravel(), y.ravel()], axis=1)
    _, index = tree.query(points)
    heading = line["heading"][index]
    delta = points - line["xy"][index]
    d = -np.sin(heading) * delta[:, 0] + np.cos(heading) * delta[:, 1]
    shape = x.shape
    return {
        "s": line["s"][index].reshape(shape),
        "segment": line["segment"][index].reshape(shape),
        "d": d.reshape(shape),
    }


def _classify(course: LoopCourseCfg, where: dict[str, np.ndarray]) -> np.ndarray:
    """Surface of every point, from its place along the center line."""
    segments = course.segments()
    segment_name = np.array([name for name, _, _ in segments])[where["segment"]]
    hairpin = np.isin(segment_name, course.sand_segments)
    chicane = np.isin(segment_name, course.mud_segments)
    bend = np.array([curvature != 0.0 for _, _, curvature in segments])[where["segment"]]
    d, half = where["d"], course.track_width / 2
    surface = np.full(d.shape, GRASS)
    surface[np.abs(d) <= half] = TRACK
    # curbs: track surface just outside the edges of the bends
    curb = bend & (np.abs(d) > half) & (np.abs(d) <= half + course.curb_width)
    surface[curb] = TRACK
    # sand on the hairpin track, short of the edges
    surface[hairpin & (np.abs(d) <= half - course.sand_margin)] = SAND
    surface[chicane & (np.abs(d) <= half)] = MUD
    return surface


@functools.lru_cache(maxsize=4)
def _build(course_json: str) -> dict:
    course = LoopCourseCfg(**json.loads(course_json))
    hs, vs = course.horizontal_scale, course.vertical_scale
    x_min, x_max, y_min, y_max = course.bounds()
    x = x_min + np.arange(round((x_max - x_min) / hs) + 1) * hs
    y = y_min + np.arange(round((y_max - y_min) / hs) + 1) * hs
    xx, yy = np.meshgrid(x, y, indexing="ij")
    vertex = _locate(course, xx, yy)
    vertex_surface = _classify(course, vertex)

    # heights: the obstacles on the track, the sand a bit lower and uneven
    rng = np.random.default_rng(course.seed)
    heights = np.zeros(xx.shape)
    sand = vertex_surface == SAND
    heights[sand] = -course.sand_depth + rng.uniform(0.0, course.sand_bumps, size=int(sand.sum()))
    # under the sand and the mud, the terrain mesh is a solid floor further down: nothing falls out of the world.
    # Along their edges it stays just under them, so no steep wall shows between them and the track or the grass
    soft = sand | (vertex_surface == MUD)
    floor_offset = np.where(binary_erosion(soft, iterations=3), course.floor_depth, 0.01) * soft
    half = course.track_width / 2 + course.obstacle_overhang
    for kind, start, length in course.obstacle_layout():
        u = vertex["s"] - start
        inside = (u >= 0.0) & (u < length) & (np.abs(vertex["d"]) <= half)
        heights[inside] = _obstacle(kind, u[inside], vertex["d"][inside] + half, length, course, rng)
        if kind == "pillars":
            # the track around the pillars stays track
            inside &= heights > 0.0
        vertex_surface[inside] = OBSTACLE

    # colors of the surfaces; the lines and the curbs are drawn on top by build_markings()
    colors = np.array([COLORS[s] for s in range(len(COLORS))])[vertex_surface]

    def height_field_mesh(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vertices, triangles = convert_height_field_to_mesh(
            np.rint(field / vs).astype(np.int16), hs, vs, course.slope_threshold
        )
        vertices[:, 0] += x_min
        vertices[:, 1] += y_min
        return vertices, triangles

    vertices, triangles = height_field_mesh(heights)
    vertex_colors = np.concatenate([colors.reshape(-1, 3), np.full((len(vertices), 1), 255)], axis=1).astype(np.uint8)

    # surface of every triangle: that of its grid cell center
    ny = len(y)
    cells = np.stack(np.divmod(triangles, ny), axis=-1).min(axis=1)
    cell_x = x_min + (cells[:, 0] + 0.5) * hs
    cell_y = y_min + (cells[:, 1] + 0.5) * hs
    cell_surface = _classify(course, _locate(course, cell_x, cell_y))
    # obstacles keep the track friction
    cell_surface[cell_surface == OBSTACLE] = TRACK

    def submesh(mask: np.ndarray) -> trimesh.Trimesh:
        mesh = trimesh.Trimesh(vertices=vertices, faces=triangles[mask], vertex_colors=vertex_colors, process=False)
        mesh.remove_unreferenced_vertices()
        return mesh

    # the terrain mesh covers everything, lowered under the sand and the mud
    floor_vertices, floor_triangles = height_field_mesh(heights - floor_offset)
    ground = trimesh.Trimesh(floor_vertices, floor_triangles, vertex_colors=vertex_colors, process=False)
    # flat grass around the ground, its top at z = 0, closed boxes so the terrain mesh has a volume
    inner = (x_max - x_min, y_max - y_min)
    border_width = 30.0
    center = ((x_min + x_max) / 2, (y_min + y_max) / 2, -0.5)
    border = trimesh.util.concatenate(
        make_border((inner[0] + 2 * border_width, inner[1] + 2 * border_width), inner, 1.0, center)
    )
    border.visual.vertex_colors = np.tile((*COLORS[GRASS], 255), (len(border.vertices), 1)).astype(np.uint8)
    return {
        "ground": trimesh.util.concatenate([ground, border]),
        "sand": submesh(cell_surface == SAND),
        "mud": submesh(cell_surface == MUD),
    }


def build_surfaces(course: LoopCourseCfg) -> dict[str, trimesh.Trimesh]:
    """Meshes of the ground (track, obstacles, grass), the sand and the mud; built once per course."""
    return _build(json.dumps(course.to_dict(), sort_keys=True, default=list))


def build_markings(course: LoopCourseCfg) -> trimesh.Trimesh:
    """Visual-only strips just above the ground: white track edges, red and white curbs in the bends and a checkered
    start line. Drawn as their own mesh, they keep sharp edges, which the 10 cm ground grid cannot."""
    half, lap, z = course.track_width / 2, course.lap_length(), 0.005
    vertices, faces, colors = [], [], []

    def strip(s0: float, s1: float, d0: float, d1: float, color, lift: float = 0.0):
        n = max(1, math.ceil((s1 - s0) / 0.1))
        s = np.linspace(s0, s1, n + 1)
        right = course.offset_points(s, np.full_like(s, d0))
        left = course.offset_points(s, np.full_like(s, d1))
        base = sum(len(v) for v in vertices)
        points = np.concatenate([right, left])
        vertices.append(np.column_stack([points, np.full(len(points), z + lift)]))
        i = np.arange(n)
        a, b = base + i, base + n + 1 + i
        faces.append(np.concatenate([np.stack([a, a + 1, b], 1), np.stack([b, a + 1, b + 1], 1)]))
        colors.append(np.tile((*color, 255), (len(points), 1)))

    # the obstacles have no lines on them; the pillars leave the track edges free
    blocked = [
        (start - 0.05, start + length + 0.05) for kind, start, length in course.obstacle_layout() if kind != "pillars"
    ]
    cuts = sorted(blocked)
    begin = 0.0
    for a, b in [*cuts, (lap, lap)]:
        if a > begin:
            for side in (-1, 1):
                # a little past the edge, over the soft color change from the track to the grass
                d0, d1 = sorted((side * (half - 0.1), side * (half + 0.05)))
                strip(begin, a, d0, d1, LINE_COLOR)
        begin = max(begin, b)

    # curbs in the bends, in 1 m blocks
    for s0, s1 in course.zones().values():
        edges = np.arange(np.ceil(s0), s1, 1.0)
        edges = np.unique(np.concatenate([[s0], edges, [s1]]))
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            color = CURB_RED if int(np.floor((a + b) / 2)) % 2 == 0 else LINE_COLOR
            for side in (-1, 1):
                d0, d1 = sorted((side * (half + 0.05), side * (half + course.curb_width)))
                strip(a, b, d0, d1, color)

    # checkered start (and finish) line
    cell = 0.25
    columns = round(course.track_width / cell)
    for row in range(2):
        for col in range(columns):
            color = CHECKER_DARK if (row + col) % 2 == 0 else LINE_COLOR
            strip(row * cell, (row + 1) * cell, -half + col * cell, -half + (col + 1) * cell, color, lift=0.001)

    return trimesh.Trimesh(
        np.concatenate(vertices),
        np.concatenate(faces),
        vertex_colors=np.concatenate(colors).astype(np.uint8),
        process=False,
    )


def _obstacle(kind: str, u: np.ndarray, v: np.ndarray, length: float, course: LoopCourseCfg, rng) -> np.ndarray:
    """Heights [m] of an obstacle at ``u`` along the track from its start and ``v`` across it, from one side."""
    d = course.difficulty

    def lerp(value_range: tuple[float, float]) -> float:
        return value_range[0] + d * (value_range[1] - value_range[0])

    if kind == "rough":
        # random heights on the height-field grid, as the training "random_rough" terrain
        levels = np.arange(course.rough_noise_range[0], course.rough_noise_range[1] + 1e-6, course.rough_noise_step)
        return rng.choice(levels, size=u.shape)
    if kind in ("stairs_up", "stairs_down"):
        # up (or down) stair_count steps, a platform, and back to the ground
        step = lerp(course.stair_height_range)
        up = np.minimum(np.floor(u / course.stair_width) + 1, course.stair_count)
        down = np.minimum(np.floor((length - u) / course.stair_width) + 1, course.stair_count)
        heights = np.minimum(up, down) * step
        return heights if kind == "stairs_up" else -heights
    if kind == "boxes":
        # square cells of random heights, as the training "boxes" terrain
        height = lerp(course.box_height_range)
        columns = int(np.ceil((course.track_width + 2 * course.obstacle_overhang) / course.box_size)) + 1
        cells = rng.uniform(-height, height, size=(course.box_count, columns))
        iu = np.minimum((u / course.box_size).astype(int), course.box_count - 1)
        iv = np.clip((v / course.box_size).astype(int), 0, columns - 1)
        return cells[iu, iv]
    if kind == "slope":
        # a ramp up, a platform and a ramp down
        slope = lerp(course.slope_range)
        return slope * np.minimum(np.minimum(u, length - u), course.slope_length)
    if kind == "wave":
        # rolling bumps across the track
        amplitude = lerp(course.wave_amplitude_range)
        return amplitude * 0.5 * (1.0 - np.cos(2 * np.pi * u / course.wave_length))
    if kind == "pillars":
        # rows of square pillars on the flat track, each row centered on it but those with a pillar on the center line
        d = v - (course.track_width / 2 + course.obstacle_overhang)
        size, pitch = course.pillar_size, course.pillar_size + course.pillar_gap
        heights = np.zeros_like(u)
        odd_rows = 0
        for row, count in enumerate(course.pillar_rows):
            near_row = np.abs(u - size / 2 - row * course.pillar_row_spacing) < size / 2
            # off the center line, alternately to the left and to the right
            shift = 0.0
            if count % 2 == 1:
                shift = course.pillar_offset * (1 if odd_rows % 2 == 0 else -1)
                odd_rows += 1
            for k in range(count):
                center = (k - (count - 1) / 2) * pitch + shift
                heights[near_row & (np.abs(d - center) < size / 2)] = course.pillar_height
        return heights
    if kind == "lift":
        # the pit of the moving slab, spawned by the race environment
        return np.full_like(u, -course.lift_pit_depth)
    raise ValueError(f"Unknown obstacle '{kind}'.")


class LoopTerrainGenerator:
    """Terrain mesh of the loop course: track, obstacles and grass; the sand and the mud are left out."""

    def __init__(self, cfg: LoopTerrainGeneratorCfg, device: str = "cpu"):
        self.cfg = cfg
        self.device = device
        if cfg.course.num_lanes is None:
            raise ValueError("LoopCourseCfg.num_lanes must be set before the terrain is generated.")
        self.terrain_mesh = build_surfaces(cfg.course)["ground"]
        self.terrain_origins = np.zeros((1, 1, 3))
        self.flat_patches = {}


@configclass
class LoopTerrainGeneratorCfg:
    """Configuration of :class:`LoopTerrainGenerator`."""

    class_type: type = LoopTerrainGenerator

    course: LoopCourseCfg = LoopCourseCfg()
    """Course geometry. The race environment replaces it with its own :attr:`course`."""

    sub_terrains: dict = {}
    """Empty: the terrain importer reads it to decide on height-field collision, which this terrain does not use."""
