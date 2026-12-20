# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sand, mud, track markings, guard rails and the start gantry of the loop course.

The sand of the hairpin and the mud of the chicane are static colliders with their own physics material: lower
friction, and a softer contact (MuJoCo ``solref``). They carry a higher MuJoCo ``priority`` than the robot, so their
friction and softness are the ones used where a foot touches them. The gantry is visual-only and stays
:attr:`LoopTrackCfg.clearance` above the track, out of the height scan.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sim.utils import clone, get_current_stage
from isaaclab.utils import configclass

from .loop_course import LoopCourseCfg
from .loop_terrain import build_markings, build_surfaces
from .race_track import BLACK, GRAY, RED, WHITE, _Builder, add_fence

# colors of the lift slabs, alternating along a row
LIFT_COLORS = ((0.95, 0.7, 0.1), (0.95, 0.45, 0.1))

if TYPE_CHECKING:
    from pxr import Usd


def _spawn_mesh(stage: Usd.Stage, path: str, mesh) -> Usd.Prim:
    """A triangle mesh colored per vertex, visual-only."""
    from pxr import Gf, UsdGeom, Vt  # noqa: PLC0415

    usd_mesh = UsdGeom.Mesh.Define(stage, path)
    usd_mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in np.asarray(mesh.vertices, dtype=float).tolist()]))
    usd_mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(mesh.faces)))
    usd_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(np.asarray(mesh.faces).ravel().tolist()))
    usd_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    colors = np.asarray(mesh.visual.vertex_colors)[:, :3] / 255.0
    primvar = usd_mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
    primvar.Set(Vt.Vec3fArray([Gf.Vec3f(*c) for c in colors.tolist()]))
    return usd_mesh.GetPrim()


def _spawn_surface(stage: Usd.Stage, path: str, mesh, friction: float, solref: tuple[float, float]):
    """One static triangle-mesh collider with its own friction and contact softness, colored per vertex."""
    from pxr import UsdPhysics  # noqa: PLC0415

    from isaaclab_newton.sim.schemas import MujocoCollisionCfg, apply_mujoco_collision  # noqa: PLC0415

    prim = _spawn_mesh(stage, path, mesh)
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set(UsdPhysics.Tokens.none)

    material_path = f"{path}_material"
    material_cfg = sim_utils.RigidBodyMaterialCfg(
        static_friction=friction, dynamic_friction=friction, restitution=0.0, friction_combine_mode="min"
    )
    material_cfg.func(material_path, material_cfg)
    sim_utils.bind_physics_material(path, material_path, stage=stage)
    apply_mujoco_collision(MujocoCollisionCfg(priority=1, solref=solref), path, stage=stage)


def _spawn_solid_floor(stage: Usd.Stage, root: str, cfg: LoopTrackCfg, holes: list[tuple[float, ...]]):
    """Invisible solid boxes under the ground mesh, which has no thickness.

    A limb pushed through a triangle mesh is pushed on downwards, and the robot sinks under the ground; the boxes stop
    it from below. Their top is just under the track, and lower under the sand, the mud and the lift pits (``holes``:
    x0, y0, x1, y1 and the top there), where the ground lies lower. Colliders only, with the ``guide`` purpose: not
    drawn, and below the surface the height scan sees.
    """
    from pxr import Gf, UsdGeom, UsdPhysics  # noqa: PLC0415

    course = cfg.course
    x_min, x_max, y_min, y_max = course.bounds()
    m = cfg.floor_margin
    # grid of the hole edges; one box per column of cells with the same top
    xs = sorted({x_min - m, x_max + m, *(v for h in holes for v in (h[0], h[2]))})
    ys = sorted({y_min - m, y_max + m, *(v for h in holes for v in (h[1], h[3]))})
    material_path = f"{root}/SolidFloor_material"
    material_cfg = sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.0)
    material_cfg.func(material_path, material_cfg)
    count = 0
    for x0, x1 in itertools.pairwise(xs):
        tops = []
        for y0, y1 in itertools.pairwise(ys):
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            top = min((h[4] for h in holes if h[0] <= cx <= h[2] and h[1] <= cy <= h[3]), default=cfg.floor_top)
            tops.append((y0, y1, top))
        # merge neighboring cells of the same top
        merged = [list(tops[0])]
        for y0, y1, top in tops[1:]:
            if top == merged[-1][2]:
                merged[-1][1] = y1
            else:
                merged.append([y0, y1, top])
        for y0, y1, top in merged:
            path = f"{root}/SolidFloor/box_{count}"
            count += 1
            cube = UsdGeom.Cube.Define(stage, path)
            cube.CreateSizeAttr(1.0)
            cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
            xform = UsdGeom.Xformable(cube)
            xform.AddTranslateOp().Set(Gf.Vec3d((x0 + x1) / 2, (y0 + y1) / 2, top - cfg.floor_thickness / 2))
            xform.AddScaleOp().Set(Gf.Vec3f(x1 - x0, y1 - y0, cfg.floor_thickness))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            sim_utils.bind_physics_material(path, material_path, stage=stage)


def _lift_corners(lift: dict[str, float]) -> np.ndarray:
    """The four corners (x, y) of a slab's part of a lift pit [m]."""
    c, s = math.cos(lift["yaw"]), math.sin(lift["yaw"])
    half = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * (lift["length"] / 2, lift["width"] / 2)
    return np.array([lift["x"], lift["y"]]) + half @ np.array([[c, s], [-s, c]])


def lift_cfg(course: LoopCourseCfg, index: int) -> RigidObjectCfg:
    """Slab ``index`` of the lifts: a kinematic box in every environment, moved by the race environment."""
    lift = course.lifts()[index]
    c, s = math.cos(lift["yaw"]), math.sin(lift["yaw"])
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Lift_{index}",
        spawn=sim_utils.CuboidCfg(
            size=(lift["slab_length"], lift["width"] - 2 * course.lift_gap, course.lift_thickness),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=LIFT_COLORS[index % len(LIFT_COLORS)]),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(lift["x"] + c * lift["offset"], lift["y"] + s * lift["offset"], -course.lift_thickness / 2),
            rot=(0.0, 0.0, math.sin(lift["yaw"] / 2), math.cos(lift["yaw"] / 2)),
        ),
    )


def _spawn_fences(stage: Usd.Stage, root: str, cfg: LoopTrackCfg):
    """Guard rails inside and outside the loop, in straight pieces along the bends."""
    for i, (x, y, yaw, length) in enumerate(cfg.course.rail_pieces(cfg.fence_length)):
        orientation = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
        add_fence(stage, f"{root}/Fences/fence_{i}", length, (x, y, 0.0), orientation)


def _spawn_gantry(builder: _Builder, cfg: LoopTrackCfg):
    """START / FINISH gantry over the start line, with a checkered banner."""
    course = cfg.course
    x = course.start_x
    half_span = course.track_width / 2 + cfg.post_margin
    pixel = cfg.banner_pixel
    text = "FINISH"
    columns = 6 * len(text) - 1
    banner_height = 11 * pixel
    beam_z = cfg.clearance + banner_height + 0.25
    post_height = beam_z + 0.25
    for side in (-1, 1):
        builder.box("Gantry", GRAY, (x, side * half_span, post_height / 2), (0.3, 0.3, post_height))
        builder.box("Gantry", GRAY, (x, side * half_span, 0.15), (0.8, 0.8, 0.3))
    builder.box("Gantry", GRAY, (x, 0.0, beam_z), (0.35, 2 * half_span + 0.3, 0.45))
    width = (columns + 4) * pixel
    banner_z = beam_z - 0.225 - banner_height / 2
    builder.box("Banner", WHITE, (x, 0.0, banner_z), (0.06, width, banner_height))
    for z in (banner_z + 4.75 * pixel, banner_z - 4.75 * pixel):
        builder.checkers("Banner", (BLACK, WHITE), (x - 0.04, 0.0, z), (0.03, width, 1.5 * pixel), 0.75 * pixel, "x")
    builder.text("Banner", RED, text, x - 0.03 - pixel / 4, 0.0, banner_z + 3.5 * pixel, pixel)


@clone
def spawn_loop_track(
    prim_path: str,
    cfg: LoopTrackCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn the sand, the mud, the markings, the guard rails and the start gantry under ``prim_path``."""
    if cfg.course.num_lanes is None:
        raise ValueError("LoopCourseCfg.num_lanes must be set before the scene is created.")
    stage = get_current_stage()
    root = sim_utils.create_prim(prim_path, "Xform", translation=translation, orientation=orientation, stage=stage)
    course = cfg.course
    surfaces = build_surfaces(course)
    if cfg.solid_floor:
        soft_top = cfg.floor_top - course.sand_depth - course.floor_depth - 0.03
        holes = [
            (
                *(surfaces[k].bounds[0][:2] - cfg.floor_margin),
                *(surfaces[k].bounds[1][:2] + cfg.floor_margin),
                soft_top,
            )
            for k in ("sand", "mud")
            if len(surfaces[k].faces)
        ]
        for lift in course.lifts():
            corners = _lift_corners(lift)
            holes.append(
                (
                    *(corners.min(axis=0) - cfg.floor_margin),
                    *(corners.max(axis=0) + cfg.floor_margin),
                    cfg.floor_top - course.lift_pit_depth - 0.03,
                )
            )
        _spawn_solid_floor(stage, prim_path, cfg, holes)
    if len(surfaces["sand"].faces):
        _spawn_surface(stage, f"{prim_path}/Sand", surfaces["sand"], course.sand_friction, course.sand_solref)
    if len(surfaces["mud"].faces):
        _spawn_surface(stage, f"{prim_path}/Mud", surfaces["mud"], course.mud_friction, course.mud_solref)
    _spawn_mesh(stage, f"{prim_path}/Markings", build_markings(course))
    if cfg.fences:
        _spawn_fences(stage, prim_path, cfg)
    if cfg.gantry:
        _spawn_gantry(_Builder(stage, prim_path), cfg)
    return root


@configclass
class LoopTrackCfg(sim_utils.SpawnerCfg):
    """Sand, mud, guard rails and decorations of the loop course."""

    func: Callable = spawn_loop_track

    course: LoopCourseCfg = LoopCourseCfg()
    """Course geometry. The race environment replaces it with its own :attr:`course`."""

    fences: bool = True
    """Guard rails along both sides of the track."""

    solid_floor: bool = True
    """Invisible solid boxes under the ground mesh, so a robot that falls hard does not sink through it."""

    floor_top: float = -0.01
    """Top of the solid floor under the track [m]: just below it, so walking robots touch only the ground mesh.
    Under the sand and the mud it lies lower, below the floor of the terrain mesh there."""

    floor_thickness: float = 1.0
    """Thickness of the solid floor [m]."""

    floor_margin: float = 0.2
    """The solid floor reaches this far past the course bounds, and its low parts this far past the sand and the
    mud [m]."""

    fence_length: float = 2.786
    """Longest guard-rail piece [m]; the rails along the bends are cut into shorter pieces."""

    gantry: bool = True
    """Draw the gantry over the start line."""

    clearance: float = 2.6
    """Free height above the track under the gantry [m]."""

    post_margin: float = 1.3
    """Distance from the track edges to the gantry posts, outside the guard rails [m]."""

    banner_pixel: float = 0.12
    """Size of one letter pixel on the banner [m]."""
