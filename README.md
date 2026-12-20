# Miislab_humanoid_gait_race

An installable downstream Isaac Lab task package with a standard uv `src` layout.

The registered tasks are:
- `Miislab-Humanoid-Gait-Race-G1-Direct-v1`: velocity-tracking locomotion on rough terrain, used for training
- `Miislab-Humanoid-Gait-Rl-G1-Race-Final-Test`: final test course, one lap of a loop with bends, sand, mud and obstacles, see [Race](#race)
- `Miislab-Humanoid-Gait-Rl-G1-Race-Final-V1` / `-V2` / `-V3`: final race courses, easy / medium / hard, each its own shape
- `Miislab-Humanoid-Gait-Rl-G1-Race-Final-Straight`: the former final, 100 m straight with obstacles
- `Miislab-Humanoid-Gait-Rl-G1-Race-Midterm`: 100 m straight, flat
- `Miislab-Humanoid-Gait-Rl-G1-Race-Midterm-Plus`: 100 m straight, rough ground (bumps up to 20 cm), no stairs

## Installation

Tested on Ubuntu with an NVIDIA RTX 4080 (driver 580), uv 0.13 and Python 3.12. The project expects an Isaac Lab
v3.0.0 checkout two directories up, at `../../isaac/IsaacLab-3.0.0` (see `[tool.uv.sources]` in `pyproject.toml`), so
the commands below use `~/isaac` and `~/codes`. Run them in order on a new machine:

```bash
# 1. uv (skip if `uv --version` already works), then open a new shell or source the env file it prints
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Isaac Lab v3.0.0, next to this project
mkdir -p ~/isaac ~/codes
git clone --branch v3.0.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git ~/isaac/IsaacLab-3.0.0

# 3. this project
git clone <this-repo-url> ~/codes/Miislab_humanoid_gait_race
cd ~/codes/Miislab_humanoid_gait_race

# 4. the environment: Python 3.12, Isaac Lab, Newton, Isaac Sim and skrl, as pinned in uv.lock
uv sync --locked

# 5. check: the three tasks are registered
uv run pytest
uv run isaaclab list_envs

# 6. the checkpoints to race go in models/ (git-ignored), then race
mkdir -p models
cp /path/to/*.pt models/
# write schedules/schedule.json (see Race), then
uv run python scripts/race.py --viz kit
```

- First `uv sync` downloads several GB
- `OMNI_KIT_ACCEPT_EULA=YES` skips the EULA prompt
- Isaac Lab elsewhere: edit `[tool.uv.sources]`, then `uv lock`

## Race

One G1 per checkpoint. Name label above each robot = checkpoint file name.

| Task (`--task`) | Track | Time limit |
| --- | --- | --- |
| `final` / `final-test` (default) | loop, 137 m per lap, see below | 200 s |
| `final-v1` | easy: 5 left bends incl. a right-angle corner (R 2 m), 130 m, obstacles over half the lap, difficulty 0.4 | 200 s |
| `final-v2` | medium: 7 bends (R 2-3.5 m) incl. a right-angle corner and a right-hand S bend in mud, 2 lift slabs (±0.15 m), 132 m, difficulty 0.6 | 200 s |
| `final-v3` | hard: 10 tight bends (R 2.5-3 m), 3 to the right, 3 lift slabs (±0.3 m), 169 m, difficulty 1.0 | 250 s |
| `final-straight` | 100 m straight: rough, stairs up, boxes, stairs down, slope | 60 s |
| `midterm` | 100 m straight, flat | 60 s |
| `midterm-plus` | 100 m straight, rough all the way (bumps 2-20 cm), no stairs | 60 s |

### Final: loop course (`final-test`)

```
 ┌─────── S chicane (mud) ←── boxes ← stair bridge ← rough ←──── top straight ────┐
 │ square end: 2 right-angle corners (R 2.5 m)                hairpin R 6 m (sand)
 └─ start/finish ─→ slope hill ─→ waves ─→ pillar forest ─ bottom straight ──────┘
```

Full terrain details for students: [Area_Info.md](Area_Info.md)

- Run counterclockwise, one lap (`--laps`); start and finish on the same line
- All robots share one track and start side by side; they do not collide (they pass through each other)
- Guard rails on both sides, 0.55 m outside the track; the obstacles reach up to them
- Steering: yaw-rate command = bend curvature × speed + heading error to a point 1.5 m ahead on the center line
  (stiffness 1.0, clamped to ±1 rad/s); forward command 1.0 m/s, 0.5 m/s in the pillar forest
- Progress and DNF distance are measured along the center line

| Surface | Where | Height scan sees | Physics |
| --- | --- | --- | --- |
| Track | everywhere else | flat | friction 1.0 |
| Sand | hairpin, on the track | 3 cm lower, 0-4 cm uneven | friction 0.5, softer contact |
| Mud | S chicane | flat | friction 0.3, softer contact |
| Obstacles | straights | geometry | difficulty 0.4; rough, boxes and waves higher than training |
| Pillar forest | bottom straight | rows of 2-1-2 pillars, 0.3 m square, 1.2 m tall; a single pillar 0.3 m off the center line, alternately left and right | gaps 1 m, rows 2 m apart; forward command 0.5 m/s, the yaw command does not steer around them |
| Lift (V2, V3) | a straight | each slab where it is now | 2 (V2) or 3 (V3) slabs in a row across the track, 2 m long each, rising and sinking all race long (2 s period), neighbors alternating; flush when the race starts |

What to train for: yaw-rate tracking while walking (bends need ±0.17-0.4 rad/s, corrections up to ±1), low
friction (0.3-1.0) and soft ground, which the height scan cannot see, and the training obstacles.

### Schedule (`schedules/schedule.json`)

```json
{
  "task": "midterm",
  "lanes": 3,
  "rounds": [
    [
      ["a", "b", "c"],
      ["d", "e"]
    ],
    [
      []
    ]
  ]
}
```

- `rounds`: list of rounds → each round a list of groups → each group the checkpoints racing together
- Names map to `models/<name>.pt` (`a` or `a.pt`); a name with a folder is a path
- Numbered automatically: `Round 1 - Group 1`, `Round 1 - Group 2`, ...
- `[]` or `""` = not filled in yet; winners are written in by hand
- `lanes`: number of lanes; a bigger group wins. Fixed at startup
- Editable while running: saved changes load on the next `N` / `R`. `task` and `lanes` need a restart

### Run

```bash
uv run python scripts/race.py --viz kit
uv run python scripts/race.py --schedule schedules/schedule-plus.json --viz kit
```

| Key | Action |
| --- | --- |
| `Enter` | start (not `S`: `W` `A` `S` `D` move the camera) |
| `N` | next group (during a race: stop and score now) |
| `R` | race the current group again; new result overwrites the old |
| `F` | follow camera ↔ free camera |

- 60 s per race, then scored: finishers by time, others by distance
- Race window: group, clock, next key, camera mode, ranking
- Results: `results/<date>-<time>/round_<n>/group_<m>.txt`

```text
Round 1 - Group 1
  🥇  1.  pon             lane 0   112.97 s
     DNF  jasper          lane 2   77.6 m reached
```

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--schedule` | `schedules/schedule.json` | schedule file |
| `--lanes` | schedule's `lanes` | number of lanes |
| `--models_dir` | `models` | folder for bare names |
| `--results_dir` | `results` | results folder |
| `--auto` | off | no keys, races run back to back |
| `--task` | schedule's `task`, else `final` | `final` (= `final-test`) / `final-v1` / `final-v2` / `final-v3` / `final-straight` / `midterm` / `midterm-plus` |
| `--time_limit` | per task | seconds per race |
| `--laps` | 1 | laps of the loop (final) |
| `--speed` | 1.0 | forward command [m/s] |
| `--corner_speed` | off | forward command in the right-angle corners [m/s] (final) |
| `--pillar_speed` | 0.5 | forward command in the pillar forest [m/s] (final) |
| `--difficulty` | 0.4 | obstacle difficulty 0-1 |
| `--obstacles` | per task | obstacle list; empty = flat (straight tracks) |
| `--course_seed` | 0 | seed of rough ground and boxes |
| `--track_length` | 100 | [m] (straight tracks) |
| `--lane_width` | 3.0 | [m] (straight tracks) |
| `--fixed_camera` | off | start with the free camera |

### Rules

- Same command for every robot: 1.0 m/s forward; straight tracks: heading straight at the finish, loop: along the
  center line
- Start: 0.5 m behind the line, facing the finish (straight: lane center, loop: side by side)
- Facing away: no forward command, turns back in place (straight: > 90°, loop: > 180°, or > 60° within 0.8 m of a
  rail)
- Falling does not end the race; the robot may get up (`out_on_fall = True` to disqualify)
- Simulation blow-up (NaN) = out
- Guard rails are invisible to the height scan; they only block
- All checkpoints must share this task's network shape

## Run the tasks

Replace the placeholders below with a task listed above and a selected RL library.

```bash
# List this project's environments and their available presets
uv run isaaclab list_envs --show_presets

# Exercise an environment without a trained policy
uv run isaaclab zero_agent --task <TASK_NAME> --num_envs 16
uv run isaaclab random_agent --task <TASK_NAME> --num_envs 16

# Train and play
uv run isaaclab train --rl_library <RL_LIBRARY> --task <TASK_NAME>
uv run isaaclab play --rl_library <RL_LIBRARY> --task <TASK_NAME> --checkpoint latest

# Distributed training
uv run isaaclab train_multigpu --rl_library <RL_LIBRARY> --task <TASK_NAME> --num_gpus 2

# Benchmark startup, runtime, training, or play
uv run isaaclab benchmark runtime --task <TASK_NAME> --num_envs 16 --num_steps 1000
uv run isaaclab benchmark training --rl_library <RL_LIBRARY> --task <TASK_NAME> --max_iterations 10
```

Use `physics=<PRESET>` to select one of the presets shown by `isaaclab list_envs`.

## Project structure

Task families live in `src/Miislab_humanoid_gait_race/tasks`. Within a manager-based family, task-wide MDP terms live in `mdp`, while
robot-specific scenes, registrations, and agent configurations live in `config/g1`. Add another robot by
creating a sibling of `config/g1`; add another task by creating a sibling task-family directory.

## Project assets

Keep project-owned USD files and related data under `src/Miislab_humanoid_gait_race/assets/data`. The asset module exposes a
stable path that works from an editable checkout and an installed wheel:

```python
from Miislab_humanoid_gait_race.assets import MIISLAB_HUMANOID_GAIT_RACE_ASSETS_DIR

robot_usd_path = MIISLAB_HUMANOID_GAIT_RACE_ASSETS_DIR / "robots" / "my_robot.usd"
```

Keep asset configuration in the `Miislab_humanoid_gait_race.assets` package and pass `str(robot_usd_path)` to configuration fields that
expect a string. USD files are configured for Git LFS by the project's `.gitattributes`; install Git LFS before adding
large binary assets.

## Development

Run the registration test and code-quality checks through the project environment:

```bash
uv run pytest
uv run pre-commit run --all-files
```

The test helpers under `source/isaaclab_tasks/test` in the Isaac Lab repository are not part of the installed
`isaaclab_tasks` package. Keep test fixtures in this project and use public Isaac Lab APIs. If you copy
`env_test_utils.py`, it becomes vendored code whose upstream changes you must track.

To configure VS Code or Cursor, run the `setup_python_env` task or invoke its command directly:

```bash
uv run isaaclab --editor
```

The setup command selects the active interpreter and writes a git-ignored `pyrightconfig.json`. The resulting
configuration inherits the project's checked-in Pyright settings and adds the Isaac Sim extensions, project `src` root,
and any Isaac Lab packages discovered in the active Python environment. This supports both Pylance in VS Code and
basedpyright in Cursor.

In VS Code, use Pylance and select the interpreter that ran the setup command. In Cursor, install the
[basedpyright extension](https://marketplace.visualstudio.com/items?itemName=detachhead.basedpyright) instead of
Pylance, select the same interpreter, and reload the window. Both language servers read `pyrightconfig.json`.

When using the `isaacsim` extra, include it while generating the editor configuration so the command can discover the
Isaac Sim installation:

```bash
uv run --extra isaacsim isaaclab --editor
```

For an Isaac Sim binaries installation that is not available in the project environment, provide its path explicitly:

```bash
# Linux
uv run isaaclab --editor --isaac_path <isaac-sim-path>

# Windows
uv run isaaclab --editor --isaac_path <isaac-sim-path>
```

## Troubleshooting

If Pylance or basedpyright cannot resolve modules, confirm that the selected interpreter matches the one used to run the
setup command, then reload the editor window. To add a missing extension or reduce indexing memory, edit the `extraPaths`
array in the root `pyrightconfig.json`; remove simulator extension directories that the project does not use.
