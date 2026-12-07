# 期末賽道地形資訊

期末比賽場地是一條封閉環形賽道，跑一圈。這份文件介紹場上的地形、比賽當天可能調整的參數，以及怎麼自己建立訓練環境。

![賽道總覽](docs/area_info/overview.jpg)

## 賽道總覽

```
 ┌─────── S 彎 (泥巴) ←── 箱子區 ← 樓梯橋 ← 凹凸地 ←──── 上直道 ────┐
 │ 方角端：2 個直角彎                                      髮夾彎 (沙)
 └─ 起終點 ─→ 斜坡丘 ─→ 波浪地 ─→ 柱子林 ──── 下直道 ─────────────┘
```

| 項目 | 內容 |
| --- | --- |
| 一圈長度 | 約 137 m（沿中心線） |
| 方向 | 逆時針，大多是左轉（S 彎中段右轉） |
| 跑道寬 | 3 m，兩側有圍欄 |
| 起點 | 起跑線後方，面向前方，多台並排 |
| 終點 | 跑完一圈回到起跑線 |

沿途順序：起終點 → 斜坡丘 → 波浪地 → 柱子林 → 髮夾彎（沙）→ 凹凸地 → 樓梯橋 → 箱子區 → S 彎（泥巴）→ 兩個直角彎 → 終點。

## 地形介紹

### 起終點

![起終點](docs/area_info/start.jpg)

黑白格子是起跑線，也是終點線。頭上的拱門不會擋到機器人，height scan 也看不到。

### 斜坡丘

![斜坡丘](docs/area_info/slope.jpg)

先上坡，經過一段平台，再下坡。

### 波浪地

![波浪地](docs/area_info/wave.jpg)

連續幾個平滑的起伏，橫跨整條跑道。

### 柱子林

![柱子林](docs/area_info/pillars.jpg)

三排方柱，排列是 2 根、1 根、2 根，交錯擋在跑道上，要從柱子之間蛇行穿過去。

- 進柱子林前，前進速度指令會降低，到出柱子林為止。
- 轉向指令仍然沿著中心線，不會幫你避開柱子，要靠 height scan 自己看到柱子再繞開。
- height scan 只看得到身體前方約 0.8 m，柱子出現在 scan 裡時已經很近，要及早反應。
- 撞上柱子不會出局，但會被擋住，繞不過去就停在那裡。

### 髮夾彎（沙地）

![髮夾彎與沙地](docs/area_info/hairpin_sand.jpg)

左轉 180° 的大彎，路面鋪沙。沙比跑道滑、稍軟，表面有一點不平。

### 凹凸地

![凹凸地](docs/area_info/rough.jpg)

每 10 cm 一格的隨機高低，跟訓練地形的 random_rough 類似，但起伏更大。

### 樓梯橋

![樓梯橋](docs/area_info/stairs.jpg)

上幾階樓梯，經過平台，再下幾階。

### 箱子區

![箱子區](docs/area_info/boxes.jpg)

方格箱子，每格高低隨機，跟訓練地形的 boxes 類似，但高低差更大。

### S 彎（泥巴）

![S 彎與泥巴](docs/area_info/chicane_mud.jpg)

左、右、左連續轉彎，路面是泥巴。泥巴比沙更滑，height scan 看起來跟一般跑道一樣平，進彎前沒有預警。

### 方角端（兩個直角彎）

![方角端](docs/area_info/square_end.jpg)

左轉 90°、一小段直道、再左轉 90°，是全場最急的彎。

## 比賽當天可能調整的參數

| 地形 | 可能調整 |
| --- | --- |
| 斜坡丘 | 坡度、平台高度 |
| 波浪地 | 起伏高度 |
| 柱子林 | 柱子大小、柱子間距、排距、區段內的前進速度 |
| 凹凸地 | 高低差、隨機排列 |
| 樓梯橋 | 每階高度 |
| 箱子區 | 高低差、隨機排列 |
| 沙地 | 摩擦力、軟硬、表面起伏 |
| 泥巴 | 摩擦力、軟硬 |
| 整場 | 前進速度指令、時限、圈數 |

賽道形狀和障礙物順序不變。

## 圍欄與標示

- 跑道兩側全程都有圍欄，障礙物一路延伸到圍欄邊。
- **height scan 看不到圍欄**，圍欄只會擋住機器人。被甩出跑道的機器人容易卡在圍欄邊。
- 彎道的紅白路緣和白邊線只是顏色，跟路面一樣平。

## 比賽指令

每台機器人收到同樣的指令：

- **前進速度**：固定值，彎道不減速；只有柱子林區段會降低。
- **側向速度**：0。
- **轉向角速度**：彎道曲率 × 速度，加上朝向修正（朝中心線前方 1.5 m 的點），限制在 ±1 rad/s。
- **原地轉向**：機器人朝向偏太多，或靠近圍欄又偏離方向時，前進指令變成 0，只給轉向，轉回來再繼續前進。

## 規則

- 跌倒不會出局，可以自己站起來繼續跑。
- 模擬爆掉（NaN）算出局。
- 機器人之間不會碰撞，會直接穿過去。
- 完賽的照時間排名，沒完賽的照沿中心線跑的距離排名。

## 自己建立訓練環境

在你們的訓練專案 `Miislab_humanoid_gait_RL` 裡改，訓練任務是 `Miislab-Humanoid-Gait-Rl-G1-Direct-v1`，檔案都在
`src/Miislab_humanoid_gait_RL/tasks/humanoid_gait_rl_direct/config/g1/`：

| 想改的東西 | 檔案 | 位置 |
| --- | --- | --- |
| 訓練地形（種類、高度、比例） | `env_cfg.py` | `HumanoidGaitRlSceneCfg.terrain.terrain_generator` |
| 地面摩擦力 | `env_cfg.py` | `terrain.physics_material`、`sim.physics_material` |
| 速度指令範圍、換指令的間隔 | `env_cfg.py` | `lin_vel_x_range`、`resampling_command_time` |
| 轉向指令的產生方式 | `env.py` | `_resample_commands`、`_update_yaw_rate_command` |
| 每台機器人隨機摩擦力（沙地、泥巴） | `env.py` | `_reset_idx`，見[改摩擦力](#改摩擦力沙地泥巴) |
| 獎勵項目和權重 | `rewards.py` | `RewardsCfg` |
| PPO 超參數 | `agents/skrl_ppo_cfg.yaml` | |

- **不能改**：`action_space = 37`、`observation_space = 310`、觀測的內容和順序、網路大小（`layers: [512, 256, 128]`）。比賽會用同樣的觀測載入你的模型，改了就跑不了。

### env_cfg.py 的結構

`env_cfg.py` 由上到下分成這幾區，新增地形只動標了 ① ② 的地方：

```
env_cfg.py
├─ import 區                               最後一行是 from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
│                                          ① 在這行下面新增你的地形設定 MY_TERRAINS_CFG
├─ HumanoidGaitRlPhysicsCfg                物理引擎設定，不用動
├─ HumanoidGaitRlSceneCfg                  場景
│   ├─ terrain                             地形
│   │   ├─ terrain_generator               ② 改成 MY_TERRAINS_CFG（原本是 ROUGH_TERRAINS_CFG）
│   │   ├─ max_init_terrain_level          一開始最難放到第幾級
│   │   └─ physics_material                地面摩擦力
│   └─ robot / height_scanner / contact_forces / sky_light    機器人和感測器，不要動
└─ HumanoidGaitRlEnvCfg                    訓練設定
    ├─ action_space / observation_space    不能改
    ├─ lin_vel_x_range、resampling_command_time …            指令
    ├─ reset_pose_range                    出生位置
    ├─ terrain_curriculum                  走得好就升級到更難的地形
    ├─ rewards                             獎勵，細節在 rewards.py
    └─ play_mode()                         play 時把地形縮成 5 x 5
```

### 新增地形的步驟

**① 在 import 區下面加上地形設定**

```python
import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg

MY_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),          # 每格地形 8 m x 8 m
    border_width=20.0,
    num_rows=10,              # 難度分 10 級（一列一級）
    num_cols=20,              # 每級 20 格，依 proportion 分給各種地形
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        **ROUGH_TERRAINS_CFG.sub_terrains,   # 保留原本的樓梯、斜坡、箱子、凹凸地
        # 在這裡加上下面「各地形寫法」的程式碼；名字跟原本的一樣就會覆蓋掉原本的
    },
)
```

**② 換掉預設地形**：`HumanoidGaitRlSceneCfg` 裡改成 `terrain_generator=MY_TERRAINS_CFG,`

**③ 看看長怎樣，再訓練**

```bash
uv run isaaclab zero_agent --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1 --num_envs 16
uv run isaaclab train --rl_library skrl --task Miislab-Humanoid-Gait-Rl-G1-Direct-v1
```

### 各地形寫法

每段程式碼都是 `sub_terrains={...}` 裡的一項，數值只是範例。共通的參數：

- `proportion`：這種地形佔多少格，總和不用剛好是 1，會自動換算成比例。
- 名字：樓梯、斜坡、凹凸地、箱子用原本的名字（`pyramid_stairs`、`pyramid_stairs_inv`、`hf_pyramid_slope`、`hf_pyramid_slope_inv`、`random_rough`、`boxes`），會覆蓋原本的設定；新地形自己取名字。
- 範圍參數 `(a, b)`：難度 0 用 a，難度 1 用 b，中間依難度內插。
- `platform_width`：中間平台的寬度，機器人從這裡出生。
- `border_width`：地形格子邊緣留平的寬度。

**樓梯（上樓梯 / 下樓梯）**

```python
"pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
    proportion=0.2, step_height_range=(0.05, 0.23), step_width=0.3, platform_width=3.0, border_width=1.0
),
"pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
    proportion=0.2, step_height_range=(0.05, 0.23), step_width=0.3, platform_width=3.0, border_width=1.0
),
```

- `step_height_range`：每階高度，依難度。
- `step_width`：每階深度。

**斜坡（上坡 / 下坡）**

```python
"hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
    proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
),
"hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
    proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
),
```

- `slope_range`：坡度（高 / 長），依難度。

**凹凸地**

```python
"random_rough": terrain_gen.HfRandomUniformTerrainCfg(
    proportion=0.2, noise_range=(0.02, 0.12), noise_step=0.02, border_width=0.25
),
```

- `noise_range`：每一小格的隨機高度範圍。**不隨難度變化**，每一級都一樣。
- `noise_step`：高度的級距。

**箱子**

```python
"boxes": terrain_gen.MeshRandomGridTerrainCfg(
    proportion=0.2, grid_width=0.45, grid_height_range=(0.05, 0.25), platform_width=2.0
),
```

- `grid_width`：每個方格的邊長。
- `grid_height_range`：方格高低差，依難度。

**波浪地**

```python
"wave": terrain_gen.HfWaveTerrainCfg(
    proportion=0.1, amplitude_range=(0.02, 0.20), num_waves=3, border_width=0.25
),
```

- `amplitude_range`：起伏高度，依難度。
- `num_waves`：一格地形裡有幾個波。

**柱子（方柱 / 圓柱）**

```python
"pillars": terrain_gen.MeshRepeatedBoxesTerrainCfg(
    proportion=0.1,
    platform_width=1.5,
    object_params_start=terrain_gen.MeshRepeatedBoxesTerrainCfg.ObjectCfg(
        num_objects=4, height=1.0, size=(0.4, 0.4)
    ),
    object_params_end=terrain_gen.MeshRepeatedBoxesTerrainCfg.ObjectCfg(
        num_objects=12, height=1.0, size=(0.4, 0.4)
    ),
),
"poles": terrain_gen.MeshRepeatedCylindersTerrainCfg(
    proportion=0.1,
    platform_width=1.5,
    object_params_start=terrain_gen.MeshRepeatedCylindersTerrainCfg.ObjectCfg(
        num_objects=4, height=1.0, radius=0.2
    ),
    object_params_end=terrain_gen.MeshRepeatedCylindersTerrainCfg.ObjectCfg(
        num_objects=12, height=1.0, radius=0.2
    ),
),
```

- `object_params_start` / `object_params_end`：難度 0 和難度 1 的柱子設定，中間依難度內插。
- `num_objects`：柱子數量，隨機散布，不會壓到中間平台。
- `height`：柱子高度。
- `size`（方柱的長寬）、`radius`（圓柱半徑）。

**踏石**

![踏石](docs/area_info/stepping_stones.jpg)

左邊難度低，石頭寬、間距小；往右難度越高，石頭越窄、間距越大。

```python
"stepping_stones": terrain_gen.HfSteppingStonesTerrainCfg(
    proportion=0.1,
    stone_height_max=0.05,
    stone_width_range=(0.4, 0.8),
    stone_distance_range=(0.05, 0.2),
    holes_depth=-0.3,
    platform_width=2.0,
    border_width=0.25,
),
```

- `stone_width_range`：石頭寬度，難度越高越窄。
- `stone_distance_range`：石頭間距，難度越高越遠。
- `stone_height_max`：石頭表面的高低差。
- `holes_depth`：石頭之間的坑有多深，預設 -10 m 等於掉下去。

### 練習轉彎（改指令，不是改地形）

地形本身不會讓機器人轉彎，轉不轉彎是由指令決定的。原本的訓練指令是「隨機給一個目標朝向」，轉到那個方向後轉向指令就接近 0，所以大部分時間都在走直線。比賽卻是邊走邊持續轉彎。

做法：讓一部分機器人收到**固定的轉向角速度**，一直繞圈走。以 1 m/s、0.25 rad/s 前進，繞的圓半徑是 1 / 0.25 = 4 m，剛好在一格 8 m 的地形裡，所以一格就能練轉彎，任何地形都適用。

**`env_cfg.py`**：在 `HumanoidGaitRlEnvCfg` 的指令區加兩個參數

```python
    turn_probability = 0.5              # 每次換指令時，有多少比例的機器人改成繞圈
    turn_yaw_rate_range = (0.15, 1.0)   # 繞圈的轉向角速度大小 [rad/s]，左右隨機
```

**`env.py`**：三個地方

```python
# 1. __init__ 裡，self._command_time_left = ... 那行下面
        self._turn_rate = torch.zeros(self.num_envs, device=self.device)

# 2. _resample_commands 的最前面（num = len(env_ids) 下面）
        turning = torch.rand(num, device=self.device) < self.cfg.turn_probability
        rate = sample_uniform(*self.cfg.turn_yaw_rate_range, (num,), self.device)
        sign = torch.where(torch.rand(num, device=self.device) < 0.5, -1.0, 1.0)
        self._turn_rate[env_ids] = torch.where(turning, sign * rate, 0.0)

# 3. _update_yaw_rate_command 的最後面
        turning = self._turn_rate != 0.0
        self._commands[:, 2] = torch.where(turning, self._turn_rate, self._commands[:, 2])
```

- 繞圈的機器人不會走遠，地形 curriculum 會誤以為它走不好而降級。要避免的話，在 `_update_terrain_curriculum` 的 `move_down *= ~move_up` 下面加一行 `move_down &= self._turn_rate[env_ids] == 0.0`。
- 轉向的獎勵（追蹤角速度）原本就有，不用另外加。

### 改摩擦力（沙地、泥巴）

沙和泥巴在 height scan 裡看起來是平的，差別在摩擦力，所以要改的是物理參數，不是地形形狀。做法是每次 reset 時隨機每台機器人的摩擦力，站在沙地、泥巴格子上的機器人給低一點的值。

**先知道一件事**：Newton（MuJoCo）的摩擦力取地面和腳**兩者中比較大的**。地面維持 1.0 的話，機器人設多低都沒用，所以要先把地面調低，讓機器人的值決定實際摩擦力。

**`env_cfg.py`**：三個地方

```python
# 1. MY_TERRAINS_CFG 的 sub_terrains 裡加沙地、泥巴格子（名字要跟下面 friction_ranges 的一樣）
        "sand": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.1, noise_range=(0.0, 0.03), noise_step=0.01, border_width=0.25
        ),
        "mud": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),

# 2. HumanoidGaitRlSceneCfg 的 terrain.physics_material：地面調低
            static_friction=0.1,
            dynamic_friction=0.1,

# 3. HumanoidGaitRlEnvCfg 裡加摩擦力範圍，每次 reset 從範圍裡隨機挑
    friction_ranges = {
        "default": (0.4, 1.2),   # 其他格子：範圍放寬，到處都會遇到打滑
        "sand": (0.35, 0.6),
        "mud": (0.15, 0.35),     # 比沙更滑
    }
```

**`env.py`**：三個地方

```python
# 1. import 區
import numpy as np
from isaaclab.envs.mdp.events import randomize_rigid_body_material
from isaaclab.managers import EventTermCfg, SceneEntityCfg

# 2. __init__ 最後呼叫 self._setup_friction_randomization()，並在 class 裡加這兩個函式
    def _setup_friction_randomization(self):
        """每組摩擦力（default / sand / mud）一個隨機器；機器人屬於哪組，看它出生在哪種格子。"""
        self._friction_group_names = list(self.cfg.friction_ranges.keys())
        self._friction_terms = []
        for name in self._friction_group_names:
            friction_range = self.cfg.friction_ranges[name]
            params = dict(
                asset_cfg=SceneEntityCfg("robot"),
                static_friction_range=friction_range,
                dynamic_friction_range=friction_range,
                restitution_range=(0.0, 0.0),
                num_buckets=64,
            )
            term_cfg = EventTermCfg(func=randomize_rigid_body_material, mode="reset", params=params)
            self._friction_terms.append((randomize_rigid_body_material(term_cfg, self), params))

        # 每一行（column）地形是哪種格子，算法跟 TerrainGenerator 一樣（只在 curriculum 模式）
        column_group = None
        gen = self._terrain.cfg.terrain_generator
        if gen is not None and gen.curriculum:
            names = list(gen.sub_terrains.keys())
            cum = np.cumsum([c.proportion for c in gen.sub_terrains.values()])
            cum = cum / cum[-1]
            column_names = [names[int(np.min(np.where(col / gen.num_cols + 0.001 < cum)[0]))] for col in range(gen.num_cols)]
            groups = self._friction_group_names
            column_group = torch.tensor(
                [groups.index(n) if n in groups else 0 for n in column_names], device=self.device, dtype=torch.long
            )
        self._friction_column_group = column_group

    def _randomize_friction(self, env_ids: torch.Tensor):
        if self._friction_column_group is None:
            group = torch.zeros_like(env_ids)
        else:
            group = self._friction_column_group[self._terrain.terrain_types[env_ids]]
        for i, (term, params) in enumerate(self._friction_terms):
            ids = env_ids[group == i]
            if len(ids) > 0:
                term(self, ids, **params)

# 3. _reset_idx 裡，寫完機器人位置之後、self._resample_commands(env_ids) 之前
        self._randomize_friction(env_ids)
```

- 只想全部隨機、不分格子的話，`friction_ranges` 只留 `"default"` 就好，其他不用改。
- 摩擦力是存在機器人身上的，所以每次 reset 都要重抽；機器人升降級換到別的格子後，下次 reset 才會套用新格子的範圍。
- 沙地的「軟」（踩下去會陷）這裡沒有做，只練摩擦力。

### 注意

- 不用做得跟比賽場地一模一樣，練到會處理這類地形就好。

## 訓練建議

- **邊走邊轉**：前進的同時跟好轉向角速度指令。
- **低摩擦**：泥巴和沙 height scan 看不出來，只能靠本體感覺，訓練時要隨機摩擦力。
- **障礙物**：斜坡、樓梯、凹凸地、箱子都要練，凹凸地和箱子比預設訓練地形更高。
- **繞柱子**：預設訓練地形沒有柱子。可以在訓練地形加柱子（例如 Isaac Lab 的 `MeshRepeatedBoxesTerrainCfg`），並調整獎勵，讓機器人在柱子前暫時偏離指令、繞過去再回來。
- **不要衝出跑道**：被甩出去很可能卡在圍欄邊，比慢一點更虧。
