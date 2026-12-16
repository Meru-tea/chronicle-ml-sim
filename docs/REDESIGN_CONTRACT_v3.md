# Chronicle ML Sim — 重构共享契约 v3（2026-12-08 → 12-15）

> 本文件是所有并行工作代理的**唯一真相源**。任何与本文件冲突的实现都视为缺陷。
> 已确认的 26 项设计决策见 §9。改动本文件必须由主控代理执行。

---

## 0. 红线（不可违反）

1. **零外链**：`frontend/**/*.{html,css,js}`（`frontend/vendor/` 除外）不得出现 `http://`、`https://`、协议相对 URL。
2. **离线**：运行期不访问网络。数据文件全部入库；原始下载件放 `data/raw/`（被 .gitignore 忽略）。
3. **PyInstaller `datas` 白名单**固定四项：`frontend`、`backend/era_configs`、`models`、`data/maps`。新数据必须落在既有目录内。
4. **每片全绿**：`pytest -q` 必须全通过；受影响断言在**同一次提交**里改写。main 不许变红。
5. **平衡不变量**（四时代各一局，挂机必败 / 积极必胜 / KOR 对 CHN 胜率 < 0.30 / DEU 对 FRA > 0.60）必须在最终交付时成立；省份变更后需重新标定阈值。
6. **不提交**：`git add` / `git commit` 由主控代理统一执行。代理只改文件、跑局部检查。

---

## 1. 代码归属（硬性，防止并行冲突）

| 代理 | 允许改动的路径 | 禁止触碰 |
|---|---|---|
| **D1 省份管线（era1+era2）** | `data_pipeline/geo/province_lib.py`、`data_pipeline/geo/seats/era1_seats.json`、`seats/era2_seats.json`、`data/maps/era1/**`、`data/maps/era2/**` | backend/、frontend/、其他时代数据、tests/（只读参考） |
| **D2 省份管线（era3+era4）** | `data_pipeline/geo/province_lib.py`（只增不改已有函数）、`seats/era3_seats.json`、`seats/era4_seats.json`、`data/maps/era3/**`、`data/maps/era4/**` | 同上 |
| **B1 政体注册表 + 全民外交** | `backend/polities.py`（新）、`backend/schemas.py`、`backend/main.py`、`backend/engine.py` 中标注 `POLITY` 的区段 | province/、military/、前端 |
| **B2 属国 + 殖民地** | `backend/subjects.py`（新）、`backend/era_configs/subjects_era{1..4}.json`（新） | 同上 |
| **B3 战争泛化 + 和谈会议** | `backend/wars.py`（新）、`backend/peace.py`（新）、`backend/era_configs/peace_terms.json`（新） | 同上 |
| **F1 前端左栏两级导航** | `frontend/index.html`、`frontend/js/hud/shell.js`、`frontend/js/state.js`、`frontend/styles/hud.css`、`frontend/styles/hud-upgrade.css`、`frontend/js/hud/diplomacy.js`、`frontend/js/hud/province.js`、`frontend/js/hud/intel.js`、`frontend/js/hud/domestic.js`、`frontend/js/hud/regime.js`、`frontend/js/hud/xray.js`、`frontend/js/hud/menu.js`、`frontend/js/hud/endreport.js`、`frontend/js/hud/tutorial.js`、`frontend/js/main.js`、`frontend/js/game.js`、`frontend/js/api.js` | backend/、data/、tests/ |
| **M1 战力重训** | `ml_pipeline/train_combat_v3.py`（新）、`backend/military.py`、`backend/inference.py` 的 `war_outcome` 段 | data/maps/、frontend/ |

**共享文件改写规则**：`backend/engine.py` 是 5600 行单体。并行代理**不得整文件重写**；只允许用 `edit` 精确替换自己负责的函数/区段，且必须在函数上方留 `# [OWNER:B1]` / `# [OWNER:B2]` / `# [OWNER:B3]` 标记。主控代理负责合并冲突。

**测试改写归属**：
- `tests/test_geo_invariants.py`、`tests/test_webgl_map_assets.py`、`tests/test_country_expansion.py`、`tests/test_hre_entities.py` → D1/D2（按时代；era1/era2 归 D1，era3/era4 归 D2；跨时代断言由主控合并）
- `tests/test_gameplay_ml.py`、`tests/test_m2_runtime_integration.py`、`tests/test_backend_core.py`、`tests/test_all_eras_config.py`、`tests/test_e2e_all_eras.py`、`tests/test_province_aggregate.py`、`tests/test_diplomacy_reputation.py`、`tests/test_military.py`、`tests/test_ml_bundle_v2.py` → 主控代理（B1/B2/B3/M1 交付后统一改写）
- 新增 `tests/test_polities.py`、`tests/test_subjects.py`、`tests/test_wars.py`、`tests/test_peace.py`、`tests/test_combat_v3.py` 由对应代理各自创建。

---

## 2. 省份数据契约（`data/maps/eraN/`）

### 2.1 `provinces.index.json`
顶层 `{province_id: record}`，`province_id` 格式 `PV_ERA{n}_{4 位零填充}`，从 1 连续。

| 字段 | 类型 | 约束 |
|---|---|---|
| `province_id` | str | 同键 |
| `id` | int | 1 起的连续序号 |
| `name` | str | ASCII/英文历史名（如 `Attica`），唯一 |
| `display_name` | str | **中文历史地名**，唯一，**禁止占位符**（不得出现"省 N"、"其他地区"、国家名+数字） |
| `owner_id` | str | 必须是 §3.1 注册表中的政体码；非领土实体不得拥有省份 |
| `controller_id` | str | 开局 == `owner_id` |
| `core_ids` | list[str] | 至少含 `owner_id` |
| `manpower` / `production` / `development` | float | 0–100，开局非零方差 |
| `terrain` | str | `plains` / `hills` / `mountains` / `forest` / `desert` / `coast` / `swamp` |
| `fort_level` | int | 0–3 |
| `unrest` | float | 开局 0.0 |
| `label_anchor` | [float,float] | `[lng, lat]` |
| `adjacency` | list[str] | 对称、无自环、键 == 全部 province_id |
| `dev_investment_progress` / `occupation_progress` | float | 开局 0.0 |
| `peace_treaty_hooks` | list[str] | 可空 |
| `building_slots` | int | 开局 0 |
| **`region`** | str | **新增**：所属大区/地理区域（如 `Attica`、`Veneto`、`Prussia`、`Jeju`） |
| **`is_colonial`** | bool | **新增**：是否殖民地省份 |
| **`colonial_owner`** | str\|null | **新增**：殖民宗主码（非殖民地为 null） |
| **`seat`** | str | **新增**：治所名（可与 display_name 相同） |
| **`historical_note`** | str | **新增**：一句话史实注记（可空串） |

### 2.2 `provinces_meta.json`
保持现有结构（`era_id`/`era_prefix`/`version`/`projection`/`textures`/`provinces[]`/`countries{}`），新增：
- `provinces[].region`、`provinces[].is_colonial`、`provinces[].colonial_owner`、`provinces[].seat`
- `countries{}.is_colony_owner`

### 2.3 烘焙产物（几何变更后必须重烘）
`provinces.geojson`（≤1200 KB）、`provinces_id.png`（4096×2048 RGB24，无抗锯齿，0=海）、`border_sdf.png`（4096×2048 RGBA8）、`terrain_paper.png`（4096×2048 RGB24）、`provinces_meta.json`。`provinces.index.json` 与 `provinces_meta.json` 必须 1:1 且 `idx`↔`rgb`↔`owner` 一致。

### 2.4 省份粒度目标
- 每时代 **300–400 省**。
- 面积落在该时代中位数 ±60%（同一政体内相邻同级单元可合并）。
- 城邦/小国 1–3 省；主要国 ≥3 省（**允许超过 8**）。
- 韩国 6–8 道（京畿/江原/忠清/全罗/庆尚/济州）；德奥按 1914 邦国与州。
- 每块殖民地 1–3 省。
- **禁止** `BG_*` 匿名省份；无主地按地理大区命名（西伯利亚、撒哈拉、亚马逊…）。

---

## 3. 政体注册表契约（`backend/polities.py`）

### 3.1 `state.polities: dict[str, Polity]`
**唯一真相源**。`countries` ∪ `minor_states` 按 `code_aliases` 去重合并。字段：

```
code, name, display_name, flag_id, color, tier,
kind: "state" | "organization" | "hre_entity" | "city_state",
regime_class, regime_id,
metrics{economy,military,society,diplomacy},
stability, reputation, cinc,
provinces[], capital_province,
is_player, is_hre_emperor, hre_member,
ai_profile{aggression, risk_aversion, trade_bias},
discipline, morale, technology, manpower_pool, standing_army,
centroid[lat,lng],
relation_to_player, status_to_player,
sovereign_of: str|None      # 若为属国 → 宗主码
subject_type: str|None      # "vassal" | "tributary" | None（殖民地不在此表）
treaties[], truce_until_turn,
war_risk, svm_win_rate, knn_tag, cluster_id, cluster_label, gmm_score, is_anomaly
action_availability{action: Availability}
```

`tier` 收敛为 `"great" | "regional" | "minor" | "organization" | "aggregate"`（删除 `major`/`background`/`non_territorial`）。

### 3.2 兼容视图（向后兼容，保留 6 个接口字段）
- `state.countries` = `polities` 的直接投影（字段名不变）。
- `state.neighbors` = `polities` 中 `kind=="state"` 的**全部**国家（不再只 4 个），按 `relation_to_player` 降序。
- `state.minor_states` = `polities` 中 `tier=="minor"` 的投影。
- 地图 GeoJSON `is_actor`：所有 `kind=="state"` 的政体为 `true`；`organization`/`aggregate` 为 `false`。
- `map_states` 覆盖**全部** `kind=="state"` 政体。

### 3.3 全民外交
- `_compute_diplomacy_availability` 对**所有** `kind=="state"` 政体计算。
- `DiplomacyAction` 枚举新增：`join_war`、`mediate`、`demand_tribute`、`release_subject`、`integrate_subject`、`annex_subject`、`adjust_tribute`、`send_advisor`、`levy_subject_troops`、`invest_colony`、`appoint_governor`、`garrison_colony`、`cede_colony`。
- 外交点数：**每回合 +3，上限 12，可累计**（原为每回合 3 点清零）。配置键 `diplomacy_points_per_turn` / `diplomacy_points_cap`。
- 动作代价：宣战 2、同盟 2、贸易 1、互不侵犯 1、附庸化 3、威慑 1、遣使 1、属国管理 0–1、调停 2、加入战争 2。
- 停战期对**玩家与 AI 同时**生效；`status=="truce"` 到期自动恢复 `active`，停战分红停止。

### 3.4 AI 之间的外交
- AI 与 AI 互相结盟 / 通商（走 `state.relations` 矩阵）。
- AI 与 AI 可宣战（泛化战争记录，见 §5）。
- 每时代同时最多 2 场 AI 战争；每回合最多 1 场新 AI 宣战。
- AI 战争自动和谈（按战分自动选条款）。

---

## 4. 属国与殖民地契约（`backend/subjects.py`）

### 4.1 属国（政体，有国家码）
```
state.subjects: dict[str, Subject]
Subject = {
  code, display_name, overlord, type: "vassal"|"tributary",
  loyalty: 0..100, tribute_rate: 0..100,
  created_turn, integration_progress: 0..100,
  troops_available: bool, garrison: float,
  provinces: list[str], history: list[str]
}
```
- 忠诚 <25 → 叛乱/独立；25–75 正常；>75 顺从（附庸出兵、贡金加成）。
- 动作（见 §3.3）：调整朝贡、派驻顾问、征召军队、整合、释放、废黜、要求觐见、征用贡金。
- **整合**：10 回合 + 关系 ≥100 + 忠诚 ≥80 → 属国省份变本土省（`core_ids` 加宗主）。
- 收入：属国上缴 `tribute_rate × 属国经济`，殖民地按 §4.2，**取代**现有固定分红（+0.6/+0.4、+0.8/+0.6）。

### 4.2 殖民地（不是政体，无国家码）
```
state.colonies: dict[str, Colony]
Colony = {
  colony_id, display_name, region, owner,
  provinces: list[str], loyalty: 0..100,
  investment: 0..100, governor: str|None, garrison: float,
  unrest: 0..100, independence_progress: 0..100,
  created_turn, history: list[str]
}
```
- 不可被外交、不可被宣战、可被割让（和谈条款 `cede_colony`，低价）。
- 动作：投资基建、任命总督、驻军镇压、独立运动处置。
- 产出：`production × (0.5 + investment/200)`，叛乱时归零。

### 4.3 开局名册（写在 `backend/era_configs/subjects_eraN.json`）
- **era1 前431**：朝贡国 = 提洛同盟成员（希俄斯、莱斯博斯、萨摩斯、卡尔基斯、纳克索斯、安德罗斯、科基拉）；殖民地 = 雅典屯垦区（利姆诺斯、因布罗斯、斯库罗斯、优卑亚、赫勒斯滂）。`league_tribute` 滑块驱动朝贡国忠诚。
- **era2 1348**：殖民地 = 威尼斯海上领地（克里特、达尔马提亚/扎拉、摩东-科龙、内格罗蓬特）；朝贡国 = 拉古萨。
- **era3 1905**：殖民地 = 德属东非、德属西南非洲、喀麦隆、多哥兰、德属新几内亚、德属萨摩亚，**手工补胶州湾**；无欧洲附庸。
- **era4 1997**：无领土属国；IMF / EUU 为 `organization` / `aggregate`（可谈判、不可占领、不可宣战）。

### 4.4 地图表达
- 附庸 = 宗主颜色 + 斜纹（复用占领斜纹机制）。
- 殖民地 = 宗主颜色 + 虚线内描边 + 独立图例项。
- 朝贡国 = 本国颜色 + 宗主色外框。
- 图层栏新增 `subjects` 模式。

---

## 5. 战争与和谈契约（`backend/wars.py` / `backend/peace.py`）

### 5.1 泛化战争记录
```
state.wars: dict[str, War]
War = {
  war_id, name, initiated_by: "player"|"ai",
  attackers: list[str], defenders: list[str],
  start_turn, start_year, turn_count,
  warscore: dict[str, float]        # 每方 -100..100（相对视角）
  frontline: dict[str, float],
  provinces_occupied: dict[str, str]  # province_id -> 占领方码
  stance: dict[str, str], mobilized: dict[str, bool],
  war_exhaustion: dict[str, float], morale: dict[str, float], supply: dict[str, float],
  svm_win_rate: dict[str, float],
  contested_provinces: list[str],
  peace_proposals: list[dict], status: "active"|"ended"
}
```
`state.active_wars` = `wars` 中玩家参与且 `status=="active"` 的**旧格式兼容投影**（键 = 敌国码）。

### 5.2 玩家干预
- `join_war`（加入任一方，需同盟或关系门槛，2 点）。
- `mediate`（2 点 + 声誉；成功则双方白和）。

### 5.3 和谈会议（单轮积分预算）
```
state.peace_conference: dict[str, Conference] | None
Conference = {
  war_id, budget: float, spent: float,
  selected_provinces: list[str], selected_terms: list[str],
  province_prices: dict[str, float], term_prices: dict[str, float],
  enemy_acceptance: float, will_accept: bool, refusal_reason: str,
  rounds: int
}
```
- `budget = max(0, (战分差·1.0 + min(回合, 8)·2.5)) × modifier`，`modifier` 由我方胜率 / 敌方厌战 / 敌方补给构成并 clamp 到 `[0.75, 1.25]`；公式写在 `backend/peace.py`，序列化返回实时预算。
- 和谈页按我方视角读取：`svm_win_rate` / `morale` 取玩家码，`supply` / `war_exhaustion` 取敌国码。
- 省份定价 = f(`development`, `manpower`, 是否敌国核心, 是否殖民地)。
- 条款（`backend/era_configs/peace_terms.json`）：`war_reparations`、`force_disarmament`、`release_subject`、`puppet`（傀儡化）、`cede_colony`、`humiliate_concede`、`white_peace`。
- 界面实时显示 已选/预算 与缺口；总价 > 预算 → 敌国拒绝，战争继续。
- 停战期对玩家与 AI 同时生效。

---

## 6. 战力重训契约（`ml_pipeline/train_combat_v3.py`）

- 训练期用**与运行期同一个省份聚合函数**把国家历史总量分摊到该时代真实省份集，拟合 `CP`/`NCP` 六维权重（对历史战争结果做约束搜索），再重训 `war_outcome_model`。
- 特征扩为省份聚合：核心省人力、占领省比例、补给/地形、忠诚加权附庸贡献、殖民地补给。
- 只重训 `war_outcome_model`；`war_risk`/`stacking`/`macro`/`cabinet` 保持 v1。
- 产物：`models/eraN/bundle_v3.joblib`，`config["model_bundle"] ∈ {"v1","v2","v3"}` 灰度开关 + `CHRONICLE_MODEL_BUNDLE` 环境变量。
- era1/era2/era4 的 `war_win` 非战争标签 → 战报改为「战力对比 + Lanchester 先验」；**只有 era3** 保留「RBF SVM 决算」文案。
- `metrics.json` 与 README 明确标注「国家标签 + 地图派生省份份额」，不宣称省份级历史精度。

---

## 7. 前端契约（`frontend/`）

### 7.1 左栏两级导航
- 顶层：`domestic` 内政 / `regime` 政体 / `diplomacy` 外交 / `military` 军事 / `intel` 情报 / `xray` 透视。
- 钻取子页带返回键；`ui.dockTab` + 新增 `ui.dockSub`（含 `ui.dockStack` 面包屑）。
- 宽度：常态 `--dock-side-w`（504px），外交/和谈宽模式 720px。
- **省份页、国家外交页、和谈页全部进左栏**。
- overlay 只保留：主菜单 / 图鉴 / 终局复盘 / 教程 / 事件卡。

### 7.2 地图交互
- 左键省份 → 左栏省份页。
- **右键省份** → 左栏该国外交页（需 `contextmenu` 监听 + `preventDefault`）。
- **双击省份** → 左栏该国外交页，**并抑制其前的两次 click**（避免先弹省份页）。
- 删除右下角省份浮卡；省份页保留 Phase-2 动作接线（`develop_invest`/`fortify`/`assault`）与 `testOccupationMap` / `window.__eraMap.setTestOccupation` 测试钩子。
- `EraMap` 回调新增 `onContextProvince(province, {ownerCode})`。

### 7.3 样式
- 颜色/字体/圆角一律 `var(--token)`；时代差异只经 `body[data-era]`。
- 新组件必须带 era2 浅色羊皮纸变体。
- 图表须在 `dock:visible` / `dock:settled` 时重绘。
- 滑块拖拽期间不得重挂 DOM。

### 7.4 文件白名单
`tests/test_e2e_all_eras.py` 的 59 路径白名单与 `tokens.css` 的 5 个 `@font-face` 由 F1 同步更新。

---

## 8. 交付定义（2026-12-15 晚）
1. `main` 上 `pytest -q` 全绿。
2. `dist/ChronicleML/ChronicleML.exe --check-only` 退出 0。
3. 四时代各可完整通关一局。
4. `docs/REDESIGN_2026-12.md`：新契约、数据来源、已知简化。
5. 演示路径：每时代 3 分钟（外交页 → 属国管理 → 宣战 → 和谈会议）。

---

## 9. 已确认的设计决策（Q1–Q26）
| # | 决策 |
|---|---|
| 1 | 截止 2026-12-15（周二）晚 |
| 2 | 契约与被钉死的测试可推翻；只留三条红线（零外链 / spec 白名单 / 平衡不变量） |
| 3 | 省份方案 B：era3/era4 真实一级行政区（可合并小省）+ era1/era2 真实地名与归属 |
| 4 | 国界沿用现有底图，只对剧情关键政体做开局手工覆盖（奥斯曼1348、拜占庭、 奥匈、塞尔维亚/门的内哥罗） |
| 5 | 省份数由历史决定；删除「majors 3..8」断言，改为期望表 |
| 6 | 单一 `state.polities` 注册表；HRE 33 实体全部是正式国家；IMF/EUU 为非领土组织 |
| 7 | 属国三类：附庸 / 殖民地 / 朝贡国，各有忠诚度 |
| 8 | 左栏两级导航；省份页/外交页/和谈页全进左栏；overlay 只留 5 类 |
| 9 | ML 冻结 `feature_schema_version=1`，本轮不重训风险/共识/宏观模型 |
| 10 | 不砍单 |
| 11 | 战力重训方案 A：同一聚合函数 + 约束搜索权重 + 重训 `war_outcome_model`，并修正标签语义 |
| 12 | 殖民地不是政体；开局属国名册见 §4.3 |
| 13 | 和谈单轮积分预算 |
| 14 | AI 之间也开战、也结盟通商 |
| 15 | 先提交脏工作区基线（已完成 `888e378106`） |
| 16 | 每片保持 pytest 全绿 |
| 17 | 外交点数可累计：+3/回合，上限 12 |
| 18 | 泛化战争记录；玩家可加入任一方或调停；AI 战争自动和谈 |
| 19 | 每时代 300–400 省；面积中位数 ±60%；禁匿名省 |
| 20 | era1/era2 用手工治所表 + 真实国界内 Voronoi + 河流/山脊硬边界 |
| 21 | 地形用离线栅格 + 手工修正；数值用每时代锚点表 `province_lore.json` |
| 22 | 属国/殖民地动作集合见 §4.1/§4.2 |
| 23 | 附庸斜纹 / 殖民地虚线内描边 / 朝贡国外框；新增 `subjects` 图层 |
| 24 | 只重训 `war_outcome_model`；era3 独占 RBF SVM 文案 |
| 25 | 交付定义见 §8 |
| 26 | 子代理统一用 `r4/deepseek-v4.1-flash`（普通版） |
