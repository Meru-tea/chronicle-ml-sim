# Chronicle ML Sim — 2026-12 重构交付文档

> 决策记录见 `docs/REDESIGN_CONTRACT_v3.md`（Q1–Q26）。本文件记录**实际落地的契约、数据来源、已知简化与验证数字**。

---

## 1. 新契约摘要

### 1.1 政体注册表（`backend/polities.py`）

单一真相源 `state.polities: dict[str, dict]` = `countries ∪ minor_states` 按 `code_aliases` 去重合并。

| 变更 | 旧 | 新 |
|---|---|---|
| 容器 | `countries` / `neighbors` / `minor_states` 三套并行 | 单一 `polities`，其余为投影 |
| `tier` | `major / minor / background / non_territorial / aggregate` | `great / regional / minor / organization / aggregate` |
| `kind` | 无 | `state / organization / hre_entity / city_state` |
| `neighbors` | 仅 4 个核心邻国 | **全部领土政体**，按 `relation_to_player` 降序 |
| 外交可用性 | 仅核心邻国 | **每个领土政体**都有 `action_availability` |
| 非领土实体 | 混在 `tier` 里 | `organization` / `aggregate`（IMF、EUU）：可谈判，不可宣战、不可占领 |

新增政体字段：`sovereign_of`、`subject_type`、`relation_to_player`、`status_to_player`、`treaties`、`truce_until_turn`、`war_risk`、`svm_win_rate`、`knn_tag`、`cluster_id`、`cluster_label`、`gmm_score`、`is_anomaly`、`action_availability`。

**省份归属闭环**：`start_era` 会把「拥有省份但未在注册表」的底图政体自动入册（era3 曾有 103 个孤儿 owner 码，现为 0），别名命中的会把省份 `owner_id` / `controller_id` / `core_ids` 改写到规范码。

### 1.2 外交

- **外交点数可累计**：每回合 `+diplomacy_points_per_turn`（3），上限 `diplomacy_points_cap`（12）。旧实现每回合重置为 3。
- **停战对玩家与 AI 同等生效**：`declare_war` 的可用性与执行入口都检查 `current_turn <= truce_until_turn`；开局互不侵犯 / 和约类条约无显式到期回合时合成 4 回合期限；到期自动恢复 `active` 并停止停战分红。
- `DiplomacyAction` 新增 13 个：`join_war`、`mediate`、`demand_tribute`、`release_subject`、`integrate_subject`、`annex_subject`、`adjust_tribute`、`send_advisor`、`levy_subject_troops`、`invest_colony`、`appoint_governor`、`garrison_colony`、`cede_colony`。
- 动作代价：宣战 2、同盟 2、贸易 1、互不侵犯 1、附庸化 3、威慑 1、遣使 1、属国管理 0–1、调停 2、加入战争 2。
- 5 个小国专属动作（`guarantee_independence` / `court_minor` / `aid_resistance` / `minor_trade` / `demand_vassalage`）仍委托背景国 FSM。
- AI 之间可结盟 / 通商 / 宣战（`state.relations` 矩阵 + `wars.run_ai_wars`），同时 ≤2 场 AI 战争、每回合 ≤1 场新 AI 宣战。

### 1.3 属国与殖民地（`backend/subjects.py`）

属国是**有国家码的政体**；殖民地**不是政体**，指向一组省份。

```
Subject = {code, display_name, overlord, type: "vassal"|"tributary",
           loyalty 0..100, tribute_rate 0..100, created_turn,
           integration_progress 0..100, troops_available, garrison,
           provinces[], unmatched_regions[], historical_note, history[]}

Colony  = {colony_id, display_name, region, owner, provinces[],
           unmatched_regions[], loyalty, investment, governor, garrison,
           unrest, independence_progress, created_turn, historical_note, history[]}
```

- 忠诚三档：`<25` 叛乱/独立（附庸脱离且关系 −40）；`25–75` 正常；`>75` 顺从（附庸出兵、贡金加成）。
- 整合：关系 ≥100 且忠诚 ≥80 时每回合推进，10 回合满 → 省份 `owner_id` 改宗主、`core_ids` 加宗主、写 `territory_overrides`。
- 收入取代旧固定分红（每 override +0.6/+0.4、每 trade_charter +0.7、每自有附庸 +0.8/+0.6）：
  属国上缴 `tribute_rate × 属国经济 × (0.5 + loyalty/200)`；殖民地产出 `production × (0.5 + investment/200)`，独立运动满 100 时归零。
- 动作（括号内为外交点）：属国 `adjust_tribute`(1) / `send_advisor`(1) / `levy_subject_troops`(0) / `integrate_subject`(1) / `release_subject`(1) / `depose_subject`(1) / `demand_audience`(0) / `requisition_tribute`(1)；殖民地 `invest_colony`(1) / `appoint_governor`(1) / `garrison_colony`(1) / `suppress_independence`(1) / `cede_colony`(1)。
- 失败动作**不改 state**（有测试用深比较锁定）。
- 省份匹配按 `region` / `display_name` / `owner_id`，匹配不到**不报错**，记入 `unmatched_regions` 供前端显示「待映射」。

开局名册（`backend/era_configs/subjects_era{1..4}.json`）：
- **era1 前431**：7 个提洛同盟朝贡国（希俄斯、莱斯博斯、萨摩斯、卡尔基斯、纳克索斯、安德罗斯、科基拉）+ 5 个雅典屯垦区（利姆诺斯、因布罗斯、斯库罗斯、优卑亚、赫勒斯滂）。`league_tribute` 滑块直接驱动朝贡国忠诚。
- **era2 1348**：朝贡国拉古萨；殖民地克里特、达尔马提亚、摩东-科龙、内格罗蓬特。帕多瓦/维罗纳/弗留利 1348 **不属**威尼斯。
- **era3 1905**：无欧洲附庸；7 块殖民地（德属东非、西南非洲、喀麦隆、多哥兰、新几内亚、萨摩亚、**胶州湾**）。
- **era4 1997**：无属国无殖民地；IMF / EUU 为非领土实体。

### 1.4 战争与和谈（`backend/wars.py` / `backend/peace.py`）

```
War = {war_id, name, initiated_by: "player"|"ai", attackers[], defenders[],
       start_turn, start_year, turn_count, status,
       warscore{side}, frontline{side}, provinces_occupied{province_id: 占领方},
       stance{side}, mobilized{side}, war_exhaustion{side}, morale{side},
       supply{side}, svm_win_rate{side}, svm_method, contested_provinces[],
       contested_territories[], province_transfers[], peace_proposals[]}
```

`state.active_wars` 是**兼容投影**（键 = 敌国码，字段名与旧 `ActiveWar` 完全一致），由 `sync_player_active_wars` 重建。

- 战分：`clamp(frontline + supply_edge + morale_edge, -100, 100)`，`supply_edge = (70 - 敌补给) × (0.24 if frontline >= -10 else 0.08)`，`morale_edge = (士气 - 65) × 0.12`。
- 占领阈值：战分 ≥25 且前线 ≥20 占 1 省；≥50 且 ≥40 且敌补给 ≤55 占全部争议省。
- **和谈预算**：`clamp(max(0, ((发起方战分 − 敌方战分) × 1.0 + min(回合, 8) × 2.5) × modifier), 0, 200)`，其中 `modifier = clamp((0.85 + 0.30 × 我方胜率) × (0.85 + 0.25 × 敌厌战/100) × (1.10 - 0.20 × 敌补给/100), 0.75, 1.25)`；战分差是主基准，胜率/厌战/补给只做温和倍率修正；`serialize_conference` 每次返回实时预算而非会议创建时的旧快照。
- **战局胜率**：`_war_outcome_for` 在模型胜率上叠加有界战局动量 `clamp(0.10×战分/100 + 0.04×前线/100 + 0.06×占领省份额, -0.15, +0.15)`；回合推进后 `_refresh_player_war_win_rates` 把新胜率写回权威战争记录并镜像到敌方。
- **省份定价**：`(4 + development × 0.16 + manpower × 0.08) × 1.6(敌核心) × 0.6(殖民地) × 0.8(已占领)`。
- **接受度**：`clamp(50 + (预算 - 花费) × 0.8 + 敌厌战 × 0.25 - 敌士气 × 0.15, 0, 100)`；`will_accept = spent <= budget and enemy_acceptance >= 50`。
- 超预算 → `success=False` 且 state 深等价不变，战争继续。
- 条款：`war_reparations`(20) / `force_disarmament`(30) / `release_subject`(25) / `puppet`(60) / `cede_colony`(15) / `humiliate_concede`(0) / `white_peace`(0)。
- 玩家干预：`join_war`（同盟或关系 ≥40，2 点）、`mediate`（2 点 + 声誉，成功则双方白和）。

### 1.5 战力重训（`ml_pipeline/combat_features.py` / `train_combat_v3.py`）

- 12 维特征：`core_manpower_diff`、`manpower_ratio`、`occupied_ratio_self`、`occupied_ratio_enemy`、`terrain_factor_diff`、`fort_diff`、`supply_diff`、`development_diff`、`subject_troops_diff`、`colonial_supply_diff`、`cinc_diff`、`cinc_ratio`。
- 核心省人力 ×1.15、占领省 ×0.45，**常量从 `backend/province.py` import**（不复制数值）。
- 六维 NCP 权重改为从 `models/eraN/metrics.json` 的 `ncp_weights` 读取（缺失时回退硬编码常量），由 Dirichlet 采样 + 坐标爬山约束搜索得出。
- 产物 `models/era{1..4}/bundle_v3.joblib`；`config["model_bundle"] ∈ {v1, v2, v3}` + `CHRONICLE_MODEL_BUNDLE` 环境变量灰度。**默认仍 v1**。
- 标签语义：**只有 era3 有真实战争胜负标签**（COW/MID），返回 `method="rbf_svm_calibrated"`；era1/era2/era4 的 `war_win` 是崩溃/经济危机/宏观健康标签，**不训练分类器**，返回 `method="lanchester_prior"`。guard 回退同样报 `lanchester_prior`，不再谎报 `rbf_svm`。

### 1.6 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/polities` | 全部政体精简视图 + 玩家点数 + 声望 |
| `GET` | `/api/polities/{code}` | 单国详情：政体、条约、属国、殖民地、与他国关系、可用动作 |
| `POST` | `/api/subject/act` | `{code, action, params}`；失败 200 + `success=false`，点数不足 400 |
| `POST` | `/api/colony/act` | `{colony_id, action, params}`；同上 |

`POST /api/diplomacy/act` 请求新增 `peace_provinces: list[str] | None`（省份级和谈）。所有响应新增 `subjects` / `colonies` / `subject_income` / `wars` / `peace_conference`。

### 1.7 前端

左栏两级导航（`frontend/js/hud/docknav.js`）：顶层 6 项 `domestic / regime / diplomacy / military / intel / xray`，钻取子页带面包屑与返回键；常态 504px，外交/和谈宽模式 720px。
子页：`province`（省份）、`country`（国家外交）、`subjects`（属国总览）、`colony`（殖民地详情）、`peace`（和谈会议）。
overlay 只保留主菜单 / 图鉴 / 终局复盘 / 教程 / 事件卡。

地图交互：左键省份 → 省份页；**右键**省份 → 该国外交页（`contextmenu` + `preventDefault`）；**双击**省份 → 外交页并**抑制其前两次 click**（350ms 窗口）。右下角省份浮卡已删除。

---

## 2. 数据来源与许可

| 数据 | 来源 | 许可 |
|---|---|---|
| 四时代国界底图 | `aourednik/historical-basemaps` | CC-BY-SA 4.0 |
| era3 / era4 一级行政区 | Natural Earth 10m `ne_10m_admin_1_states_provinces` | 公有领域 |
| era1 / era2 治所表 | 手工编写（`data_pipeline/geo/seats/era{1,2}_seats.json`） | 本仓库原创 |
| 河流（硬边界） | Natural Earth 10m rivers | 公有领域 |
| 训练面板 | Seshat / Maddison 2023 / COW NMC + MID / World Bank WDI | 见 `data/raw/README.md` |

---

## 3. 已知简化（诚实清单）

### 3.1 省份几何

1. **era1 / era2 省界是合成的**：真实国界多边形内用治所种子做 Voronoi，河流/山脊线作硬边界。**归属、地名、邻接精准；边界不是历史实测**。
2. **底图年份错位**：era1 用前400 底图演前431；era2 用 1400 底图演 1348；era3 用 1914 底图演 1905；era4 用 1994 底图演 1997。已在对应省份 `historical_note` 标注；era2 的奥斯曼已手工退回色雷斯一线（埃迪尔内 1369 才建都）、保加利亚/马其顿归第二保加利亚帝国。
3. **era3 殖民地区域按 1914 德属范围近似**，与今日坦桑尼亚/纳米比亚/喀麦隆/多哥重合但不完全一致；**胶州湾为手工补多边形**（约 120.3°E–120.5°E，36.0°N–36.3°N）。
4. **era4 韩国 17 个一级行政区合并为 6 道**；1997 香港已归中国、澳门仍属葡（`historical_note` 标注）；塞尔维亚/门的内哥罗按南联盟合并。
5. **孤立省份是岛屿**（萨哈林、加那利、纽芬兰、马达加斯加、海南等），地理上正确，非数据缺陷。
6. **同名省份是史实**：era3「加利西亚」×2（奥地利 vs 西班牙）、era4「江原道」×2（朝鲜 vs 韩国）。
7. 省份数值：国家历史总量按地图省份份额分摊 + 手工锚点，**不是省级历史实测**。

### 3.2 机器学习

1. **训练集中 4 维结构性恒为 0**：`occupied_ratio_self`、`occupied_ratio_enemy`、`subject_troops_diff`、`colonial_supply_diff`——历史面板没有占领/属国/殖民地信息。这四维在线上是死特征，`tests/test_combat_v3.py` 有断言锁定。
2. **era3 战力模型证据偏弱**：真实战争样本仅 56 行，约束搜索 train AUC 0.5813 vs 领域先验 0.5437。指标有统计意义但置信区间宽。
3. **era1 / era2 / era4 无战争结果模型**：`war_outcome` 走 Lanchester 先验 + 省份聚合校准参数，战报文案不含「RBF SVM」。
4. **era1 / era2 / era4 的 `war_risk` 标签语义仍非开战**（崩溃 / 次年 GDP ≤ −2% / 宏观危机）。本轮只修了 `war_outcome` 的标签语义，`war_risk` 的语义漂移**未修**（见 §5）。
5. **未重训** `war_risk` / `stacking` / `macro` / `cabinet` / `kmeans` / `gmm` / `lda` / `knn`，全部保持 v1。

### 3.3 玩法

1. **和谈是单轮积分预算**，无多轮还价；盟国不参与分赃。
2. **AI 战争自动和谈**（按战分自动选条款），玩家只能加入或调停，不能替 AI 谈判。
3. **属国/殖民地省份映射依赖 `region` 字段**：若省份数据缺 `region`，会记入 `unmatched_regions` 而非自动推断。
4. 旧 `active_wars` → `state.wars` 的**存档迁移函数未实现**（无存档系统，当前不阻塞）。

---

## 4. 验证记录

### 4.1 省份数据

| 时代 | 省份数 | 唯一名 | 占位符 | `BG_*` owner | 殖民地 | 孤立省 | geojson | 政体内落带 |
|---|---|---|---|---|---|---|---|---|
| era1 前431 | 340 | 340 | 0 | 0 | 15 | 9（岛屿） | 558 KB | 76% |
| era2 1348 | 375 | 375 | 0 | 0 | 11 | 12（岛屿） | 747 KB | 78% |
| era3 1905 | 382 | 381 | 0 | 0 | 10 | 0 | 1066 KB | 78% |
| era4 1997 | 323 | 322 | 0 | 0 | 0 | 0 | 1047 KB | 90% |

重构前：era1 215 省 / 140 占位符、era2 263 / 130、era3 231 / 105、era4 281 / 108。**占位符全部清零**。

### 4.2 外交覆盖

| 时代 | 政体数 | 领土政体 | 有外交可用性 | 地图政体条目 |
|---|---|---|---|---|
| era1 | 82 | 82 | 82 | 83 |
| era2 | 150 | 150 | 150 | 153 |
| era3 | 128 | 128 | 128 | 128 |
| era4 | 25 | 24 | 24 | 27 |

**era4 的范围更正**：本文档早期版本写「era4 192 政体 / 191 领土」，实测不成立
（`GET /api/polities` 与 `map_states` 都会 500 或只有 25 条）。era4 的底图
`world_1994.geojson` 有 234 个国家，但**只有 21 个拥有省份**
（`data/maps/era4/provinces.index.json` 的 distinct `owner_id`），政体注册表因此只到
21 + 玩家/IMF/EUU/ASE/RUS 等，合计 25（其中 IMF 为 `organization`，EUU 为
`aggregate`，故领土政体 24）。**其余 213 个底图国家无省份、不在注册表、不可外交**——
这与 Q1「每一个国家都可以外交」在本时代只对**有领土的政体**成立。若要补齐，
需为 era4 重建 200+ 个国家的省份归属（数据工程，非本轮范围），已记入 §5。

### 4.3 平衡不变量

- 四时代挂机必败（实测 era1/2/3/4 全部 `defeat`）。
- KOR vs CHN < 0.30、DEU vs FRA > 0.60、ATH vs COR > 0.70、ATH vs PER < 0.35 由 `tests/test_gameplay_ml.py` 锁定。

### 4.4 测试与打包

- `pytest -q`：分组全量 **707 passed / 0 failed**，见 §6.1。
- `run.py --check-only`：退出 0。
- **打包产物**：`pyinstaller --noconfirm ChronicleML.spec` → `dist/ChronicleML/ChronicleML.exe --check-only`
  退出 0；四时代 `fallback_mode=false` / `model_status=trained`；
  `CHRONICLE_MODEL_BUNDLE=v3` 时 era3 为 `rbf_svm_calibrated`、其余 `lanchester_prior`；
  四时代 `/api/polities` + 推进回合端到端通过。见 §6.4。
- 零外链：`frontend/**`（`vendor/` 除外）无 `http://` / `https://` / 协议相对 URL。
- `tokens.css` 恰好 5 个 `@font-face`。
- 全部 `frontend/js/**/*.js` 通过 `node --check`。

---

## 5. 未完成 / 后续

1. **`war_risk` 标签语义漂移未修**（`reports/CODE_REVIEW_2026-12-06.md` 的 P0-1）：era1/era2/era4 的 `war_risk` 不是开战概率，但 AI 宣战与动态危机仍按「开战风险」消费。需拆成 `crisis_risk` / `war_onset_risk` 两个模型。
2. **前端未做浏览器运行时验证**：F1/F2 在无浏览器环境下完成，布局、era2 浅色变体视觉、真实 DOM 的 click/change 委派需人工过一遍。
3. 概率校准（`CalibratedClassifierCV` / Brier / ECE）只对 `war_outcome` v3 做了，`war_risk` / `stacking` 仍无校准。
4. 省份 Phase 2 建设与局部占领 UI（`feature_flags.phase2_enabled` 仍为 `false`）。
5. 和谈多轮还价、盟国分赃。
6. **era4 外交覆盖只有 24 个领土政体**（见 §4.2 更正）：`world_1994.geojson` 有 234 个国家，
   但省份只归属 21 个，其余 213 个无省份、不在 `state.polities`、不可外交。
   Q1「每一个国家都可以外交」在 era4 只对有领土的政体成立。补齐需为 200+ 国家
   重建省份归属（数据工程，未在本轮范围）。era1/2/3 覆盖完整（82/150/128）。

---

## 6. 交付时刻实测

### 6.1 分组全量（`pytest -q`，四组合计 **707 passed / 0 failed**）

| 组 | 文件 | 结果 |
|---|---|---|
| 1 | `test_geo_invariants` `test_webgl_map_assets` `test_country_expansion` `test_hre_entities` `test_province_aggregate` `test_military` `test_stability` `test_diplomacy_reputation` | **312 passed**, 6s |
| 2 | `test_event_engine` `test_event_integration` `test_backend_core` `test_all_eras_config` `test_ml_bundle_v2` `test_combat_v3` `test_subjects` `test_wars` `test_peace` `test_m1_engine_integration` `test_launcher` | **257 passed**, 9m13s |
| 3 | `test_m2_runtime_integration` `test_provinces_era12` `test_provinces_era34` `test_provinces_era4` | **91 passed**, 47s |
| 4 | `test_gameplay_ml` `test_e2e_all_eras` | **47 passed**, 14m03s |

`run.py --check-only` → 退出 0。

### 6.2 收尾阶段修掉的 4 个缺陷

1. **AI 宣战被规则拒绝时仍播报「战云爆发」**（`engine._run_ai_neighbors` / `_make_event_treaty_callback`）：
   `_start_war` 在 `WarRejected`（停战期 / 并发上限 / 重复战争）时返回 `{}` 且不改 state，
   但调用方无条件追加摘要、置位 `declared_war_this_turn`、把关系砸到 -100。
   实测 era3：玩家停战期内，英国、比利时在回合总结里「向德意志帝国宣战」而实际无战争记录。
   修法：仅在返回非空时播报；事件路径拒绝时不再改关系。
2. **玩家参与的战争被算进「AI 战争」名额**（`wars._ai_wars`）：旧实现只按
   `initiated_by != "player"` 过滤，AI 对**玩家**宣战的战争既占用 §3.4 的并发/每回合名额
   （挤掉真正的 AI-vs-AI 宣战），又会被 `run_ai_wars` 的自动和谈按 AI 阈值强制结算——
   实测玩家被宣战后战分胶着满 3 回合即被自动「白色和平」并写 4 回合停战，和谈会议被绕过。
   修法：`_ai_wars` 排除一切玩家参与的战争。
3. **和约后占领标记不释放**（`wars.end_war`）：省级占领由 `_release_occupation` 归还，
   但地图 `occupied_by` / `display_name_suffix` 读的领土级 `state.occupied_territories`
   只在 `engine._sync_legacy_territory_occupation` 累积、从不释放。实测 era3 和约后
   `{BELGIU: DEU}` 仍在，地图在停战期继续显示占领。新增
   `_release_legacy_territory_occupation`，按「键 ∈ 本战争争议领土/参战方 **且** 占领方 ∈ 参战方」
   清除，不误伤玩家同时进行的多场战争与 AI-vs-AI 战争。
4. **两套省级占领系统并行写 `controller_id`**（`engine._sync_war_occupation`）：
   记录式战争的省级占领已由 `wars._apply_occupation` 独家记账，但战时指令仍调
   `_apply_war_province_occupation` 再写一遍 `controller_id` + `war_occupation_enemy`，
   `wars` 模块既看不到也释放不掉。实测 era3 和约后 4 个法国省份仍挂在 DEU 控制下、
   `province_overrides` 持续下发占领态。修法：记录式战争跳过该遗留路径。

### 6.3 同步更新的测试断言（行为已变，非缺陷）

- `test_eu4_diplomacy_gates_and_ml_acceptance_breakdown`：`diplomacy_availability`
  由「恰好 4 个核心邻国」改为「== 全部领土政体」（era3 = 128）；AUT 开局已与玩家结盟
  （DEU—AUT 条约），改为断言重复结盟被拒且不扣点，结盟成功路径改用 OTT。
- `test_minor_polity_five_actions_and_vassalage_ml_gate`：BELGIU 已在 `polities` 注册表，
  走政体分支（`is_actor: true`、`is_minor` 由 schema 默认 `false`），不再断言 `is_minor is True`。
- `test_multiturn_war_stances_peace_treaty_and_territory_transfer`：和约改为 v3 §5.3
  省份级割让（`peace_provinces` + `war_reparations`），断言省级 `owner_id` / `core_ids` /
  `province_overrides` 与占领全量释放；推高战分期间垫高社会/外交/经济，隔离多线 AI 施压
  与 GMM 异常惩罚造成的指标归零（与战争闭环无关）。

### 6.4 打包验收（`dist/ChronicleML`，2026-12-08 22:5x 重打）

| 检查 | 命令 | 结果 |
|---|---|---|
| 交付定义 §8.2 | `ChronicleML.exe --check-only` | 退出 **0** |
| 真实 bundle | `/api/models/guide` → `model_status` | 四时代 `fallback_mode=false`、`status=trained` |
| v3 灰度 | `CHRONICLE_MODEL_BUNDLE=v3` | era3 `rbf_svm_calibrated`；era1/2/4 `lanchester_prior` |
| 接口冒烟 | 四时代 `start_era` → `next_turn` → `GET /api/polities` | 全通过 |
| 资源白名单 | `_internal/` 下 `frontend` / `era_configs` / `models/*.joblib` / `data/maps` | 齐备 |

打包期修掉 2 个缺陷（提交 `94305ffbe2`）：

1. **产物静默降级**：`ChronicleML.spec` 的 `hiddenimports` 只列了 3 个 sklearn 模块。
   joblib 反序列化按类名导入，PyInstaller 静态分析看不到 → 四时代全部
   `invalid_bundle` + `fallback_mode=true`，退化为启发式模型，而 `--check-only`
   只查 HTTP 200 仍然退出 0（CODE_REVIEW P1-F4 的现场复现）。
   首次报错 `ModuleNotFoundError: No module named 'sklearn.impute'`，补 impute 后又
   依次暴露 `sklearn.ensemble._forest` / `_stacking` / `sklearn.calibration`。
   修法：按 `models/era*/*.joblib` 字节级扫描 + `find_spec` 过滤，补全 41 个模块；
   并新增 `test_launcher.py::test_spec_hiddenimports_cover_every_module_referenced_by_model_joblibs`
   把「spec 必须覆盖模型引用的每个模块」变成不变量，防止新增模型类时再次静默退化。
2. **era4 `GET /api/polities` 稳定 500**：`get_polities` 对不在 `state.neighbors`
   里的政体直接 `neighbor.get(...)`；`neighbors` 只含领土政体，era4 的 IMF / EUU
   不在其中 → `AttributeError`。era1/2/3 的政体恰好都在 `neighbors` 里，因此从未暴露。
   修法：`(neighbor or {})`；新增四时代回归测试
   `test_backend_core.py::test_polities_endpoints_cover_every_polity`。

> 说明：`--check-only` **不等于**打包可用。它只校验 `/` 与 `/api/models/guide`
> 返回 200；bundle 缺失、模块缺失都会静默 fallback 并照样返回 200。
> 验收时必须额外断言 `fallback_mode is False`。

### 6.5 浏览器运行时验证（2026-12-08 收尾）

首次实际在 Chromium 中打开应用，发现**界面完全起不来**：

| 现象 | 根因 | 修复 |
|---|---|---|
| 打开即停在「等待剧本」；无主菜单、无地图 canvas，只剩静态外壳 | `frontend/js/game.js` 的 `extractV2State` 在对象字面量 `};` 后残留孤儿三元表达式（`? brewingSituations : …`）→ `Uncaught SyntaxError: Unexpected token '?'` → `main.js` 的 import 链整体失败 → `boot()` 从不执行 | 删除孤儿片段（提交 `0a434504b9`） |
| 同一函数在语法修好后还会 `ReferenceError` | `subjects` / `colonies` / `wars` / `subjectIncome` / `peaceConference` 被引用但从未声明 | 补 `data?.<field>` 取值 |

该缺陷由 `6deb8a1` 的重构交付引入（基线 `888e378` 无此段）。

**为什么之前没发现**：`node --check <file>.js` 对**含 `export` 的文件静默放行**语法错误
（Node v24 实测 exit 0），所以「全部 JS 通过 node --check」是假阳性；同期没有任何
浏览器级测试。已补门禁：
`tests/test_launcher.py::test_frontend_js_parses_as_es_modules`，逐文件执行
`node --input-type=module --check`。

**修复后的打包产物实测**（`dist/ChronicleML`，1440×900）：

- 主菜单正常渲染（开始游戏 / 操作教程 / 模型图鉴 / 四个时代卡）
- 选中「德意志帝国」开局：1905 年、回合 1/14、四维指标就位（工业 118 · CINC 16.2% · 稳定 60% · 外交 50）
- 关闭御前简报 → 推进回合至 1906 年回合 2/14，指标变化与事件卡（无畏舰竞赛升级）正常
- 地图 382 省载入、`__eraMap` 就绪、canvas 渲染、控制台零报错
- `ChronicleML.exe --check-only` 退出 0

> 注：御前简报抬头写「极难」与顶栏「历史标准」并存不是缺陷——前者是剧本固有难度
> （`intro_briefing.difficulty`，era3 = 极难），后者是玩家选择的难度。同名易混淆，未改动。

**仍未覆盖**：左栏 6 页签逐个切换、子页返回、右键省份进外交页、双击抑制、era2 浅色变体
的目视确认（本轮只验证了开局 → 推进 → 事件这一条主链路）。
