# Chronicle-ML-Sim 工程接口契约（单一真相源）

## 1. 四大时代 ID 与目录映射
| `era_id` | 皮肤 `data-era` | 配置路径 | 模型目录 | 地图路径 | 主角国 `player_country` | 邻国列表 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `era1_ancient` | `era1` | `backend/era_configs/era1.json` | `models/era1/` | `/data/maps/world_bc400.geojson` | `ATH` (雅典) | `SPA`, `PER`, `COR`, `THE` |
| `era2_renaissance` | `era2` | `backend/era_configs/era2.json` | `models/era2/` | `/data/maps/world_1400.geojson` | `VEN` (威尼斯) | `OTT`, `GEN`, `HRE`, `PAP` |
| `era3_imperial` | `era3` | `backend/era_configs/era3.json` | `models/era3/` | `/data/maps/world_1914.geojson` | `DEU` (德意志帝国) | `GBR`, `FRA`, `RUS`, `AUT` |
| `era4_modern` | `era4` | `backend/era_configs/era4.json` | `models/era4/` | `/data/maps/world_1994.geojson` | `KOR` (韩国) | `USA`, `JPN`, `CHN`, `IMF` |

## 2. 标准化 GeoJSON 要素属性 (`data/maps/*.geojson`)
每个 Feature 的 `properties` 必须包含：
- `code`: 字符串，主角国/邻国使用上表标准 3 字母代码（非活跃政体用原始名派生短码或 `"BG_<idx>"`）
- `name`: 原始/英文历史政体名
- `display_name`: 中文显示名（活跃政体必有中文名）
- `is_actor`: 布尔值，`true` 表示属于当前剧本主角国或核心外交对象，`false` 为背景政体
- `centroid`: `[lat, lng]` 浮点数二元组（用于绘制外交贝塞尔连线与标注，注意 GeoJSON 坐标是 `[lng, lat]`，此处 `centroid` 统一存 Leaflet 顺序 `[lat, lng]`）

> **地图数据分工**：`era_meta.map_geojson_url` 指向的是**简化政体底图** `data/maps/world_*.geojson`（仅用于外交连线/兼容 v1 客户端）。实际 WebGL 游戏从 `data/maps/eraN/provinces.geojson` 加载省份几何，并配套读取同目录的 `provinces.index.json` / `provinces_meta.json` / `adjacency.json` / `country-borders.geojson` / `country-inner-buffers.geojson` / `province-lines.geojson` / `terrain_paper.png` / `border_sdf.png` / `provinces_id.png`。两者不要混用：`world_*.geojson` 不含省界，省界文件不保证 `is_actor` 等 v1 要素属性齐全。

## 3. 模型导出包契约 (`models/<era_id>/bundle.joblib` + `metrics.json`)
每个时代的 `train_era*.py` 除保存各独立 `.joblib` 外，必须同时输出统一加载入口 `models/<era_id>/bundle.joblib`（Python `dict`）与 `models/<era_id>/metrics.json`：
- `bundle.joblib` 键清单：
  - `era_id`: str
  - `feature_names`: list[str]（顺序固定，与 `era_config.json` 中 `feature_mapping` 对齐）
  - `scaler`: fitted `StandardScaler`（用于统一特征标准化）
  - `cabinet_models`: dict，键固定为 `linear_minister`, `tree_minister`, `svm_minister`, `neural_minister`，均为 fitted sklearn 分类器/Pipeline（支持 `predict_proba` 输出危机/开战风险 `[0,1]`）
  - `stacking_model`: fitted `StackingClassifier`（4 大顾问元学习器，输出 `predict_proba`）
  - `macro_regressor`: dict，映射 `{"economy": model, "military": model, "society": model, "diplomacy": model}`（如 Ridge / SVR / GBDT / MLP / AdaBoost，预测下回合 4 维变化量或水平）
  - `war_risk_model`: fitted `LogisticRegression` Pipeline（支持 `predict_proba` + `coef_` 权重归因）
  - `war_outcome_model`: fitted `SVC(kernel="rbf", probability=True)` Pipeline（输入双方国力差特征输出胜率）
  - `event_bayes_model`: fitted `GaussianNB` Pipeline（输入当前状态与政策计算动态危机后验概率）
  - `cart_model`: fitted `DecisionTreeClassifier`（保留树结构用于提取真实命中路径生成史官白话判词）
  - `lda_model`: fitted `LinearDiscriminantAnalysis`（输出 1D/2D 投影坐标与决策分界阈值 `lda_threshold`）
  - `kmeans_model`: fitted `KMeans` + `cluster_labels`: dict[int, str]（发展流派标签）
  - `gmm_model`: fitted `GaussianMixture` + `gmm_threshold`: float（训练集第 5 百分位对数似然阈值，低于则 `is_anomaly=True`）
  - `knn_model`: fitted `NearestNeighbors` + `knn_reference`: list[dict]（每条含 `country`, `year`, `label`, `features`）
  - `feature_importances`: dict[str, float]
- `metrics.json`：包含 `era_id`, `dataset_summary`, `models`（各模型在时序测试集/GroupKFold 上的真实指标与中文图鉴条目）、`ccp_alpha_curve`、`backtest_summary`。

### 3.1 可选扩展键（v2 / v3，缺省即 v1 行为）

以下键均为**可选**。bundle 中不存在时，加载器 `backend/inference.py` 必须回退到 v1 语义；v2/v3 只在 `model_bundle` 被显式选中（环境变量 `CHRONICLE_MODEL_BUNDLE` 优先，其次剧本顶层 `model_bundle`）时生效。

| 键 | 类型 | 说明 |
| :--- | :--- | :--- |
| `model_bundle` | `str` | `"v1"` / `"v2"` / `"v3"`，标识实际生效的模型包族。 |
| `feature_schema_version` | `int` | 特征模式版本：v1=`1`、v2=`2`、v3=`3`；决定运行时特征向量布局。 |
| `war_outcome_method` | `str` | 战力决算方法：`"rbf_svm_calibrated"`（v3 era3）或 `"lanchester_prior"`（era1/2/4 无真实战争标签时的兰彻斯特先验）。 |
| `ncp_weights` | `list[float]` | 六维 NCP 战力权重，顺序与 `backend/military.py` 消费方约定一致；也可同值存放于 `metrics.json: ncp_weights`。 |
| `combat_scaling` | `dict` | 省际战力缩放：`army_unit`, `cp3_k`, `prod_k`, `manpower_k`, `dev_scale`。 |
| `lanchester_calibration` | `dict` | 兰彻斯特先验混合参数：`anchor`, `prior_weight`, `model_weight`, `fit_scope`, `fusion`，可含 OOF `oof_brier` / `runtime_oof_auc` 等证据。 |
| `gmm_calibration` | `dict` | GMM 异常阈值的可选校准载荷；缺省时使用 `gmm_threshold`（训练集第 5 百分位对数似然）。 |

`metrics.json` 中对应的 v3 证据块为 `war_outcome_model_v3`，包含 `label_semantics`（标签语义与是否真实战争标签）、`feature_schema_version`、`combat_scaling`、`lanchester_calibration`、`ncp_weights` 与 `splits`。消费方不得把 `label_semantics.authentic_war_label=false` 的模型当作真实战争胜负分类器使用。

### 3.2 可信度、校准与场景评测扩展（v4，全部可选）

| 位置 | 键 | 说明 |
| :--- | :--- | :--- |
| `bundle.joblib` | `war_risk_calibrator` | 可选 isotonic/回归校准器；输入 2D 概率、输出 1D 概率，单调。存在时 `metadata.war_risk_calibrated=true`。 |
| `bundle.joblib` | `stacking_calibrator` | 同上，用于 Stacking 共识；四时代 v1 均已写入，校准器用外层 GroupKFold OOF 概率拟合。 |
| `bundle.joblib` | `war_outcome_trusted` | 可选显式覆盖；缺省由 `metrics.json` 的权威标签、测试 n、测试 ROC-AUC 推导。`false` 时胜负输出必须是兰彻斯特先验。 |
| `metrics.json` | `calibration` | `{method, fit_split, war_risk:{brier_before,after,ece_before,after}, stacking:{status,fit_split,brier_before,after,ece_before,after}}`。 |
| `metrics.json` | `scenario_evaluation` | 现有 bundle 在剧本窗口内的 **hindcast** 指标（n/pos/AUC/PR/Brier/ECE），必须带 `kind="hindcast"` 与 `caveat`。 |
| `metrics.json` | `scenario_cutoff_backtest` | 只用窗口前数据拟合的固定 Logistic 基线，在剧本窗口上的 OOS-style 指标；era1 使用世纪分箱并带 `bin_approximation`。 |

`war_outcome_trusted` 的推荐判定：`label_semantics.authentic_war_label=true`、测试 `n>=30`、测试 `ROC-AUC>=0.55`。不满足时必须返回 `method_detail="untrusted_label_prior"` / `svm_used=false`，UI 不得显示“RBF SVM 决算”。

## 4. 12 个 RESTful API 契约（6 个 v1 核心 + 6 个 v3 扩展，向后兼容）
1. `POST /api/era/start` Req: `{ "era_id": "era3_imperial", "difficulty": "standard" | "hardcore" }`（`difficulty` 可选，默认 `"standard"`）
   Resp 必含第8节原字段：`current_turn`, `year`, `player_country`, `state_metrics`, `budget_limit`, `diplomacy_points`, `neighbors`, `map_geojson_url`；扩展字段：`era_id`, `difficulty`, `era_meta` (含 `title`, `subtitle`, `skin`, `start_year`, `end_year`, `total_turns`, `map_center`, `map_zoom`, `map_geojson_url`, `slider_defs`, `diplomacy_actions` 含 `improve_relations`, `ml_badges`), `map_states` (按 `code` 索引各政体 `war_risk`, `cluster_id`, `cluster_label`, `gmm_score`, `gmm_threshold`, `is_anomaly`, `knn_tag`, `svm_win_rate`, `relation`, `diplomacy_status`, `status`, `owner_code`, `occupied_by`, `display_name_suffix`), `history_series`, `active_event`, `current_sliders`, `model_status`, `diplomacy_availability` (`{code: {action: {allowed, gate_reason, acceptance_score, will_accept, breakdown}}}`), `active_wars`, `world_dispatches` (开局为空), `territory_overrides`, `crisis_countdown` (`{active, turns_below, max_turns, breached_metrics}`)。
2. `POST /api/turn/preview` Req: `{ "era_id": "...", "sliders": { ... } }`
   Resp 必含原字段：`cabinet_predictions` (`linear_minister`, `tree_minister`, `svm_minister`, `neural_minister` 各含 `war_risk`), `stacking_consensus` (`war_risk`), `gmm_anomaly_score`, `is_anomaly`；扩展字段：`budget_used`, `budget_limit`, `budget_valid`, `gmm_threshold`, `gmm_penalty_warning`, `projected_deltas`, `bayes_crisis_prob`。
3. `POST /api/diplomacy/act` Req: `{ "target_country": "GBR", "action": "improve_relations" }`
   支持和平动作：`improve_relations`（遣使修好，无关系门槛）, `alliance`（结盟，需关系 ≥ +35 且 ML 接受度 ≥ 0）, `trade_pact`（贸易协定，需关系 ≥ 0 且 ML 接受度 ≥ 0）, `non_aggression_pact`（互不侵犯/调解，需关系 ≥ -25 且 ML 接受度 ≥ 0）, `deterrence`（军事威慑）, `declare_war`（宣战，进入多回合动态战局，不立即终局）；
   支持战时动作：`war_offensive`（全面总攻）, `war_defensive`（纵深防御）, `war_blockade`（破交封锁）, `sue_peace`（停战和谈：战分 ≥ +55 大胜割地赔款，战分 ≤ -45 割地求和，否则交战 ≥ 2 回合或战分 ≥ +15 可白色和平）。
   触发关系门槛或 ML 接受度拒绝时返回 HTTP 200、`success: false` 且**不扣除** `remaining_points`。
   Resp 必含原字段：`success`, `remaining_points`, `updated_relation`, `updated_war_risk`, `svm_win_rate`；扩展字段：`message`, `diplomacy_status`, `war_result`, `neighbors`, `map_states`, `state_metrics`, `victory_status`, `is_game_over`, `end_report`, `difficulty`, `diplomacy_availability`, `active_wars`, `world_dispatches`, `territory_overrides`, `crisis_countdown`。
4. `POST /api/turn/next` Req: `{ "sliders": { ... }, "selected_event_option_id": null | "..." }`
   含多回合战局推演（RBF SVM + Stacking）、AI 邻国自主行动（最后通牒/贸易禁运/反包围网/主动宣战/吞并毗邻小国）与 2 回合崩溃红线缓冲倒计时（连续 2 回合跌破存续下限方判失败，次日拉回则归零）。
   Resp 必含原字段：`year`, `is_game_over`, `victory_status` (`ongoing`/`victory`/`defeat`), `state_metrics`, `triggered_event`, `historical_diff`；扩展字段：`current_turn`, `budget_limit`, `diplomacy_points`, `difficulty`, `neighbors`, `map_states`, `history_series`, `turn_summary`, `end_report`, `diplomacy_availability`, `active_wars`, `world_dispatches`, `territory_overrides`, `crisis_countdown`。
5. `GET /api/turn/xray`
   Resp 必含原字段：`lda_projection` (`x`, `y`, `boundary_status`, 扩展 `boundary_x`, `safe_points`, `crisis_points`), `cart_verdict`, `knn_matches`, `feature_importances`；扩展字段：`cabinet_predictions`, `stacking_consensus`, `gmm_anomaly_score`, `gmm_threshold`, `is_anomaly`, `logistic_attributions`, `bayes_crisis_prob`, `history_series`。
6. `GET /api/models/guide`
   Resp 必含原字段：`chapters`（按教材第 3–10 章排序，每项含 `chapter`, `model_type`, `role`, `math_summary`, `metrics`，扩展 `test_metrics` (按 `era_id` 索引的测试集指标胶囊), `era_bindings`, `dataset_source`, `ccp_alpha_curve`, `ccp_alpha_curves` (按 `era_id` 索引的四时代真实剪枝曲线)），另含 `eras_catalog`、`model_status` 与 `has_active_game`（布尔值，指示后端当前是否已有活动对局）。

### 4.1 v3 扩展端点（6 个，向后兼容新增）

7. `GET /api/polities`
   Resp：`player_country`, `diplomacy_points`, `reputation`, `polities`（政体 dict 列表）, `wars`, `subjects`, `colonies`。未开局时返回安全默认值（空列表/0/50.0），不报错。
8. `GET /api/polities/{code}`
   Resp：`code`, `polity`, `relations`, `treaties`, `action_availability`, `wars`, `subjects`, `colonies`；未知政体代码返回 HTTP 404。
9. `POST /api/subject/act`
   Req：`{ "code": "…", "action": "…", "params": { … } }`（`params` 可选，默认 `{}`）。
   Resp：`success`, `message`, `applied`, `subjects`, `colonies`, `diplomacy_points`, `subject_income`。一般业务失败返回 HTTP 200 + `success: false`；外交点数不足返回 HTTP 400。
10. `POST /api/colony/act`
    Req：`{ "colony_id": "…", "action": "…", "params": { … } }`。
    Resp 与点数错误语义同 `subject/act`：`success`, `message`, `applied`, `subjects`, `colonies`, `diplomacy_points`, `subject_income`；一般失败 200，点数不足 400。
11. `POST /api/regime/act`
    Req：`{ "action": "…" }`。
    Resp：`success`, `message`, `regime_state`, `brewing_situations`, `budget_limit`, `state_metrics`, `neighbors`, `map_states`, `active_wars`, `world_dispatches`, `diplomacy_availability`。
12. `POST /api/province/act`
    Req：`{ "province_id": "…", "action": "develop_invest" | "fortify" | "assault" }`。
    Resp：`success`, `province_id`, `action`, `message`, `completed`, `province`, `country_aggregate`, `country_aggregates`, `state_metrics`, `countries`。

所有 v3 端点的响应模型继续继承 `ResponseModel`（`extra="allow"`），请求模型保持 `extra="forbid"`；v1 客户端可完全忽略这些端点。

### 4.2 风险通道与可信度响应字段（v4，向后兼容）

- `NeighborState` / `MapState` 新增：
  - `war_onset_risk`：AI 宣战/敌意行动消费通道；era3 为模型概率，era1/2/4 为规则分（`source="rules"`）。
  - `crisis_risk`：动态危机/GMM 触发消费通道；era1/2/4 为原危机模型，era3 为 Stacking 共识。
  - `war_risk` 保留时代语义（era3=开战、其余=危机），不得再把它同时当两条通道使用。
- `TurnPreviewResponse` / `TurnNextResponse` 新增：
  - `anomaly_penalty_applied`：本回合是否实际施加 GMM 异常惩罚；开局 `anomaly_grace_turns` 内可为 `false`。
  - `risk_channels`：`{war_onset:{probability,label,source}, crisis:{probability,label,source}}`。
  - `TurnNextResponse` 另含 `is_anomaly`。
- `XrayResponse` 新增：`risk_channels`、`war_outcome_trusted`、`macro_reliability`、`cart_leaf_probability`、`feature_ood`。
- `model_status` 新增：`war_outcome_trusted`、`macro_reliability`、`risk_semantics`、`war_risk_calibrated`、`stacking_calibrated`、`calibration`、`knn_reference_count`、`knn_reference_year_range`。
- v3 战局方法字段：`method` 在 era3 融合分支为 `"rbf_svm_calibrated"`，纯先验为 `"lanchester_prior"`；`method_detail`/`svm_used` 进一步说明是否真正使用 SVM。v1 继续保留 `method="rbf_svm"` 兼容旧客户端，但 `method_detail="untrusted_label_prior"` 时 UI 必须显示「先验估算」。

## 5. v2 架构升级扩展契约（向后兼容）

本章节记录 Milestone 1 引入的 v2 契约扩展。所有新增字段均带默认值或为可选字段，v1 客户端与既有测试无需改动即可继续工作；后端在校验时对请求模型仍保持 `extra="forbid"`，响应模型保持 `extra="allow"`。

### 5.1 新增数据模型（`backend/schemas.py`）

- `CountryState`：多政体国家状态快照。
  - 身份：`id`, `name`, `display_name`, `regime_id`
  - 政体分类 `regime_class`：`direct_democracy` / `mercantile_oligarchy` / `constitutional_monarchy` / `presidential_market` / `theocracy` / `absolutist` / `federative`
  - 层级 `tier`：`major` / `minor` / `background` / `non_territorial` / `aggregate`
  - 神圣罗马帝国标记：`is_hre_emperor`（默认 `false`）、`hre_member`（`none` / `member` / `de_jure`，默认 `none`）
  - 领土：`capital_province`（可空）、`provinces`（省份 id 列表）
  - 指标与状态：`metrics`, `stability`（默认 `0.0`）, `reputation`（默认 `50.0`）, `manpower_pool`, `standing_army`, `discipline`（默认 `0.55`）, `morale`（默认 `0.65`）, `technology`（默认 `50.0`）, `treasury`, `ai_profile`
- `Province`：省级行政区（Phase 1 只读，`feature_flags.province_readonly = true`）。
  - `id`, `name`, `display_name`, `owner_id`, `controller_id`, `core_ids`
  - 经济与人口：`manpower`, `production`, `development`
  - 地理：`terrain`（`plains` / `hills` / `mountains` / `marsh` / `forest` / `desert` / `coast` / `ocean`，默认 `plains`）, `adjacency`
  - 军事与社会：`fort_level`（默认 `0`）, `unrest`（默认 `0.0`）
  - **坐标规范**：`label_anchor` 采用 MapLibre 标准 **`[lng, lat]`（经度在前）** 顺序，与 v1 GeoJSON `properties.centroid` 的 **`[lat, lng]`（纬度在前，Leaflet 顺序）** 相反，前端渲染时必须按各自规范取值，禁止混用。
  - Phase 2 预留字段（Phase 1 恒为默认值，仅占位不参与推演）：
    - `dev_investment_progress`（默认 `0.0`）
    - `occupation_progress`（默认 `0.0`）
    - `peace_treaty_hooks`（默认 `[]`）
    - `building_slots`（默认 `0`）
- `CallToArmsResult`：`war_call_ally` 逐盟友结算结果。
  - `ally`, `accepted`, `relation_delta`
  - `accept_prob`（默认 `0.0`）, `p_min`（默认 `0.0`）, `reason`（默认 `""`）
  - `alliance_broken`（默认 `false`）, `refuser_stability_delta`（默认 `0.0`）, `refuser_reputation_delta`（默认 `0.0`）

### 5.2 请求扩展：`POST /api/diplomacy/act`

- 新增可选字段 `ally_ids: list[str] | None = None`：指定号召盟友名单，`null` 表示沿用 v1 行为（对全部盟友依次结算）。
- `war_call_ally`（号召盟友）语义变更：
  - 消耗 **0 外交点**（`remaining_points` 不变）。
  - 按当前战局 RBF SVM 胜率**非线性**扣除被号召盟国好感度（胜率越低扣得越多）。
  - 低胜算时存在拒战概率：拒战会记录 `accepted: false` 与 `alliance_broken: true`（撕盟），并触发 `refuser_stability_delta` / `refuser_reputation_delta` 惩罚。

### 5.3 响应扩展（向后兼容，全部带默认值）

以下 5 个响应模型统一新增 6 个字段：
`EraStartResponse`、`TurnPreviewResponse`、`DiplomacyActResponse`、`TurnNextResponse`、`RegimeActResponse`

| 字段 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `stability` | `float` | `0.0` | 政体稳定度，取值区间 `[-3.0, +3.0]` |
| `stability_score` | `float` | `50.0` | 稳定度归一化评分，取值区间 `[0, 100]` |
| `stability_tier` | `str` | `"常态"` | 稳定度档位中文标签 |
| `reputation` | `float` | `50.0` | 国际声望，取值区间 `[0, 100]` |
| `countries` | `dict[str, CountryState]` | `{}` | 按国家代码索引的多政体状态 |
| `call_results` | `list[CallToArmsResult]` | `[]` | 本次号召盟友的逐国结算明细 |

### 5.4 剧本配置扩展（4 份 `backend/era_configs/eraN.json`）

全部 4 份剧本顶层新增以下配置块：

- `feature_flags`：`stability`, `province_readonly`, `multi_country`, `call_to_arms_v2`（四剧本统一：`true` / `true` / `false` / `true`）。
- `stability_init`：开局稳定度，四剧本统一 `0.0`。
- `min_stability`：稳定度下限，`era1 = -1.0`、`era2 = -1.5`、`era3 = -1.5`、`era4 = -1.0`。
- `stability_kappa`：滑块 → 稳定度的线性权重，覆盖该剧本**全部**滑块 key（含负向滑块，如 `league_tribute` / `guild_tax` / `mobilization` / `monetary_tightening` / `capital_openness`）。
- `stability_alpha`：经济 / 军事 / 社会 / 外交四维系数，按时代差异化加权。
- `reputation_init`：开局声望，四剧本统一 `50.0`。
- `background_system`：背景政体系统参数，含 `bg_density`（背景政体密度）、`bg_influence_weight`（对主舞台影响权重）、`bg_count_target`（背景政体数量区间 `[min, max]`）与 `systemic_kappa`（四维系统性压力系数，时代越晚越强）。
- `military_profile`：玩家国与全部 4 个邻国的初始军事基线，按历史体量与 CINC 标定，每项包含 `discipline`（`0~1`）、`morale`（`0~1`）、`technology`（`0~100`）、`manpower_pool`（千人）、`standing_army`（千人/常备规模）。
  - `era1`：`ATH`, `SPA`, `PER`, `COR`, `THE`
  - `era2`：`VEN`, `OTT`, `GEN`, `HRE`, `PAP`
  - `era3`：`DEU`, `GBR`, `FRA`, `RUS`, `AUT`
  - `era4`：`KOR`, `USA`, `JPN`, `CHN`, `IMF`（`IMF` 为非领土机构，采用低基线默认值）

### 5.5 `era2_renaissance` 红线/胜线语义修正

- `metric_specs.military.victory_threshold`：`20` → `30`（`defeat_threshold` 保持 `20`）。
- `victory_conditions.victory_min_state_metrics.military`：`20` → `30`（`min_state_metrics.military` 保持 `20`）。
- 修正后「胜利线必须严格高于失败红线」，并确保 `test_smart_strategy_wins_on_all_four_eras` 在 `era2_renaissance` 继续通过。
