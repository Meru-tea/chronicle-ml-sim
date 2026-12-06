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

## 4. 6 个 RESTful API 契约（向后兼容扩展）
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
