# Chronicle-ML-Sim 代码审查与游玩体验评审

> 审查对象：`chronicle-ml-sim`（跨时代治国模拟 · ML 沙盘）  
> 审查日期：2026-12-06  
> 审查方式：只读审查；运行只读测试与小型推演；未修改任何源码、配置或模型。  
> 验证结果：`pytest -q -p no:cacheprovider` → **78 passed**（58.35s）。  
> 说明：系统 Python 无 `joblib` 时会静默进入 fallback；项目 `.venv` 下四个 bundle 均为 `fallback_mode=false`。该差异本身也是打包验收隐患，见 P1-F4。

---

## 1. 总体评价

### 1.1 一句话定位

**完成度约 80% 的可玩大战略原型 + 约 60% 的 ML 科学性：工程与叙事是亮点，但关键模型的标签、量纲、单调性和评估口径存在会被答辩追问的硬伤。**

### 1.2 三个最突出的亮点

1. **离线零构建链路完整**：FastAPI + 原生 ES Module + 本地 Leaflet/ECharts/字体/国旗/GeoJSON；自有前端源码 0 处 `http(s)` 外链；四时代真实 bundle 与 `metrics.json` 齐全，78 个 Python 测试通过。
2. **玩法闭环有“EU4 味”**：内政滑块 → 预算 → 预览 → 事件三选一 → 外交门槛/接受度拆解 → 多回合前线/补给/士气 → 战时司令部 → 割地/赔款/裁军/解放小国 → 终局复盘，已经是完整可演示的循环。
3. **工程契约与降级诚实**：`schemas.py` + `docs/CONTRACT.md` 覆盖 6 个接口；bundle 缺失时显式 `fallback_mode`；`metrics.json` 保留真实测试指标与回测，不伪造“全绿”。

### 1.3 三个最致命的短板

1. **“开战风险”在 3/4 时代根本不是开战标签**：era1 是“下一世纪崩溃”，era2 是“下一年人均 GDP ≤ -2%”，era4 是“下一年 GDP/CPI/失业危机”；只有 era3 是真正的 `war_onset_next`。AI 宣战、外交接受度、动态危机触发却全部把它当“开战风险”使用。
2. **存在可循环利用的战争/经济漏洞**：休战期内可再次宣战，配合“宣战 → 一次强攻 → 战争赔款 → 立刻再宣战”可反复刷经济并永久削弱敌国；小国附庸收益还被三重叠加。
3. **核心交互与状态刷新有产品级缺陷**：政策条第一次拖动后就被整列重绘、拖拽中断；“算法透视”首次打开后永久不刷新；外交请求与推进回合可并发覆盖状态；刷新页面后后端对局无法恢复。

---

## 2. 问题清单（P0 / P1 / P2）

### 2.1 P0 严重漏洞

#### P0-1 “开战风险”标签语义漂移，却被 AI 与外交系统直接消费

**位置**

- `ml_pipeline/train_era1_ancient.py:200`：`war_label = crisis_collapse`
- `ml_pipeline/train_era2_renaissance.py:215`：`war_label = crisis_event`（`ml_pipeline/fetch_era2_maddison.py:306-309` 定义为下一年人均 GDP 增速 ≤ -2%）
- `ml_pipeline/train_era4_modern.py:298`：`war_label = crisis_onset`（`ml_pipeline/fetch_era4_wdi.py:174` 定义为 GDP/CPI/失业危机）
- `ml_pipeline/train_era3_imperial.py:231`：只有 era3 是真正的 `war_onset_next`
- 消费点：`backend/engine.py:558-581`（邻国风险）、`:634-670`（外交接受度）、`:2726-2729` 与 `:2767-2769`（AI 宣战）、`:3093-3101`（动态事件）
- UI 文案：`frontend/js/hud/tutorial.js:71`、`frontend/js/hud/intel.js:130`、`frontend/js/hud/diplomacy.js:555`

**根因**

模型输出的是“崩溃/经济危机概率”，但引擎把同一个 `war_risk` 同时用于“邻国是否开战”“同盟/商约接受度”“GMM 之外的动态危机触发”。era1 开局 `war_risk=0.8424`（“战云密布”）实际是“文明崩溃风险”；era4 全程约 0.08，导致动态危机池永不触发。玩家看到的“开战风险 84%”与 AI 实际行为不是同一概念。

**修复**

- 拆成两个模型/两个字段：`crisis_risk`（崩溃/经济危机）与 `war_onset_risk`（真实开战）。
- era2/era4 若无真实战争标签，要么用 COW/MID 的双边冲突标签重训，要么在 UI 明确写“危机风险”，并让 AI 宣战改用“关系 + 实力差 + 明确规则”而非该模型。
- 在 `/api/turn/preview`、地图、外交卡、战时司令部统一字段名，禁止继续复用 `war_risk`。

---

#### P0-2 休战期可再次宣战，形成“战争赔款永动机”

**位置**

- `backend/engine.py:701-708`：`declare_war` 只检查 `not at_war`，不检查 `truce_until_turn`
- `backend/engine.py:1843-1862`：执行宣战时也无二次校验
- `backend/engine.py:2244`：和约设置 `truce_until_turn = current_turn + 4/6`
- `backend/engine.py:2746`：AI 反而遵守 `truce_until_turn`

**根因**

停战期只对 AI 生效；玩家可以在 `truce_until_turn` 未到期时再次宣战。实测：era1 对科林斯宣战 → 一次 `war_offensive` 把战分推到 23.6 → `sue_peace(["war_reparations"])` 获得经济 +8、敌国 CINC -6% → 同一回合/下一回合再次宣战成功。战争赔款与割地收益可无限重复，且敌国 CINC 会永久下降。

**修复**

- 在 `declare_war` 的 availability 与 `act_diplomacy` 执行入口都检查 `current_turn <= truce_until_turn`。
- 若要允许背盟，增加“破约”动作：关系 -50、外交 -5、所有邻国 -10、稳定度惩罚，并明确提示。
- 战争赔款改为每场战争/每个目标一次性，或加 3–5 回合冷却。
- 增加测试：休战期内宣战返回 `success:false` 且不扣点。

---

#### P0-3 政策条每次输入整列重绘，拖拽第一次移动后就中断

**位置**

- `frontend/js/hud/domestic.js:72-81`：`input` 事件写 `store.setGame({ sliders: ... })`
- `frontend/js/hud/domestic.js:228`：`subscribe(['sliders'], renderSliders)`
- `frontend/js/hud/domestic.js:53`：`renderSliders` 用 `list.innerHTML = ...` 替换全部 `<input>`

**根因**

`input` 事件同步触发 `setGame` → 订阅同步执行 `renderSliders` → 正在拖拽的 `<input>` 节点被移除，pointer capture 与焦点丢失。键盘方向键每按一次也会丢焦点，无法连续调节；300ms 防抖预览几乎不可正常操作。

**修复**

- 删除 `subscribe(['sliders'], renderSliders)`；`input` 处理器只更新当前 input 的 `--pct`、输出值和 store。
- 仅在 `sliderDefs` 变化或开局重置时重建整列。
- 增加浏览器级测试：按住 slider 连续移动 5 次，DOM 节点身份不变、值连续变化。

---

### 2.2 P1 明显缺陷与失衡

#### ML 与科学性

##### P1-M1 era2 战局模型训练/推理量纲差约 9 个数量级

- **位置**：`ml_pipeline/train_era2_renaissance.py:170-172`、`:220-224`；`backend/inference.py:354-362`、`:604-605`；`models/era2/metrics.json:745-751`。
- **根因**：训练期用 `gdppc × pop`（约 $10^7$–$10^8$）构造 `strength`；推理期用 `cinc × (0.5 + military/100)`（约 0.04–0.3）。bundle scaler 为 `mean=[0, 0.5]`、`scale=[2.10e7, 0.283]`；运行时 `diff=0.08` 标准化后≈0，`strength_diff` 维在线上退化为常数，模型只靠 `ratio` 工作。`models/era2/metrics.json` 显示 `war_outcome_model` val=0、test=2 个镜像样本，指标无统计意义。
- **修复**：训练期改用与运行期同尺度的 `cinc_ratio`；重训并加“运行时 diff 必须落在训练 1%–99% 分位”的断言；test 样本不足时禁止宣称模型有效。

##### P1-M2 era4 `war_win` 是宏观健康标签，SVM 被 guard 丢弃却仍报 `rbf_svm`

- **位置**：`ml_pipeline/fetch_era4_wdi.py:176-179`；`ml_pipeline/train_era4_modern.py:303-306`；`models/era4/metrics.json:13`；`backend/inference.py:378-391`。
- **根因**：`war_win = (next_gdp_growth>0) & (next_cpi<10)`，没有任何“是否交战”条件；`war_win_labeled=2259/2491`（约 91% 国家年都是“战局”）。实测更强一方 `raw_svm_proba=0.1813`，方向 guard 回退到 Lanchester 先验，但 `inference.py:391` 仍返回 `method="rbf_svm"`，战报仍写“RBF SVM 评估”。
- **修复**：`war_win` 只在实际双边冲突行计算；guard 回退时返回 `method="lanchester_prior"` 并同步文案；否则“RBF SVM 决算”无法自圆其说。

##### P1-M3 era1 政策滑块严重偏离训练分布，且单调性反直觉

- **位置**：`ml_pipeline/train_era1_ancient.py:175-189`；`backend/era_configs/era1.json:219,240,258,277`；`backend/inference.py:50-58`；`backend/engine.py:1275-1281`。
- **根因**：训练特征直接使用 Seshat 原始政策分；bundle scaler 均值/标准差为 `navy 23.8/16.8`、`agri 47.3/33.5`、`civic 15.7/18.4`、`tribute 27.0/19.5`，而默认滑块为 55/50/50/45，对应 z≈+1.86/+0.08/+1.86/+0.92。实测开局 `war_risk=0.8424`；把四项调到训练均值后仅 `0.5706`；`civic_admin` 从 50 提到 70，风险反而 +0.176；`navy_defense`、`agriculture_infra` 也是越高风险越高。
- **修复**：对四个政策列做按政体扩展百分位重标定（复用 era3 `_expanding_rank`），或把默认值改为训练中位数 24/47/16/27；重训后重调 `risk_label` 与事件阈值，并加“提高治理投入不应提高崩溃风险”的单调性测试。

##### P1-M4 CART 判词可能把叶类判反，且把标准化 z 值当政策值显示

- **位置**：`backend/inference.py:458`、`:510-514`；`ml_pipeline/train_era1_ancient.py:913-919`；`frontend/js/hud/xray.js:63-77`；`models/era1/metrics.json:636-637`。
- **根因**：`_cart_verdict` 用 `np.argmax(tree.value)` 取叶类，但训练时 CART 使用 `class_weight="balanced"`，`tree.value` 是加权计数，不是真实类别频率。实测 era4 叶 5：加权 `[0.465,0.535]` → argmax=1，但反推真实计数 `[0.632,0.343]` → 真实多数类=0；era2 也有两个叶翻转。判词可能把“危机/安稳”说反。era1 CART 只有 3 叶、深度 2，解释力本身也很弱。另 `_cart_verdict(scaled)` 把 z 值当原始值显示，era1 开局会显示“城邦行政与法制为 1.865”，而滑块原始值是 50。
- **修复**：单独导出一棵无 `class_weight` 的展示树，或按类别权重反推真实计数后再 argmax；`_cart_verdict` 增加 raw 特征参数，树走 scaled、显示走 raw，阈值用 `scaler.mean_ + threshold*scaler.scale_` 反变换。

##### P1-M5 LDA 类别由特征自身定义；kNN 在剧本期没有任何参考

- **位置**：`ml_pipeline/train_era1_ancient.py:448-454`、`:556-565`；`train_era2_renaissance.py:444-449`；`train_era3_imperial.py:443-448`；`train_era4_modern.py:527-537`、`:634-643`。
- **根因**：LDA 的 tension 用 `external_war` / `diplomacy_idx` / `mid_hostility` / `monetary_tightening` 定义，而这些变量本身就是模型特征；因此“LDA 边界准确率 0.9053”是“当前是否在打仗”的分类，不是“下一期是否危机”的预测。kNN：era1 只取 `train_frame`，bundle 参考年份 -13600~-1100；era4 按年份排序后 `.head(360)`，参考年份仅 1970–1985。实测 era1/era4 在剧本期 **0 条**参考切片；玩家在公元前 431 年看到克里特/商朝崩溃，在 1997 年看到印尼 1978。
- **修复**：LDA 用下一期标签，或明确改名为“当前态势投影”；kNN 按年份分层采样，显式保证每个剧本期有参考，era1 可加入 `historical_baseline` 锚点。

##### P1-M6 全管线无概率校准，绝对阈值失真

- **位置**：`backend/inference.py:225-230`；`models/era2/metrics.json:545-546`、`:887`；`backend/engine.py:1275-1281`、`:2726-2729`、`:3093-3101`、`:3300-3311`。
- **根因**：直接 `predict_proba`，无 `CalibratedClassifierCV`；指标没有 Brier/ECE。era2 stacking test `precision=0.2435, recall=0.9497`，反推约 86% 测试行被判正；era2 GMM test anomaly rate 0.7018。引擎却用 0.52、0.56/0.68、0.58/0.60/0.62、0.35/0.5 等绝对阈值。
- **修复**：用 GroupKFold OOF 概率做 isotonic/Platt 校准，报告中加 Brier/ECE；阈值改为校准分的分位数；GMM 阈值改为分位数或按窗口滚动。

##### P1-M7 评估口径有污染，README 的“窗口外回测”表述过强

- **位置**：`ml_pipeline/train_era1_ancient.py:673-694`、`:1015-1025`、`:1244`；`models/era1/metrics.json:879`；`models/era2/metrics.json:1099`；`README.md:66`；`ml_pipeline/preprocess.py:195-204`。
- **根因**：
  - era1：`C` 在整个 val 上选择；回测窗口 -600~-300 完全落在 val -1000~-300；GMM 用 `X_train + anchors` 拟合，而锚点年份 -431~-403 在回测窗口内。`metrics.json` 却写“窗口纯样本外”。
  - era2：黑死病回测 `risk_rise_in_plague=false`，风险反而下降。
  - 剧本期在训练集内：era2 train 1000–1564、era3 1870–1918、era4 1970–2006，而剧本分别是 1348–1378、1905–1918、1997–2006；运行时 bundle 的预测是 in-sample/hindcast，`metrics.json` 的 test 段（如 era4 2015–2022）不是玩家实际体验的精度。
  - `preprocess.py` 的 `interpolate(method="linear", limit_direction="forward")` 对内部缺口使用后一个观测；注释说“仅前向填充”不准确，era3 特征存在未来值渗入。
- **修复**：导出以 `era_meta.start_year` 为 cutoff 的 bundle（或直接导出 backtest 模型）；era1 的 `C/ccp_alpha` 改在 train 内 GroupKFold 选择；GMM 锚点剔除窗口内年份；特征侧改 `ffill` 或把插值放进每个 fold 的训练段；README 区分“hindcast”和“out-of-sample”。

##### P1-M8 地图“发展流派/黑天鹅/kNN”对大多数政体是伪 ML 数据

- **位置**：`backend/engine.py:1102-1126`、`:1160-1169`、`:583-618`、`:656-672`；`frontend/js/hud/tutorial.js:73-74`。
- **根因**：小国 `cluster_id = (player_cluster_id + idx%2) % 3`，`cluster_label` 复制玩家，`gmm_score` 复制玩家，`is_anomaly=False`，`knn_tag=stance` 中文，`war_risk` 硬编码 0.78/0.52/0.16；邻国 KMeans 先用 `rel_cinc`、`relation`、`index` 手搓 proxy economy/military/society/diplomacy 和 proxy sliders；背景政体直接复制玩家 cluster/GMM/kNN，`war_risk=0`、`svm_win_rate=0`。UI 却称“KMeans 聚类出的经济体类型 / GMM 识别出的政策异常区域”。
- **修复**：要么用 `data/processed/eraN.csv` 为每个政体取真实特征跑 KMeans/GMM；要么把非主角/非邻国标为“无模型数据”并从 ML 图层灰掉，别用玩家数据与硬编码冒充。

##### P1-M9 宏观回归在多个指标上不如均值，且被手写滑块效应压过

- **位置**：`models/era1/metrics.json:461`（经济 test R²=-1.0688）；`models/era3/metrics.json:419`（军事 test R²=-0.7882）；`models/era4/metrics.json`（军事 test R²=-0.03）；`backend/engine.py:1219-1295`。
- **根因**：默认政策下 ML 宏观增量：era1 经济 -0.02、era2 -0.23、era4 +0.11；而手写 `slider_effect_scale` 与 `structural_headwind` 通常是 ±1~3（era1 `slider_effect_scale=1.8`）。ML 宏观在多数时代只是小修正，却被包装成“Ridge/GBDT/SVR 推演”。
- **修复**：要么把宏观模型作为唯一主驱动、手写效应降为小修正；要么在 UI 明确“ML 仅作参考”，并用归因瀑布展示模型贡献占比。

---

#### 玩法、平衡与漏洞

##### P1-G1 小国附庸收益三重叠加

- **位置**：`backend/engine.py:1261-1272`、`:1643-1661`。
- **根因**：`owned_extras` 统计所有 `territory_overrides` 中 owner=玩家的条目，包括 `status="vassal"`，每个 +0.6 经济/+0.4 军事；同一附庸又给 +0.8 经济/+0.6 军事；若再签贸易特许，再加 +0.7 经济。单个“附庸 + 特许”实际 +2.1 经济/+1.0 军事/回合；13 个小国理论上限约 +27.3/+13.0 每回合，严格压过预算系统。
- **修复**：`owned_extras` 只统计 `status=="annexed"`；附庸单独一份收益，并加维护费/忠诚度/上限；补“单附庸+特许 = 设计值”的测试。

##### P1-G2 无条款 `sue_peace` 绕过白和门槛，且自动档比勾选条款更赚

- **位置**：`backend/engine.py:788-800`、`:1822-1834`、`:2253-2316`；`frontend/js/hud/diplomacy.js:306-312`。
- **根因**：`can_peace = ws>=55 or ws<=-30 or turns>=2 or ws>=15`；只有无 `peace_terms` 时才检查 `will_accept`；`_execute_peace_treaty` 再按 warscore 自动选档。实测：战分 -31、交战 0 回合时，`white_peace` 选项显示“不可用：需交战满 2 回合或战分 ≥ +15%”，但不带条款调用 `sue_peace` 仍成功，并给“白色和平（社会 +2）”。胜利侧：`ws>=55` 自动给经济 +10/外交 +8/社会 +4 并割地；勾选 `cede_territory` 只给 +6/+5。
- **修复**：无条款调用也必须逐项检查 `_war_peace_options` 的 `available`；负战分在 -30~-45 应强制 `humiliate_concede`，不能白和；自动档奖励与条款奖励对齐。

##### P1-G3 AI 敌意动作无冷却，默认局被“每回合禁运/通牒”拖死

- **位置**：`backend/engine.py:2761-2812`。
- **根因**：只要 `risk>=0.62` 且 `rel<=-15`，每个邻国每回合都会执行 coalition/ultimatum/embargo；没有 cooldown，也不消耗 AI 外交点。实测 era1 默认局：科林斯、底比斯从第 2 回合起每回合禁运（各 -1.9 经济/-2 外交），斯巴达第 3 回合宣战；第 7 回合经济归零。era3 默认局：英国每回合最后通牒，第 9 回合外交 2.25 跌破 10。
- **修复**：每邻国至少 2–3 回合冷却；每回合全局最多 1 次敌意动作；AI 也消耗外交点或“敌意预算”；增加“关系改善后停止施压”的 hysteresis。补测试断言同一邻国不会连续两回合发通牒。

##### P1-G4 纵深固守是免费属性泵；破交封锁是永久自动削国；停战分红永不失效

- **位置**：`backend/engine.py:1931-1946`、`:2618-2630`、`:2062-2067`、`:3047-3075`、`:1252-1257`。
- **根因**：
  - `war_defensive` 每回合 +1.8 社会、+1.2 军事、+10 士气、-10 厌战、+2 前线（<10 时），没有经济成本。
  - `stance="blockade"` 会持续到改令，每回合自动 -15 补给、敌 CINC×0.96；实测只下一次封锁，6 回合后战分 10.2→57.3，法国 CINC 0.085→0.0633。
  - `status="truce"` 设置后从不把过期 truce 恢复为 active；`_compute_effective_deltas` 仍永久给停战分红。
- **修复**：固守加经济成本或取消永久属性收益；封锁每回合消耗外交点/经济，CINC 削减设上限并在停战后恢复；truce 到期自动恢复 active，并停止分红。

##### P1-G5 “军事威慑”严格负收益，`war_risk_delta` 从未被读取

- **位置**：`backend/era_configs/era1.json:610-614`；`backend/engine.py:2047-2069`。
- **根因**：`deterrence` 关系 -10、`war_risk_delta=+0.04`；引擎只应用 `relation_delta`，不读 `war_risk_delta`。实测对英国威慑：关系 -30→-40，风险 0.661→0.732，外交点 -1；没有任何正面效果。
- **修复**：接入 `war_risk_delta` 并改为降低风险，或删除该动作；若保留“威慑”，应给“敌国短期不敢宣战”的 flag/冷却。

##### P1-G6 事件对背景政体的关系效果被静默丢弃；事件 flag 基本不参与后续

- **位置**：`backend/engine.py:3025-3045`；`backend/era_configs/era1.json:723-726`；`backend/era_configs/era2.json:838-841`、`:857-860`。
- **根因**：`_apply_effects` 只遍历 `state.neighbors`；SYR/MAM 属于背景政体，关系效果永远匹配不到。`state.flags` 只被 `war_*` 和终局无战奖励消费；`plague_quarantine`、`sicilian_expedition`、`blank_cheque` 等事件 flag 没有后续分支。
- **修复**：为背景政体增加运行时关系表，或把关系效果写到 `minor_states[code]["inclination"]`；让事件 flag 参与后续事件/战争/危机判定。

##### P1-G7 era1/era2 终局年份比 `end_year` 早 2 年，`survive_to_year` 从未生效

- **位置**：`backend/era_configs/era1.json:104-106`、`:1142`；`backend/era_configs/era2.json:104-106`、`:1141`；`backend/engine.py:3121-3124`；`tests/test_all_eras_config.py:65`。
- **根因**：era1 `end_year=-401`、`total_turns=15`、`years_per_turn=2`，实际最后一年 `-431 + 14*2 = -403`；era2 声明 1378，实际 1376。`_end_check` 只看 `current_turn >= total_turns`，不读 `survive_to_year`。测试只断言 baseline 长度，反而把错误锁死。
- **修复**：era1/era2 改 `total_turns=16` 并补 baseline 末点，或调整 `years_per_turn`；`_end_check` 真正使用 `survive_to_year`；测试断言 `history_series[-1].year == end_year`。

##### P1-G8 era4 动态危机池形同虚设

- **位置**：`backend/engine.py:3093-3101`；`backend/era_configs/era4.json:1091`。
- **根因**：动态危机用 `stacking_risk >= 0.62` 触发；实测 era4 默认整局 stacking 约 0.07–0.08，从未触发动态危机；汇率闪崩/财阀违约/劳工抗议/滞胀全部看不到。
- **修复**：era4 改用 `bayes_crisis_prob`、GMM 异常、金融指标阈值多源触发；或单独做 IMF/外汇/财阀系统，不要复用“war risk”。

---

#### 前端、契约与发布

##### P1-F1 算法透视“当前局势”首次打开后永久不刷新

- **位置**：`frontend/js/game.js:355-364`；`frontend/js/hud/xray.js:141-143`；`frontend/js/hud/diplomacy.js:730-786`。
- **根因**：`fetchXray()` 只在 `!store.game.xray` 时调用；`nextTurn()` / `performDiplomacy()` 成功后都没有清空/重新拉取 `xray`。LDA/CART/kNN/特征归因停在第一次打开的那一回合，面板却写“回合结算后更新”。
- **修复**：每次 `nextTurn`/`performDiplomacy` 成功后，若 xray 面板曾打开则调用 `fetchXray()`；或给 `xray` 记录 `turn`，面板显示“截至第 N 回合”，过期时显示刷新按钮。

##### P1-F2 外交与推进回合可并发，前后端都可能用旧快照覆盖新状态

- **位置**：`frontend/js/game.js:254-264`；`frontend/js/state.js:295-303`；`backend/main.py:26-71`。
- **根因**：前端 `nextTurn` guard 不检查 `ui.diplomacyBusy`；`performDiplomacy` 在 await 后无条件 `store.setGame(patch)`。后端 6 个接口全是同步 `def`，FastAPI 线程池并发执行；`SimulationEngine` 持有单一 `state`，无锁。外交响应晚到会把 `mapStates/activeWars/diplomacyPoints/stateMetrics` 回退到上一回合，而 `currentTurn/year` 已是新值；后端并发也可能同时改同一 `GameState`。
- **修复**：`canAdvance` 加 `!ui.diplomacyBusy && !ui.startingEra`；`performDiplomacy` 加请求版本号/当前回合校验；后端给 `start_era/act_diplomacy/next_turn` 加 `RLock` 或改成单线程队列。

##### P1-F3 刷新/重开后无法恢复后端对局，toast 却宣称“关闭页面可保留”

- **位置**：`frontend/js/main.js:194-199`；`frontend/js/state.js`（只持久化 UI）；`frontend/js/hud/menu.js:528`；`backend/main.py`（无状态快照接口）。
- **根因**：前端对局状态只在内存；`probeActiveGame()` 只用于弹 toast；刷新后 `store.game.eraId` 为空，菜单没有“恢复对局”；后端对局仍在但无法取回。
- **修复**：新增 `GET /api/turn/state` 返回与 `_start_payload` 同构的快照；菜单在 `has_active_game` 时显示“恢复对局”。若本期不做，删除“关闭页面可保留”文案，并在选择剧本前二次确认“将覆盖后端对局”。

##### P1-F4 `--check-only` 只检查 HTTP 200，模型缺失也能自检通过

- **位置**：`run.py:146-158`、`:161-177`；`backend/inference.py:125-152`；`ChronicleML.spec:13-32`；`requirements.txt:4-7`。
- **根因**：`verify_endpoints` 只看 `/` 与 `/api/models/guide` 状态码；`ModelGateway._load` 捕获所有异常降级为 fallback，但 `/api/models/guide` 在 fallback 下仍返回 200。打包若漏了 `joblib`/某个 bundle，`--check-only` 仍 `exit 0`。requirements 只有下限，bundle 由 sklearn 1.9.1/joblib 1.6.0 训练，旧版本可能反序列化失败并静默 fallback。
- **修复**：解析 `/api/models/guide`，要求四个 `model_status[era]["fallback_mode"] is False`；抽查地图/前端关键资源；`ChronicleML.spec` 显式加入 `joblib`；固定训练版本或加版本硬失败。

##### P1-F5 外交卡战局胜率与战时司令部不一致；宣战确认缺少 `player_cinc`；和谈徽标阈值与后端不一致

- **位置**：`frontend/js/hud/diplomacy.js:492`、`:565`、`:306-312`；`backend/engine.py:3520-3541`、`:792`。
- **根因**：
  - 战局卡 `winRate` 只取 `neighbor/mapState.svm_win_rate`（基础军力），不使用 `war.svm_win_rate`（含盟友/动员/士气/补给）；战时司令部与指挥条使用战时值。
  - 宣战确认读 `eraMeta.player_cinc`，但 `_era_meta_payload` 未下发该字段，国力份额整行永不显示。
  - “割地求和”前端判定 `ws<=-45`，后端接受门槛 `ws<=-30`；-35% 时前端说“战分不足”，后端其实可谈。
- **修复**：战局卡优先用 `activeWarFor(code)?.svm_win_rate`；`_era_meta_payload` 增加 `player_cinc`；统一和谈阈值为后端常量或从后端返回。

---

### 2.3 P2 优化项

| 位置 | 问题 | 修复 |
|---|---|---|
| `backend/era_configs/era4.json:1112-1119` | 胜利描述写“经济推回 45 以上”，实际 `victory_min_state_metrics.economy=50` | 改文案为 50，或把阈值改为 45，并同步 `metric_specs` 与测试 |
| `docs/CONTRACT.md:46`；`backend/engine.py:792,1430` | 契约写“+55 大胜割地 / -45 割地求和”，引擎手动条款是 +45 / -30 | 统一契约与实现；在 UI 标出 20/25/30/45 四档 |
| `backend/engine.py:3301-3311` | `badge_cart` 对数字 `"1"` 恒真、`badge_knn` 恒真、`badge_kmeans` 恒真、`badge_gbdt` 与 GMM 重复 | 用真实叶类/匹配质量/簇距离判断；给每个徽章加失败条件 |
| `backend/engine.py:3043-3045` | 事件 flag 只存不消费 | 让 `plague_quarantine`、`sicilian_expedition` 等改变后续事件/战争/危机 |
| `backend/inference.py:204-206` | `military_ratio`、`cinc_diff`、`relation_target` 计算后不在 `feature_names` 中，属于死特征 | 删除或加入训练/契约；避免“看起来有特征” |
| `frontend/js/hud/event.js:73-74` | 展示 `effects.budget_delta`，但后端 `_apply_effects` 不处理 | 实现预算变动或删除展示 |
| `frontend/styles/tokens.css:83`；`base.css:336-340`；`overlays.css:12` | toast 与 overlay 同为 z-index 1200，overlay 后绘制，警告被菜单/事件卡遮住 | toast 提到 1400，或在 overlay 内渲染关键警告 |
| `frontend/js/hud/endreport.js:82-85` | 终局复盘默认 `dismissible:true`，Esc/遮罩关闭后无重新打开入口 | 设 `dismissible:false`；顶栏/菜单增加“终局复盘” |
| `frontend/js/hud/tutorial.js:338-342` | 标题页点教程静默 `startEra('era3_imperial')`，会覆盖后端对局 | 先确认/选剧本；教程结束回主菜单 |
| `frontend/js/game.js:201-206` | `showIntro:true` 时只打开简报，不打开同回合 `activeEvent`；era2/4 起始事件要等点“推进”才弹 | 简报关闭后检查 `activeEvent` 并打开事件卡 |
| `backend/main.py:18-24` | CORS `allow_origins=["*"]`，本地 API 无鉴权，任意网页可控制对局 | 移除 CORS（前端同源）或只允许 `127.0.0.1` |
| `run.py:49-53` | `find_free_port` 先 bind 后 close，存在端口 TOCTOU；占用时白等 60s | 轮询时检查 `server.started`/线程存活，失败立即报错 |
| `ChronicleML.spec:13-32` | `hiddenimports` 未显式列 `joblib`；`inference.py` 延迟导入异常被吞 | 加 `joblib`，并用 P1-F4 的 fallback 校验验收 |
| `tests/test_gameplay_ml.py:525-607` | AFK/聪明策略测试不检查 `fallback_mode`，fallback 也能通过；聪明策略硬编码 sliders/events | 测试开头断言真实 bundle；把规则测试与模型测试分离 |
| `tests/test_all_eras_config.py:196-223` | “所有历史事件触发”只断言 `seen` 非空 | 断言 `expected_titles ⊆ seen` 且年份在剧本区间 |
| `frontend/vendor/leaflet.js:2,5`；`echarts.min.js:11,43,45` | 含 `http://www.w3.org/...` 命名空间与许可证 URL；非网络请求，但按字面红线全文 grep 会失败 | 验收脚本白名单 XML 命名空间/许可注释；不要删除 vendor 的 SVG 命名空间 |
| 前端全局 | 没有浏览器级 E2E；slider、xray、resume、竞态都无自动化测试 | 加 Playwright/轻量 DOM 测试，至少覆盖 P0-3、P1-F1、P1-F2 |

---

## 3. 游玩机制深度诊断

### 3.1 四时代节奏

#### era1 古典雅典：最锋利，也最劝退

- 默认/AFK 局第 7 回合（前 419 年）经济归零失败；聪明策略能赢，但终局社会 25.1，仅比目标 25 高 0.1，容错极低。
- 开局 `war_risk=0.8424`，实际是“崩溃风险”；斯巴达、科林斯、底比斯从第 2–3 回合起每回合通牒/禁运，玩家必须把 3 点外交全部投入关系才能避免必崩。
- 历史事件“雅典大瘟疫”的史实选项直接 -8 经济/-5 军事/-6 社会，紧接着斯巴达宣战；玩家如果按“史实”标签走，几乎必败，但 UI 没有提示“这是历史失败路径”。

#### era2 文艺复兴威尼斯：叙事最强，目标最硬

- 默认局第 12 回合（1370 年）社会 23.2 跌破 25 失败；聪明策略终局 90.8/45.5/86.1/62.2，说明有明确解，但经济目标 65 需要长期高投入。
- 黑死病/热那亚封锁/黎凡特商道三事件叙事完整；但 `war_risk` 模型是 GDP 危机标签，黑死病回测 `risk_rise_in_plague=false`，危机预警并没有真正捕捉瘟疫。
- 战争 outcome 模型 val=0、test=2，基本不可用于战局；威尼斯的海权/商路特色更多体现在事件文本和贸易分红，而不是独立机制。

#### era3 近代德意志：ML 与战争系统最完整，但外交是跑步机

- era3 的 `war_onset_next` 是四时代唯一真开战标签，test AUC 0.719、war outcome AUC 0.798，是 ML 最可信的一版。
- 默认局第 9 回合（1913 年）外交 2.25 跌破 10 失败：英国每回合最后通牒 -3 外交/-2 社会，玩家必须持续“遣使修好”才能活，内政/战争选择被压缩。
- 小国保卫战（荷兰 vs 英国、比利时 vs 法国）能连续 8+ 回合刷同一类战报，最终多数变成附庸；玩家不干预也没有明显损失，属于“背景噪音”而非战略选择。

#### era4 现代韩国：主题最好，机制最空

- 默认局终局经济 37.9 < 50 失败；聪明策略 63.4/61.9/50.9/60.3 可胜，说明经济滑块有解。
- stacking risk 全程约 0.08，动态危机池（汇率闪崩、财阀违约、劳工抗议、滞胀）从未触发；战争系统几乎不参与，IMF 还能被当军事目标宣战。
- 1997 亚洲金融危机、财阀重组、IMF 条件性这些主题目前主要靠三个历史事件文本承载，缺少外汇储备/资本账户/财阀负债/IMF 条款的独立状态机。

### 3.2 五大系统当前短板

| 系统 | 当前优点 | 主要短板 |
|---|---|---|
| **内政** | 4–5 条政策、预算分段条、300ms 预览、双轨折线 | 政策条拖拽中断；负成本滑块同时给预算空间和正收益；ML 宏观被手写效应压过；GMM 异常惩罚合法极端组合；预算在 era1/2/4 几乎不构成取舍 |
| **外交** | 关系门槛 + 四源 ML 接受度拆解 + 拒绝不扣点 | AI 敌意动作无冷却；休战可撕毁；威慑是负收益；接受度用未校准分数；玩家 3 点/回合被“关系跑步机”锁死；背景政体关系效果丢失 |
| **战争** | 前线/补给/士气三维、敌军姿态、战术克制、大国纵深、和约条款 | 战术指令即时效果 + 回合结算双重计算；纵深固守免费属性泵；破交封锁永久自动削国；战争赔款可循环；战局卡胜率与司令部不一致；era1/2/4 的 SVM 决算不可信 |
| **小国** | 独立→施压→保卫战→附庸/吞并多阶段生态；地图高亮；5 种外交动作 | 附庸收益三重叠加；小国生命周期多数是背景噪音；ML 标签（cluster/GMM/kNN）是硬编码/复制玩家；没有维护费、忠诚度、叛乱；玩家不干预也几乎无后果 |
| **ML 透视** | Stacking 圆桌、GMM 刻度、LDA 投影、CART 判词、kNN 史鉴，视觉叙事强 | CART 叶类可能判反、显示 z 值；LDA 类别由特征自身定义；kNN 在 era1/4 剧本期 0 参考；地图 ML 层对多数政体是伪数据；xray 首次打开后不刷新；无校准/不确定性 |

---

## 4. 新增功能与改动功能提案

### 4.1 Quick Wins（1–2 次迭代可落地，体感提升大）

| 提案 | 解决的痛点 / 提升的乐趣 | 具体交互与规则 | ML 结合 | 性价比 |
|---|---|---|---|---|
| **1. 模型体检徽章 + 诚实标签** | 玩家/答辩者不知道哪个模型可信；当前“开战风险”名不副实 | 每个模型旁显示测试 AUC/Brier 与“可信/仅参考/已回退”；`fallback_mode` 时灰掉“trained”标签 | 用现有 `metrics.json` + 校准分数；AUC<0.55 的模型只作展示，不驱动 AI | 低工作量 / 高可信度提升 |
| **2. 政策归因瀑布** | 玩家不知道为什么预览是 -2.17 经济；ML 像黑箱 | 把 `projected_deltas` 拆成“ML 宏观 + 滑块直接效应 + 结构逆风 + 条约红利 + 风险拖累”五段堆叠条 | `predict_macro_step` 输出与 `_compute_effective_deltas` 各项直接可视化；可加 SHAP/系数归因 | 低 / 高 |
| **3. 战局胜率单一真相** | 外交卡、战时司令部、指挥条显示不同胜率；玩家无法判断该战该和 | 战局卡优先 `activeWar.svm_win_rate`，并列出盟友/动员/士气/补给修正；休战倒计时直接显示 | 用 `_war_outcome_for` 同一函数；把 `raw_svm_proba` 与先验权重展示出来 | 低 / 高 |
| **4. AI 敌意冷却与意图预告** | 每回合被禁运/通牒，感觉不讲理；era1/era3 默认局被拖死 | 每个邻国 2–3 回合最多 1 次敌意动作；外交卡显示“压力 2/3，下回合可能通牒”；关系改善后停止 | 用 `war_risk` + 关系的 hysteresis；把 AI 动作变成可读的“意图条” | 低 / 高 |
| **5. X-Ray 刷新 + 原始值 + 快照标签** | 透视面板永久停在第一回合；CART 显示 z 值 | 每次 `nextTurn`/外交后自动刷新；CART 显示原始滑块值与反变换阈值；顶部标“截至第 N 回合” | 原始值/阈值反变换；xray 结果带 `turn` 与 `model_status` | 低 / 高 |
| **6. 政策条拖拽与键盘修复** | 核心操作第一次拖动就断 | 移除 `sliders` 整列重绘；只更新当前行；方向键连续调节；加“重置为默认/历史路径”按钮 | 无模型依赖，但让 300ms 预览真正可用 | 低 / 极高 |
| **7. 事件 flag 链** | 三选一之后没有后果；历史事件彼此孤立 | 用已有 `flags` 改后续事件选项/战争风险/和约条件；例如 `plague_quarantine` 降低后续瘟疫损失，`sicilian_expedition` 提高羊河海战失败概率 | 用 flag 作为模型额外特征或规则门控；可在 X-Ray 显示“历史分支标记” | 低–中 / 高 |
| **8. 休战/赔款一次性化** | 休战无约束、赔款可循环 | 休战倒计时强制；赔款每目标一次；破约需“背盟”确认与惩罚 | 无模型依赖，但保护战争系统可信度 | 低 / 极高 |

### 4.2 深度玩法升级（中大型系统新增/重构）

| 提案 | 解决的痛点 / 提升的乐趣 | 具体交互与规则 | ML 结合 | 性价比 |
|---|---|---|---|---|
| **1. 战争迷雾与情报不确定性** | 现在所有邻国 `war_risk` 精确可见，外交变成“读数字”；缺乏情报博弈 | 邻国意图分为“传闻/研判/确认”；玩家用外交点或情报机构提升可见度；显示校准区间而非单点概率 | 用校准后的概率 + conformal/quantile 区间；情报等级决定显示区间宽度；把“不确定性”本身做成资源 | 中 / 极高（最像大战略） |
| **2. 内阁辩论 / What-if 沙盘** | 四位大臣只是柱状图，玩家不能“用”他们；X-Ray 不可操作 | 玩家选择“听线性/树/SVM/MLP 谁的”，获得不同政策建议；可拖动“假设滑块”看 LDA/CART/kNN 变化，不提交回合 | 四模型 + Stacking 元学习；SHAP/ICE 做单特征反事实；模型分歧越大，内阁事件越可能触发 | 中 / 高 |
| **3. 历史分支链 + 生存模型** | 事件 flag 不消费；历史只是文本 | 每个时代 3 条分支（如雅典：提洛同盟/西西里/羊河）；flag 决定后续事件、邻国态度、终局评语；用生存模型估计“还能撑几回合” | 用时间到事件模型/生存分析（Cox/RSF）输出“崩溃倒计时分布”；与现有 2 回合缓冲结合 | 中–高 / 高 |
| **4. era4 IMF/财阀金融系统** | 现代主题被简化成经济滑块；IMF 还能当军事敌人 | 新增外汇储备、外债/短债、资本账户、财阀负债、IMF 条款五状态；每回合有利率/汇率/违约判定；财阀重组有政治成本 | 用 GMM/regime switching 做金融危机状态；信用风险模型预测违约；Bayes 后验做“何时接受救助” | 高 / 极高（最贴课程主题） |
| **5. 战争后勤/兵种克制** | 现在战争是“前线+补给+士气”三条槽，战术克制表只有 8 条 | 增加兵种/舰队组成、补给线长度、战线宽度；玩家选择“主力决战/围城/破交/游击”；敌军 AI 也有 composition | 用多分类 GBDT/多项 Logistic 预测战斗结果；用约束/单调性保证兵种克制；X-Ray 展示“这场战斗为什么赢” | 高 / 高 |
| **6. 真实地图 ML 层** | 地图 KMeans/GMM/kNN 对多数政体是伪数据 | 用 `data/processed/eraN.csv` 给每个政体取当年真实特征，跑真实 KMeans/GMM；无数据政体灰掉并标“无模型数据” | 真实面板 + 真实聚类；kNN 参考按年份分层；地图点击可看“这个国家为什么在这个流派” | 中 / 高（答辩视觉最直观） |

---

## 5. 建议执行路线图（按 ROI 从高到低）

### Top 1：先做“ML 诚实性”修复（P0-1 / P1-M1~P1-M9）

**为什么第一**：课程答辩最容易被问“你的模型到底预测什么、为什么 AUC 0.35 还上线、为什么开战风险和游戏行为不一致”。这组问题不修，后面所有玩法都会被质疑。

**第一步**：

- 把 `war_risk` 拆成 `crisis_risk` 与 `war_onset_risk`；era2/era4 若无真实战争标签，UI 明确改名，AI 宣战不要用它。
- 给每个模型加 `test_auc/brier` 门槛；AUC<0.55 的模型只展示、不驱动。
- 修 era2 量纲、era1 政策分布、CART 叶类/原始值、kNN 剧本期参考。

**预期**：答辩时能说“哪个模型可信、哪个只作参考”，而不是被一个 0.35 AUC 的 SVM 拖垮。

### Top 2：修战争/经济漏洞（P0-2 / P1-G1~P1-G4）

**为什么第二**：这些是会毁掉整局体验的“永动机”，而且修复成本低。

**第一步**：

- 休战期禁止宣战；赔款一次性；附庸收益去重。
- AI 敌意动作加冷却；纵深固守加成本；破交封锁加每回合成本/上限；truce 到期恢复 active。
- 补 4 条回归测试：休战宣战失败、单附庸收益=设计值、无条款和约门槛、封锁 6 回合战分上限。

**预期**：玩家不能再靠“宣战→赔款→再宣战”绕过整个内政系统。

### Top 3：修核心 UX 与状态机（P0-3 / P1-F1~P1-F4）

**为什么第三**：政策条拖拽、X-Ray 过期、刷新丢局、外交/回合竞态，是玩家每天都会碰到的“产品级”问题。

**第一步**：

- 删除 `sliders` 整列重绘订阅；只更新当前行。
- `nextTurn`/`performDiplomacy` 后刷新 xray；`canAdvance` 加 `diplomacyBusy`。
- 后端加 `RLock`；新增 `GET /api/turn/state` 与菜单“恢复对局”。
- `--check-only` 校验 `fallback_mode=false`。

**预期**：从“能玩”变成“敢连续玩 15 回合”。

### Top 4：四时代节奏与引导（P1-G3 / P1-G7 / P1-G8）

**为什么第四**：现在 era1 默认局第 7 回合必崩、era3 第 9 回合被英国通牒拖死、era4 没有动态危机；不是数值“难”，而是玩家不知道自己在走失败路径。

**第一步**：

- 修正 era1/era2 终局年份并重调 baseline。
- 给开局加“历史失败路径预警”：默认滑块/史实事件会触发哪些风险，用 1 页简报说明。
- era3 降低 AI 通牒频率；era4 用 Bayes/GMM/金融指标触发动态危机，或明确“本时代无战争，只有金融战”。

**预期**：首局留存与演示效果提升最大。

### Top 5：把 ML 展示层做成“真透视”（P1-M8 / P1-M9 + 深度提案 1/2/6）

**为什么第五**：在诚实性和玩法稳定后，再把“X-Ray/地图 ML 层”做成真正的差异化亮点。

**第一步**：

- 用真实面板给每个政体跑 KMeans/GMM；无数据政体灰掉。
- CART 显示原始值/反变换阈值；LDA 改名为“当前态势投影”或用下一期标签。
- 加“政策归因瀑布”“战局胜率修正条”“内阁 what-if”三个低风险高感知功能。

**预期**：答辩演示从“模型柱状图”升级为“玩家能看懂、能反制、能讲清”的 ML 沙盘。

---

## 6. 附录：验证记录与测试盲区

### 6.1 验证记录

- `pytest -q -p no:cacheprovider`：**78 passed**，58.35s；未修改任何源码。
- 只读推演（`.venv` + 真实 bundle）：
  - era1 默认局第 7 回合失败；聪明策略第 15 回合胜，社会 25.1 vs 目标 25。
  - era2 默认局第 12 回合失败；era3 第 9 回合外交 2.25<10 失败；era4 终局经济 37.9<50 失败。
  - era1 默认 `war_risk=0.8424`，训练均值政策 `0.5706`；`civic_admin +20` → 风险 +0.176。
  - era4 USA 关系 40→70：全局风险 0.259→0.493；`raw_svm_proba` 强方 0.1813。
  - 休战期再宣战成功；宣战后一次强攻 + 赔款 + 再宣战可循环。
  - era1/era4 kNN 剧本期参考切片数均为 0。
- 未发现经典“特征→标签”泄漏；四时代 Stacking 均正确传入 GroupKFold `split_indices`，预处理器只在训练段 fit。问题集中在**标签语义、训练/推理口径、评估口径与展示层**，而不是训练集切分本身。

### 6.2 测试盲区

- `tests/test_gameplay_ml.py:525-607` 的 AFK/聪明策略测试不校验 `fallback_mode`；fallback 也能通过。聪明策略硬编码了每个时代的 sliders 与事件选项，本质是“隐藏 golden path”，不能证明玩家能 discover。
- `tests/test_all_eras_config.py:196-223` 的“所有历史事件触发”只断言 `seen` 非空；era2/era4 仅靠开局事件就能满足。
- `tests/test_all_eras_config.py:65` 只验证 baseline 长度，不验证首尾年份，反而锁死 era1/era2 的终局年份错误。
- 未覆盖：休战期宣战、无条款和约、附庸收益叠加、背景政体关系事件、地图 `svm_win_rate` 与真实战局一致性、破交封锁持续生效、AI 主动宣战分支、`humiliate/liberate/white` 和约分支、预算边界/负成本抵扣。
- 没有浏览器级 E2E；前端 250KB JS 的核心交互（slider、xray、resume、竞态）全部无自动化测试。

---

## 7. 结论

**建议先修 P0/P1 的“可信度”与“漏洞”，再谈深度玩法。**  
当前项目已经具备很好的演示骨架：四时代、真实历史数据、离线 bundle、完整战争/外交/事件闭环、78 个测试。真正需要优先解决的是：

1. **让模型说真话**：标签、量纲、校准、评估口径、展示值必须一致；
2. **让规则可反制**：休战、赔款、附庸、AI 敌意动作不能形成无限循环；
3. **让核心操作可靠**：滑块、X-Ray、恢复对局、并发状态机不能在产品层掉链子。

完成这三步后，再把“战争迷雾/情报不确定性”“内阁 what-if”“历史分支链”“era4 金融系统”做成差异化亮点，课程答辩会从“模型柱状图”升级为真正可讲、可玩、可复现的 ML 大战略沙盘。
