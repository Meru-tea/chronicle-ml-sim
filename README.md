# Chronicle ML Sim · 跨时代治国模拟

一个**完全离线**的历史治国推演沙盘：玩家在四个真实历史压力窗口中拖动内政政策滑块、处理历史/动态危机、开展外交，后台用真实训练的 scikit-learn 模型包实时回答「这一政策会把国家推向战争、复兴还是崩溃」，并打开算法透视查看 Logistic 归因、CART 判词、LDA 决策空间、GMM 黑天鹅刻度与 kNN 历史镜像。

前端为原生 ES Module + 本地 Three.js WebGL（`frontend/vendor/three.module.min.js`、`frontend/js/map/*`、`frontend/styles/map-webgl.css`）与 ECharts，后端为 FastAPI + 单进程状态机，**无任何外网 CDN、在线瓦片或联网推理依赖**。启动后即可断网运行。

---

## 1. 四时代剧本

| 时代 | `era_id` | 皮肤 | 主角国 | 核心邻国 | 年份 | 回合 | 历史命题 |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| 古典时代 | `era1_ancient` | `era1` | 雅典 `ATH` | 斯巴达、波斯、科林斯、底比斯 | 前431–前403 | 15 | 伯罗奔尼撒战争、雅典瘟疫与提洛同盟的财政极限 |
| 中世纪与文艺复兴 | `era2_renaissance` | `era2` | 威尼斯 `VEN` | 奥斯曼、热那亚、神圣罗马帝国、教皇国 | 1348–1376 | 15 | 黑死病冲击、热那亚海上封锁与泻湖商业复兴 |
| 近代列强 | `era3_imperial` | `era3` | 德意志帝国 `DEU` | 大英帝国、法国、俄国、奥匈 | 1905–1918 | 14 | 两线作战、军备竞赛与 1914 总动员 |
| 现代金融 | `era4_modern` | `era4` | 韩国 `KOR` | 美国、日本、中国、IMF | 1997–2006 | 10 | 亚洲金融危机、财阀重组与产业升级 |

每个时代拥有独立 `backend/era_configs/eraN.json`：初始四维指标、政策滑块与预算成本、真实历史基线、邻国关系序列、历史事件三选一、动态危机池、胜负条件、评分带与四时代共用的模型图鉴章节定义。

---

## 2. 《机器学习》第 3–10 章算法映射矩阵

图鉴接口 `GET /api/models/guide` 按教材章节顺序返回 **四份 `models/era1..era4/metrics.json` 的真实测试集指标**，并附 `ccp_alpha_curve` 供前端直接绘制 CART 剪枝曲线。

| 章节 | 算法 | 运行时职责 | 主要产物 / 指标 |
| :---: | :--- | :--- | :--- |
| 3 | 对数几率回归 / 岭回归 | 开战概率、四维宏观变化量线性基线；`coef_` 直接归因 | `war_risk_model`、`macro_regressor` 的 accuracy / ROC-AUC / R² |
| 4 | CART / 随机森林 / GBDT | 提取真实树路径生成史官白话判词；非线性宏观推演 | `cart_model`（含 `ccp_alpha_curve` 代价复杂度剪枝）、`macro_regressor` |
| 5 | RBF SVM / SVR | 宣战后的胜率决算；经济/宏观 SVR 回归 | `war_outcome_model`、`macro_regressor` |
| 6 | 多层感知机 | 神经网络大臣风险票；MLP 宏观回归 | `neural_minister`、`macro_regressor` |
| 7 | GaussianNB | 当前状态与政策下的动态危机后验概率 | `event_bayes_model` |
| 8 | Stacking / AdaBoost / 随机森林 | 四顾问 out-of-fold 预测经 Logistic 元学习器熔炼为 `stacking_consensus` | `stacking_model`、`cabinet_models` |
| 9 | KMeans / GaussianMixture | 发展流派着色；GMM 第 5 百分位对数似然异常检测 | `kmeans_model`、`gmm_model` |
| 10 | LDA / kNN | 1D/2D 安全–危机投影与分界；检索 3 条最相似历史切片 | `lda_model`、`knn_model` |

统一加载入口为 `models/<era>/bundle.joblib`，契约见 `docs/CONTRACT.md` 第 3 节。四个时代全部为 `fallback_mode=false`、`model_status="trained"`；只有 bundle 缺失或损坏时才降级为启发式，并在每个响应与图鉴中显式标记。

**模型包选择**：默认使用 **v1** bundle（与历史行为一致）。v2/v3 是可选扩展，必须显式开启：设置环境变量 `CHRONICLE_MODEL_BUNDLE=v2`（或 `v3`），或在对应 `backend/era_configs/eraN.json` 顶层写 `"model_bundle": "v2"`（或 `"v3"`）；环境变量优先于剧本配置。未设置时不会加载 v2/v3。三套 bundle 的扩展键见 `docs/CONTRACT.md` §3.1。

### 六类游戏内模型反馈

- **内阁圆桌**：Logistic / 决策树 / RBF SVM / MLP 四位大臣的风险票 + Stacking 元共识（era3 为开战风险，其余时代为危机风险，见 `era_meta.risk_semantics`）。
- **LDA 决策空间**：当前局势投影点、真实历史切片散点（`safe_points` / `crisis_points`）与 `boundary_x` 分界。
- **GMM 黑天鹅刻度**：对数似然 vs 训练集第 5 百分位阈值，异常时触发宏观效果惩罚与动态危机。
- **CART 史官判词**：遍历真实 `tree_` 得到每条 `特征 值 → 阈值` 路径，输出中文判词。
- **kNN 史鉴**：历史国家/年份/标签/距离，点击邻国可看到对应 kNN 标签。
- **战局决算**：era3 使用校准后的 RBF SVM（`war_outcome_trusted=true`）；era1/2/4 的 `war_win` 不是真实战争胜负，统一退回兰彻斯特先验并在 UI 标注「先验估算」。

**风险通道与可信度（v4）**：`war_risk` 保持向后兼容的时代语义（era3=开战、其余=危机），另下发两条显式通道：

- `risk_channels.war_onset`：AI 宣战 / 敌意行动消费；era3 为模型概率，era1/2/4 为关系+国力+同盟/停战规则分。
- `risk_channels.crisis`：动态危机/GMM 触发消费；era1/2/4 为原危机模型，era3 为 Stacking 共识。
- `model_status.war_outcome_trusted`：只有 era3 为 true；其余时代战报不得再声称 RBF SVM。
- `model_status.macro_reliability`：测试 R² 为负的宏观指标在运行时回退 0.0，并在透视/图鉴标注「弱于均值基线，已回退」。
- `war_risk_calibrator` / `stacking_calibrator`：四时代 v1 bundle 内置 isotonic 校准器（Stacking 用外层 GroupKFold OOF 拟合）；运行时 0.68/0.62 阈值会映射到校准空间。校准只改善 Brier/ECE，不改变 AUC。

---

## 3. 真实历史数据与防泄露实验设计

| 时代 | 面板 | 真实来源 | 规模 |
| :--- | :--- | :--- | :--- |
| `era1` | `data/processed/era1.csv` | Seshat Equinox 工作簿（政体/军事/行政/外战编码） | 922 行 × 192 政体 × 24 NGA，前 13600–公元 500 |
| `era2` | `data/processed/era2.csv` | Maddison Project 2023 + Seshat 面板 | 1000–1700，12 国 |
| `era3` | `data/processed/era3.csv` | COW NMC v7 / Formal Alliances v4.1 / MID v5.0 | 1870–1939，25 国 |
| `era4` | `data/processed/era4.csv` | World Bank WDI API v2（11 指标） | 1970–2022，47 国 |
| 地图 | `data/maps/world_*.geojson` | `aourednik/historical-basemaps`（CC-BY-SA 4.0）+ 手工补全政体 | 4 份，899KB–1.54MB（0.86–1.47MiB） |
| 省界 | `data/maps/eraN/provinces.geojson` | 由政体边界 Voronoi/真实行政区细分生成 | 4 份，793KB–3.08MB；era3 约 2.66MB、era4 约 3.08MB |

`tests/test_e2e_all_eras.py` 的大小断言仅针对 `world_*.geojson`（阈值 2500KB）；WebGL 实机加载的是 `data/maps/eraN/provinces.geojson`（最大 era4 约 3.08MB），该断言不覆盖省界文件。

防泄露纪律（四个训练脚本一致）：

1. **时序切分**：按年份排序，前 70% 训练 / 中 15% 验证 / 后 15% 测试，切点落在年份边界，绝不随机打乱。
2. **训练期拟合**：插补、标准化、特征选择全部封装在 `sklearn.pipeline.Pipeline`，只在训练年份 `fit`。
3. **分组泛化**：`GroupKFold(5)`，era1 按 `polity_id`、era2/3/4 按 `country_code` 分组，同一政体不跨折。
4. **只回看过去**：运行期与训练期特征均为当年横截面或同国 expanding（≤t）统计；宏观标签为下一期差分。
5. **窗口外回测**：era1 古典崩溃预警、era2 1348 黑死病、era3 1914 德意志、era4 1997 韩国，模型/GMM/预处理只 fit 于窗口前数据。
6. **剪枝而非过拟合**：CART 用 `ccp_alpha` 代价复杂度剪枝，`metrics.json` 保存完整 alpha / 叶数 / 深度 / 验证集得分曲线。

> **评测边界**：第 5 条的回测模型与线上 `bundle.joblib` 不是同一训练集。四个剧本窗口在主 `war_risk` 时序切分中分别落在验证集（era1）或训练集（era2–4），因此主测试集指标不能当作剧本窗口的样本外成绩。`reports/MODEL_AUDIT.md` 现在同时给出：
> - **剧本窗口 hindcast**（现有 bundle 在窗口内的表现，非 OOS）；
> - **cutoff 回测**（只用在窗口前数据拟合的固定 Logistic 基线）：era1 AUC 0.568、era2 0.618、era3 **0.523**、era4 0.768。era3 的 cutoff 基线接近随机，说明线上 0.71 的测试 AUC 不能外推为“能预测 1905–1918 的开战”。
> - **isotonic 校准**：测试 Brier/ECE 四时代均下降，但校准不改变 AUC，也不能替代重训。

`data/raw/` 中的原始压缩包与下载 CSV 不入库；`data/processed/` 的清洗面板与 `models/*/metrics.json` 入库，保证离线可复现实验结论。

---

## 4. 目录结构

```text
Chronicle-ML-Sim/
├── backend/
│   ├── main.py            # FastAPI 入口：12 个 API + 静态前端/地图托管
│   ├── engine.py          # 跨时代状态机（无时代分支，全部由 era_config 驱动）
│   ├── inference.py       # ModelGateway：真实 bundle 优先，降级路径显式标记
│   ├── polities.py        # 政体注册表（tier/regime_class/别名去重）
│   ├── subjects.py        # 附庸、朝贡国与殖民地
│   ├── wars.py            # 泛化多方战争记录与 AI 战争
│   ├── peace.py           # 单轮积分预算和谈与条款履约
│   ├── event_engine.py    # 声明式动态事件引擎
│   ├── minor_country_fsm.py # 背景小国自主行动状态机
│   ├── schemas.py         # Pydantic v2 请求/响应契约
│   ├── paths.py           # 源码/PyInstaller 双模式资源路径
│   └── era_configs/       # era1..era4 JSON 剧本
├── frontend/
│   ├── index.html
│   ├── js/{api,charts,game,state}.js
│   ├── js/map/{index,renderer,shaders,labels,picker,lut}.js  # Three.js WebGL 地图
│   ├── js/hud/{domestic,diplomacy,subjects,peace,province,regime,xray,guide,shell,...}.js
│   ├── styles/{base,era1..era4,map-webgl,hud,dock-nav,overlays,tokens}.css
│   └── vendor/{three.module,echarts}.min.js  # 本地第三方库，无 CDN
├── ml_pipeline/           # 数据抓取、清洗、四时代训练脚本
├── data/
│   ├── maps/              # world_*.geojson（0.86–1.47MiB）+ eraN/ 省界/地形/边界场
│   └── processed/         # 四份真实历史面板 CSV
├── models/era1..era4/     # bundle.joblib + metrics.json + 招牌模型
├── tests/                 # 后端核心、四时代配置、启动器、全链路验收
├── docs/CONTRACT.md       # 接口/模型/地图单一真相源
├── run.py                 # 桌面端 / 浏览器 / 自检唯一启动入口
├── ChronicleML.spec       # PyInstaller 目录模式打包规格
├── requirements.txt       # 运行期依赖范围
└── requirements.lock      # 当前验证环境的精确版本
```

---

## 5. 本地开发与运行

推荐 Python 3.11+，先安装依赖：

```bash
pip install -r requirements.txt
```

### 5.1 桌面窗口（默认）

```bash
python run.py
```

后台线程启动 uvicorn，再用 pywebview 打开原生窗口；窗口关闭即退出。

### 5.2 浏览器调试

```bash
python run.py --web
# 指定端口
python run.py --web --port 8123
```

自动打开系统浏览器并保持服务，按 `Ctrl+C` 退出，可配合浏览器 DevTools 调试 `frontend/js/*.js`。

### 5.3 无界面自检

```bash
python run.py --check-only
```

后台起服务，校验 `GET /`、`GET /js/main.js`、`GET /styles/tokens.css` 均返回 200，并解析 `GET /api/models/guide` 的 `model_status`，要求四个时代全部 `fallback_mode=false` 且 `model_status="trained"` 后退出 `0`。这能拦住“bundle 缺失/损坏但 HTTP 仍 200”的静默降级；但不会执行前端 JS 逻辑，浏览器交互仍需人工或 e2e 验收。

### 5.4 测试

全量 `python -m pytest -q` 约需 10 分钟以上（其中 `tests/test_all_eras_config.py` 单文件约 200 秒），日常开发建议按下面四组分别执行，每组都带 `-q`：

```bash
# 组 1：地理/资产/平衡等快速不变量（约 6 秒）
python -m pytest -q tests/test_geo_invariants.py tests/test_webgl_map_assets.py \
  tests/test_country_expansion.py tests/test_hre_entities.py tests/test_province_aggregate.py \
  tests/test_military.py tests/test_stability.py tests/test_diplomacy_reputation.py \
  tests/test_capital_seats.py tests/test_colonial_income.py

# 组 2：后端核心、风险/可信度、四时代配置、v2/v3 bundle、战争/和谈/属国（约 8–10 分钟）
python -m pytest -q tests/test_event_engine.py tests/test_event_integration.py \
  tests/test_backend_core.py tests/test_all_eras_config.py tests/test_ml_bundle_v2.py \
  tests/test_combat_v3.py tests/test_risk_trust.py tests/test_scenario_backtest.py \
  tests/test_ai_hostility.py tests/test_inference_correctness.py \
  tests/test_subjects.py tests/test_wars.py tests/test_peace.py \
  tests/test_m1_engine_integration.py tests/test_launcher.py

# 组 3：运行时整合与四时代省份（约 1 分钟）
python -m pytest -q tests/test_m2_runtime_integration.py tests/test_provinces_era12.py \
  tests/test_provinces_era34.py tests/test_provinces_era4.py

# 组 4：玩法与四时代全链路（约 8–10 分钟）
python -m pytest -q tests/test_gameplay_ml.py tests/test_e2e_all_eras.py
```

当前基线：核心/风险组 `133 passed`，`test_e2e_all_eras + test_all_eras_config` `35 passed`，`test_gameplay_ml` `24 passed`。

覆盖后端 12 个 API 契约、四时代配置一致性、启动器与 PyInstaller spec，以及 `tests/test_e2e_all_eras.py` 的四时代全链路验收（真实模型、GeoJSON 大小/邻国 code、首页与静态资源、正常/超预算预览、同盟/贸易/宣战、全回合终局、X-Ray、图鉴真实指标、离线资源扫描）。

---

## 6. 离线重训与评估

原始数据下载（`--force` 强制重下；无网络时可跳过，仓库已含 processed 面板）：

```bash
python ml_pipeline/fetch_maps.py
python ml_pipeline/fetch_era1_seshat.py
python ml_pipeline/fetch_era2_maddison.py
python ml_pipeline/preprocess.py            # COW -> era3.csv
python ml_pipeline/fetch_era4_wdi.py
```

四时代重训（各自读取 `data/processed/eraN.csv`，写出 `models/eraN/bundle.joblib`、独立模型与 `metrics.json`）：

```bash
python ml_pipeline/train_era1_ancient.py
python ml_pipeline/train_era2_renaissance.py
python ml_pipeline/train_era3_imperial.py
python ml_pipeline/train_era4_modern.py
```

查看离线评估指标（时序测试集 / GroupKFold / 回测）：

```bash
python - <<'PY'
import json
for era in ("era1", "era2", "era3", "era4"):
    data = json.load(open(f"models/{era}/metrics.json", encoding="utf-8"))
    print(era, data["backtest_summary"].get("experiment"))
    print("  war_risk test:", data["models"]["war_risk_model"]["metrics"]["test"])
PY
```

图鉴前端会直接消费同一批 `metrics.json`：第 3–10 章每个时代展示测试准确率、ROC-AUC、R²、轮廓系数、LDA 边界准确率、GMM 阈值与 kNN 参考切片数；第 4 章同时绘制真实 `ccp_alpha` 剪枝曲线。

---

## 7. 独立可执行文件与 PyInstaller 打包

仓库根目录已提供免环境单文件可执行程序，可直接双击离线运行：

```text
ChronicleML.exe
```

也可在终端运行无界面自检验证包内资源与模型状态：

```bash
.\ChronicleML.exe --check-only
```

如需从源码重新打包，可使用仓库自带 `ChronicleML.spec`（目录模式、无控制台、只打包运行期资源）：

```bash
pip install pyinstaller
pyinstaller --noconfirm ChronicleML.spec
```

目录模式产物位于 `dist/ChronicleML/ChronicleML.exe`；`ChronicleML.spec` 仅收集 `frontend/`、`backend/era_configs/`、`models/`、`data/maps/` 四项运行期资源，排除 `data/raw`、`data/processed`、`ml_pipeline`、`tests`、`reports`。

---

## 8. 接口与契约

单一真相源为 `docs/CONTRACT.md`。`backend/main.py` 共注册 **12 个业务路由**（6 个 v1 核心 + 6 个 v3 扩展）：

| 方法 | 路径 | 作用 |
| :--- | :--- | :--- |
| `POST` | `/api/era/start` | 载入时代、初始化状态/地图/历史序列/开盘事件 |
| `POST` | `/api/turn/preview` | 300ms 防抖推演：四顾问 + Stacking + GMM + Bayes + 预算 + 宏观变化 |
| `POST` | `/api/diplomacy/act` | 同盟 / 贸易 / 互不侵犯 / 威慑 / 宣战（era3 校准 SVM 决算；其余时代先验估算） |
| `POST` | `/api/turn/next` | 结算政策、事件选项、宏观推演、邻国漂移、终局判定 |
| `GET` | `/api/turn/xray` | LDA 散点、CART 判词、kNN 三切片、特征重要性、Logistic 归因 |
| `GET` | `/api/models/guide` | 第 3–10 章图鉴、四时代真实指标、`ccp_alpha_curve` |
| `GET` | `/api/polities` | v3：政体注册表全景（tier / regime_class / 外交可用性） |
| `GET` | `/api/polities/{code}` | v3：单政体详情，未知代码 404 |
| `POST` | `/api/subject/act` | v3：附庸/朝贡国动作（整合、征税、征募等） |
| `POST` | `/api/colony/act` | v3：殖民地动作（开发、驻军、独立倾向等） |
| `POST` | `/api/regime/act` | v3：政体动作（改革、镇压、选举等） |
| `POST` | `/api/province/act` | v3：省份动作（投资、驻防、安抚等） |

所有响应均保留规格书原始字段并向后兼容扩展；字段名、枚举与嵌套结构以 `docs/CONTRACT.md` 为准。
