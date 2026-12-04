# Chronicle ML Sim · 跨时代治国模拟

一个**完全离线**的历史治国推演沙盘：玩家在四个真实历史压力窗口中拖动内政政策滑块、处理历史/动态危机、开展外交，后台用真实训练的 scikit-learn 模型包实时回答「这一政策会把国家推向战争、复兴还是崩溃」，并打开算法透视查看 Logistic 归因、CART 判词、LDA 决策空间、GMM 黑天鹅刻度与 kNN 历史镜像。

前端为原生 ES Module + 本地 Leaflet/ECharts，后端为 FastAPI + 单进程状态机，**无任何外网 CDN、在线瓦片或联网推理依赖**。启动后即可断网运行。

---

## 1. 四时代剧本

| 时代 | `era_id` | 皮肤 | 主角国 | 核心邻国 | 年份 | 回合 | 历史命题 |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| 古典时代 | `era1_ancient` | `era1` | 雅典 `ATH` | 斯巴达、波斯、科林斯、底比斯 | 前431–前401 | 15 | 伯罗奔尼撒战争、雅典瘟疫与提洛同盟的财政极限 |
| 中世纪与文艺复兴 | `era2_renaissance` | `era2` | 威尼斯 `VEN` | 奥斯曼、热那亚、神圣罗马帝国、教皇国 | 1348–1378 | 15 | 黑死病冲击、热那亚海上封锁与泻湖商业复兴 |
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

### 六类游戏内模型反馈

- **内阁圆桌**：Logistic / 决策树 / RBF SVM / MLP 四位大臣的开战风险票 + Stacking 元共识。
- **LDA 决策空间**：当前局势投影点、真实历史切片散点（`safe_points` / `crisis_points`）与 `boundary_x` 分界。
- **GMM 黑天鹅刻度**：对数似然 vs 训练集第 5 百分位阈值，异常时触发宏观效果惩罚与动态危机。
- **CART 史官判词**：遍历真实 `tree_` 得到每条 `特征 值 → 阈值` 路径，输出中文判词。
- **kNN 史鉴**：历史国家/年份/标签/距离，点击邻国可看到对应 kNN 标签。
- **RBF SVM 决算**：宣战立即用双方国力差特征计算攻方胜率并判定终局。

---

## 3. 真实历史数据与防泄露实验设计

| 时代 | 面板 | 真实来源 | 规模 |
| :--- | :--- | :--- | :--- |
| `era1` | `data/processed/era1.csv` | Seshat Equinox 工作簿（政体/军事/行政/外战编码） | 922 行 × 192 政体 × 24 NGA，前 13600–公元 500 |
| `era2` | `data/processed/era2.csv` | Maddison Project 2023 + Seshat 面板 | 1000–1700，12 国 |
| `era3` | `data/processed/era3.csv` | COW NMC v7 / Formal Alliances v4.1 / MID v5.0 | 1870–1939，25 国 |
| `era4` | `data/processed/era4.csv` | World Bank WDI API v2（11 指标） | 1970–2022，47 国 |
| 地图 | `data/maps/world_*.geojson` | `aourednik/historical-basemaps`（CC-BY-SA 4.0）+ 手工补全政体 | 4 份，均 < 600KB |

防泄露纪律（四个训练脚本一致）：

1. **时序切分**：按年份排序，前 70% 训练 / 中 15% 验证 / 后 15% 测试，切点落在年份边界，绝不随机打乱。
2. **训练期拟合**：插补、标准化、特征选择全部封装在 `sklearn.pipeline.Pipeline`，只在训练年份 `fit`。
3. **分组泛化**：`GroupKFold(5)`，era1 按 `polity_id`、era2/3/4 按 `country_code` 分组，同一政体不跨折。
4. **只回看过去**：运行期与训练期特征均为当年横截面或同国 expanding（≤t）统计；宏观标签为下一期差分。
5. **窗口外回测**：era1 古典崩溃预警、era2 1348 黑死病、era3 1914 德意志、era4 1997 韩国，模型/GMM/预处理只 fit 于窗口前数据。
6. **剪枝而非过拟合**：CART 用 `ccp_alpha` 代价复杂度剪枝，`metrics.json` 保存完整 alpha / 叶数 / 深度 / 验证集得分曲线。

`data/raw/` 中的原始压缩包与下载 CSV 不入库；`data/processed/` 的清洗面板与 `models/*/metrics.json` 入库，保证离线可复现实验结论。

---

## 4. 目录结构

```text
Chronicle-ML-Sim/
├── backend/
│   ├── main.py            # FastAPI 入口：6 个 API + 静态前端/地图托管
│   ├── engine.py          # 跨时代状态机（无时代分支，全部由 era_config 驱动）
│   ├── inference.py       # ModelGateway：真实 bundle 优先，降级路径显式标记
│   ├── schemas.py         # Pydantic v2 请求/响应契约
│   ├── paths.py           # 源码/PyInstaller 双模式资源路径
│   └── era_configs/       # era1..era4 JSON 剧本
├── frontend/
│   ├── index.html
│   ├── js/{api,hud,map,charts}.js
│   ├── styles/{base,era1..era4}.css
│   └── vendor/{leaflet,echarts}.min.js  # 本地第三方库，无 CDN
├── ml_pipeline/           # 数据抓取、清洗、四时代训练脚本
├── data/
│   ├── maps/              # 4 份精简离线 GeoJSON（<600KB）
│   └── processed/         # 四份真实历史面板 CSV
├── models/era1..era4/     # bundle.joblib + metrics.json + 招牌模型
├── tests/                 # 后端核心、四时代配置、启动器、全链路验收
├── docs/CONTRACT.md       # 接口/模型/地图单一真相源
├── run.py                 # 桌面端 / 浏览器 / 自检唯一启动入口
├── ChronicleML.spec       # PyInstaller 目录模式打包规格
└── requirements.txt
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

后台起服务，校验 `GET /` 与 `GET /api/models/guide` 均返回 200 后退出 `0`，适合打包产物验收与 CI。

### 5.4 测试

```bash
python -m pytest -q
```

覆盖后端 6 个 API 契约、四时代配置一致性、启动器与 PyInstaller spec，以及 `tests/test_e2e_all_eras.py` 的四时代全链路验收（真实模型、GeoJSON 大小/邻国 code、首页与静态资源、正常/超预算预览、同盟/贸易/宣战、全回合终局、X-Ray、图鉴真实指标、离线资源扫描）。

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

## 7. PyInstaller 打包

使用仓库自带 spec（目录模式、无控制台、只打包运行期资源）：

```bash
pip install pyinstaller
pyinstaller --noconfirm ChronicleML.spec
```

产物：

```text
dist/ChronicleML/ChronicleML.exe
```

`ChronicleML.spec` 仅收集 `frontend/`、`backend/era_configs/`、`models/`、`data/maps/` 四项运行期资源，排除 `data/raw`、`data/processed`、`ml_pipeline`、`tests`、`reports`。打包后可直接双击桌面运行，或用：

```bash
dist/ChronicleML/ChronicleML.exe --check-only
```

验证包内资源、模型 bundle 与静态页面均可离线加载。

---

## 8. 接口与契约

单一真相源为 `docs/CONTRACT.md`。核心接口：

| 方法 | 路径 | 作用 |
| :--- | :--- | :--- |
| `POST` | `/api/era/start` | 载入时代、初始化状态/地图/历史序列/开盘事件 |
| `POST` | `/api/turn/preview` | 300ms 防抖推演：四顾问 + Stacking + GMM + Bayes + 预算 + 宏观变化 |
| `POST` | `/api/diplomacy/act` | 同盟 / 贸易 / 互不侵犯 / 威慑 / 宣战（RBF SVM 决算） |
| `POST` | `/api/turn/next` | 结算政策、事件选项、宏观推演、邻国漂移、终局判定 |
| `GET` | `/api/turn/xray` | LDA 散点、CART 判词、kNN 三切片、特征重要性、Logistic 归因 |
| `GET` | `/api/models/guide` | 第 3–10 章图鉴、四时代真实指标、`ccp_alpha_curve` |

所有响应均保留规格书原始字段并向后兼容扩展；字段名、枚举与嵌套结构以 `docs/CONTRACT.md` 为准。
