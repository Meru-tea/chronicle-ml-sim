# data/raw 原始数据来源与清洗说明

本目录存放脚本下载的原始档。`.gitignore` 已忽略 `*.zip / *.csv / *.geojson / *.xlsx / *.xls / *.tar.gz`，
**只有本 README 与 `.gitkeep` 入库**。复现方式：

```bash
python ml_pipeline/fetch_maps.py
python ml_pipeline/preprocess.py
python ml_pipeline/fetch_era1_seshat.py
python ml_pipeline/fetch_era2_maddison.py
python ml_pipeline/fetch_era4_wdi.py
```

`--force` 可强制重新下载。下载时间统一为 **2026-12-04（Asia/Shanghai）**。

---

## 1. 历史地图底图（4 份）

| 文件 | URL | 原始大小 | 要素数 |
| :--- | :--- | ---: | ---: |
| `world_bc400.geojson` | https://raw.githubusercontent.com/aourednik/historical-basemaps/master/geojson/world_bc400.geojson | 951,245 B | 190 |
| `world_1400.geojson` | https://raw.githubusercontent.com/aourednik/historical-basemaps/master/geojson/world_1400.geojson | 1,115,638 B | 233 |
| `world_1914.geojson` | https://raw.githubusercontent.com/aourednik/historical-basemaps/master/geojson/world_1914.geojson | 1,350,792 B | 178 |
| `world_1994.geojson` | https://raw.githubusercontent.com/aourednik/historical-basemaps/master/geojson/world_1994.geojson | 1,701,206 B | 239 |

上游仓库：`aourednik/historical-basemaps`（地图数据 CC-BY-SA 4.0），`master` 分支。

### 处理流程（`ml_pipeline/fetch_maps.py`）
1. 下载原始 GeoJSON 至本目录。
2. 同级政体按 `code` 合并（`shapely.ops.unary_union`），保证每个 code 只有 1 个 Feature。
3. 补齐原始底图中缺失的剧本政体（见下表“补全多边形”），并从上级政体做**差集扣除**，
   避免多边形重叠导致 Leaflet 点击命中不确定。
4. `simplify(tol, preserve_topology=True)` 自适应选容差（最精细且 < 600KB），坐标统一保留 3 位小数。
5. 输出 `properties = {code, name, display_name, is_actor, centroid}`，`centroid=[lat, lng]`
   （Leaflet 顺序，取最大面要素质心）。要素排序：背景政体在前、`is_actor` 政体在后（后绘制者在上）。

### 剧本政体映射（`is_actor=true`）

| 时代 | code | 中文名 | 上游 `NAME` | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| bc400 | ATH | 雅典 | — | 补全多边形：阿提卡（Attica） |
| bc400 | SPA | 斯巴达 | — | 补全多边形：拉科尼亚（Laconia） |
| bc400 | COR | 科林斯 | — | 补全多边形：科林斯地峡（Corinthia） |
| bc400 | THE | 底比斯 | — | 补全多边形：维奥蒂亚（Boeotia） |
| bc400 | PER | 波斯帝国 | Achaemenid Empire | 上游直接命中 |
| bc400 | GRC | 希腊城邦 | Greek city-states | 背景/上级政体，已扣除四城邦区域 |
| 1400 | VEN | 威尼斯共和国 | Venice | 上游直接命中 |
| 1400 | OTT | 奥斯曼帝国 | Ottoman Empire | 上游 2 个 Feature 合并 |
| 1400 | HRE | 神圣罗马帝国 | Holy Roman Empire | 上游直接命中 |
| 1400 | PAP | 教皇国 | Papal States | 上游直接命中 |
| 1400 | GEN | 热那亚共和国 | — | 补全多边形：利古里亚沿岸 |
| 1914 | DEU | 德意志帝国 | German Empire | 上游直接命中 |
| 1914 | GBR | 大英帝国 | United Kingdom of Great Britain and Ireland | 上游直接命中 |
| 1914 | FRA | 法兰西第三共和国 | France | 上游直接命中 |
| 1914 | RUS | 俄罗斯帝国 | Russian Empire | 上游 2 个 Feature 合并 |
| 1914 | AUT | 奥匈帝国 | Austro-Hungarian Empire | 上游直接命中 |
| 1994 | KOR | 韩国 | Korea, Republic of | 上游直接命中 |
| 1994 | USA | 美国 | United States | 上游 3 个 Feature（本土/阿拉斯加/夏威夷等）合并 |
| 1994 | JPN | 日本 | Japan | 上游直接命中 |
| 1994 | CHN | 中国 | China | 上游直接命中 |
| 1994 | IMF | 国际货币基金组织 | — | 补全多边形：华盛顿特区附近标记块 |

补全多边形为**近似历史范围**（经纬度手工定义，见脚本 `MANUAL_POLYGONS`），仅用于保证
政体存在且可点击，不代表精确边界。

输出文件：`data/maps/world_{bc400,1400,1914,1994}.geojson`，全部 < 600KB。

---

## 2. Correlates of War（COW）近代面板

| 数据集 | 官方页面 | 直链 | 压缩包大小 | 入库成员文件 | 行数 |
| :--- | :--- | :--- | ---: | :--- | ---: |
| NMC v7.0 abridged | https://correlatesofwar.org/data-sets/national-material-capabilities/ | https://correlatesofwar.org/wp-content/uploads/NMCv7.zip | 4,718,898 B | `NMCv7/NMC-v7-abridged.zip` → `NMC-70-abridged.csv` | 17,121 |
| Formal Alliances v4.1 | https://correlatesofwar.org/data-sets/formal-alliances/ | https://correlatesofwar.org/wp-content/uploads/version4.1_csv.zip | 1,133,098 B | `version4.1_csv/alliance_v4.1_by_member_yearly.csv` | 21,315 |
| MID v5.0 | https://correlatesofwar.org/data-sets/MIDs | https://correlatesofwar.org/wp-content/uploads/MID-5-Data-and-Supporting-Materials.zip | 3,202,698 B | `MIDA 5.0.csv` / `MIDB 5.0.csv` | 2,436 / 5,883 |

### 字段映射（NMC → era3.csv）

| 源列 | 输出列 | 处理 |
| :--- | :--- | :--- |
| `stateabb` | `cow_stateabb` / `country_name` | 直接保留 |
| `ccode` | `cow_ccode` | 面板白名单（25 国） |
| `year` | `year` | 限定 1870–1939，仅在国家真实存在年份区间内补全 |
| `milex` | `milex` / `milex_ratio` | `milex / pec` |
| `milper` | `milper` / `milper_ratio` | `milper / tpop` |
| `irst` | `irst` / `irst_growth` | 同比变化率（两期均为 0 → 0） |
| `pec` | `pec` / `pec_growth` | 同比变化率 |
| `tpop`, `upop` | 同名 / `upop_ratio` | `upop / tpop` |
| `cinc` | `cinc` / `lag1..3` | `lag1..3` = 该国前 1/2/3 年 `cinc` |

### 字段映射（Alliances / MID）

| 源 | 输出列 | 规则 |
| :--- | :--- | :--- |
| `alliance_v4.1_by_member_yearly.version4id` | `alliance_count` | 该国当年有效同盟成员身份的去重计数 |
| 同表 `defense` | `defense_alliance_count` | 其中防御性同盟计数 |
| `MIDA.styear/endyear` + `MIDB.sidea/ccode` | `mid_hostility` | 该国当年是否有争端存续（0/1）；**不再**把争端结束后的最终 `hostlev` 铺回存续年份，避免未来烈度泄漏 |
| 同上 | `mid_participation` | 当年参与的争端数 |
| `MIDA.hostlev==5` | `war_onset_next` | 该国 y+1 年是否卷入新爆发的战争（1/0；1939 年留空） |
| `MIDA.outcome`（1/2 胜，3/4 屈服） | `war_win` | 开战当年该国所在阵营是否获胜；非开战年份为空 |

MID 结果编码：1=Side A 胜，2=Side B 胜，3=Side A 屈服，4=Side B 屈服，5=僵局，6=妥协，
7=释放，8=不明，9=并入既有战争。`outcome=9` 的重叠争端不会覆盖已判定的胜负。

### 四个宏观指标（0–100）

同国 **扩展窗口 z 分数**（只用 ≤t 的历史）线性映射到 0–100，50 = 该国历史均值：

| 指标 | 组成 |
| :--- | :--- |
| `economy_idx` | `pec_growth` |
| `military_idx` | `log1p(milex_ratio)` 与 `milper_ratio` 的 z 均值 |
| `society_idx` | `upop_ratio` 与 `tpop_growth` 的 z 均值 |
| `diplomacy_idx` | `alliance_count` 的 z 减 `mid_hostility` 的 z |

### 缺失值策略
- 原始缺失仅在**同国时间序列内**做前向填充（`ffill`），不使用后一年观测做线性插值；
- 增长率分母为 0 / 首年无前值时保留 NaN，交由 sklearn `Pipeline` 按训练集插补；
- **不使用全样本均值或未来年份统计量**；
- 已灭亡政体不会外推（例如 `AUT` 仅到 1918 年）。

### 输出
`data/processed/era3.csv`：1,640 行 × 38 列，25 国，1870–1939；`DEU` 1905–1918 连续 14 行完整。

---

## 3. Seshat Global History Databank（第 1 章 · 古典时代）

| 文件 | URL | 原始大小 | 说明 |
| :--- | :--- | ---: | :--- |
| `seshat_equinox_2022.xlsx` | https://raw.githubusercontent.com/datasets/seshat/main/Equinox_on_GitHub_June9_2022.xlsx | 4,681,760 B | Seshat 官方公开 GitHub 镜像（`https://github.com/datasets/seshat`）的 Equinox 2022 工作簿 |

使用工作表：

| 工作表 | 规模 | 用途 |
| :--- | :--- | :--- |
| `Polities` | 444 条政体记录 / 373 个唯一 `PolID` / 35 个 NGA | `PolID` / `PolName` / `NGA` / `Start` / `End` / `World Region` |
| `TSDat123` | 1,494 行 × 168 列 | 373 个政体 × 156 个百年切片；人口、疆域、行政/军事层级、基建、货币、军事技术、战争类型 |
| `AggrSCWarAgriRelig` | 1,494 行 × 28 列 | 官方社会复杂度分量 `Pop/Terr/Cap/Hier/Gov/Infra/Info/Money` 与 `Agri/Defense` |
| `SPC_MilTech` | 1,494 行 × 7 列 | 官方 `SPC` 与 `MilTech` 军事技术指数 |

### 输出
`data/processed/era1.csv`：**922 行 × 48 列，192 个政体，24 个 NGA，前 13600–公元 500 年**。
`group_id = polity_id`，供 `GroupKFold` 按政体切分。上游有 444 条政体记录；本面板只保留
`PropCoded ≥ 50`（Seshat 官方质量门槛）且 `Time ≤ 500`（上古—古典时代）的切片。

### 字段映射

| 源 | 输出列 | 规则 |
| :--- | :--- | :--- |
| `PolID` / `PolName` / `NGA` | `polity_id` / `polity_name` / `nga` | 直接保留；`group_id = polity_id` |
| `Time` | `year` / `period_start` / `period_end` | 百年切片；`period_end = year + 99` |
| `Start` | `start_year` | 政体起始年（过去信息，安全）；`End` 不入库，避免把政体终结年份当成特征 |
| `PropCoded` | `prop_coded` | 该切片已编码变量百分比 |
| `Pop/Terr/Cap/Hier/Gov/Infra/Info/Money` | `log_population` / `log_territory` / `log_capital_pop` / `adm_hierarchy` / `gov_score` / `infra_score` / `info_score` / `money_score` | Seshat 官方聚合分量（`Pop/Terr/Cap` 已是 log10） |
| 上述 8 个分量 | `social_complexity` | 各自扩展窗口 z 分数取均值 → 0–100 |
| `Agri/Money/Market` | `economy_idx` | 扩展窗口 z 均值 → 0–100 |
| `MilTech/MilLev/ArmySize/Defense` | `military_idx` | `z(MilTech)`、`z(MilLev)`、`z(log1p(ArmySize))`、`z(Defense)` 均值 |
| `Pop/Cap/Info/Hier` | `society_idx` | 扩展窗口 z 均值 |
| `Market/ExternalW/InternalW` | `diplomacy_idx` | `z(Market) − z(ExternalW) − z(InternalW)` 的均值 |

### 4 个古典政策滑块（0–100）

| 输出列 | Seshat 变量（已编码分量均值；缺失不计 0） |
| :--- | :--- |
| `navy_defense` | `SmallVessel`, `Merchant`, `SpecVessel`, 城防 `DefPosition`…`ModernFort`（75%）+ `AdmLev`/`MilLev` 等级（25%） |
| `agriculture_infra` | `Irrigation`, `WaterSuppl`, `FoodStor`, `Road`, `Bridge`, `Canal`, `Port`, `Mine` |
| `civic_admin` | `Court`, `LegCode`, `Judge`, `Lawyer`, `FullTBur`, `ExamSyst`, `GovtBldg`（75%）+ `AdmLev`（25%） |
| `league_tribute` | `Market`, `Token`, `PrecMetal`, `ForCoin`, `IndigCoin`, `PaperCurr`, `GovtBldg`（75%）+ `AdmLev`（25%） |

`LongWall` 在 Seshat 中存的是长度而非 0/1，统一截到 `[0,1]` 表示“设施是否存在”。

### 目标与滞后（严格后视）

| 输出列 | 定义 |
| :--- | :--- |
| `crisis_collapse` | 下一世纪 `social_complexity` 下跌 ≥10%，或政体在 100 年内终结（1/0） |
| `polity_ends_within_100y` | `End ≤ year + 100`，目标构造分量 |
| `sc_change_next` / `next_social_complexity` | 下一世纪社会复杂度变化率 / 水平，目标构造分量 |
| `war_win` | 该切片 `ExternalW ≥ 0.5` 且下一世纪 `PolTerr` 扩大（1/0）；无战争或疆域缺失为 NaN。**这是领土结果代理，不是 Seshat 直接编码的战役胜负** |
| `lag1`–`lag3` | 同 NGA/政体前 1–3 个世纪的 `polity_power`（社会复杂度 + 军事技术综合指数） |
| `*_idx_lag1` | 四维指数上一世纪值 |

- **不插值**：Seshat 是百年切片，世纪中点没有观测，跨切片插值等于造数；缺失保留 NaN。
- 四维指数、社会复杂度、政策滑块全部用**扩展窗口** z 分数，t 年只消费 ≤t 的切片。
- `crisis_collapse` 两类：693 稳定 / 229 危机；`war_win` 非空 125 条（18 胜 / 107 负）。

---

## 4. Maddison Project Database 2023 + Seshat（第 2 章 · 中世纪与文艺复兴）

| 文件 | URL | 原始大小 | 说明 |
| :--- | :--- | ---: | :--- |
| `mpd2023_web.xlsx` | https://dataverse.nl/api/access/datafile/421302 | 4,903,804 B | Maddison Project Database 2023，doi:10.34894/INZBF2；使用 `Full data` 工作表（131,144 行 × 6 列，169 个 countrycode） |
| `seshat_equinox_2022.xlsx` | 同上第 3 节 | 4,681,760 B | 晚中世纪制度/商业/海军/公共卫生代理，按 NGA + 世纪关联 |

### 输出
`data/processed/era2.csv`：**3,307 行 × 33 列，12 个国家/地区，1000–1700 年**。
`group_id = country_code`，供 `GroupKFold` 按国家切分。

| code | 覆盖年份 | 行数 | Seshat 关联 |
| :--- | :--- | ---: | :--- |
| GBR | 1000, 1252–1700 | 450 | 区域代理（Paris Basin + Latium 同世纪均值） |
| FRA | 1276–1700 | 425 | 直接：Paris Basin |
| ESP | 1277–1700 | 424 | 区域代理 |
| SWE | 1300–1700 | 401 | 区域代理 |
| NLD | 1348–1700 | 353 | 区域代理 |
| POL | 1400–1700 | 301 | 区域代理 |
| ITA | 1451–1700 | 250 | 直接：Latium（教皇国核心区，非威尼斯） |
| BEL | 1500–1700 | 201 | 区域代理 |
| DEU | 1500–1700 | 201 | 区域代理 |
| PRT | 1530–1700 | 171 | 区域代理 |
| TUR | 1000, 1150, 1348, 1450–1500, 1650–1700 | 105 | 直接：Konya Plain（奥斯曼核心区） |
| EGY | 1000, 1150, 1280–1300, 1400, 1500 | 25 | 直接：Upper Egypt |

- **Greece 剔除**：MPD 2023 在 1000–1750 没有 `gdppc` 观测，按“禁止捏造”原则不进入面板。
- **Iraq 剔除**：仅 1000/1150 两个可用基准，无法构成时间序列折。

### 插值口径（绝不跨未来外推）

- `gdppc`：只填同国**长度 ≤60 年**的内部缺口；更长缺口保持 NaN（如 GBR 1000→1252 的 252 年空档）。
- `pop`：MPD 前现代人口只有 1000/1500/1600/1700 四个基准，允许同国 ≤600 年的内部线性插值。
- `gdppc_interp` / `pop_interp` 标记被插值的行；首/末观测必须是真实值（脚本断言）。
- 因此 17.1% 的 `gdppc` 行、98.9% 的 `pop` 行是插值行；`gdppc` 直接观测比例更高，避免把
  长期趋势伪装成逐年观测。

### 字段与政策映射

| 输出列 | 来源 / 定义 |
| :--- | :--- |
| `gdppc`, `pop` | MPD 2023 `Full data`（2011 年国际元 / 千人） |
| `gdppc_growth`, `pop_growth` | 同国同比变化率；分母 0 / 前值缺失 → NaN |
| `economy_idx` | `z(gdppc_growth)` 与 `z(log gdppc)` 的扩展窗口均值 → 0–100 |
| `military_idx` | `z(log(gdppc × pop))`（总产出/财政动员规模） |
| `society_idx` | `z(pop_growth)` 与 `z(log gdppc)` 的均值 |
| `diplomacy_idx` | `−z(5 年滚动 gdppc 增速标准差)`（经济稳定度代理） |
| `overseas_trade` | Seshat `Port/Market/Merchant/SpecVessel/ForCoin/IndigCoin/PaperCurr` |
| `public_health` | Seshat `WaterSuppl/FoodStor/Canal/Bridge/PostService` |
| `guild_tax` | Seshat `Market/Court/LegCode/Judge/FullTBur/GovtBldg/Token/PrecMetal`（75%）+ `AdmLev`（25%） |
| `fleet_academy` | Seshat `SpecVessel/Merchant/SmallVessel/SciLit/Philosophy/Port`（75%）+ `MilLev`（25%） |
| `seshat_matched` | 1=按国家→NGA 直接匹配；0=Paris Basin + Latium 同世纪区域代理 |
| `seshat_external_war`, `seshat_miltech` | Seshat `ExternalW` / `MilTech`；代理行取区域均值 |

> 8 个没有 Seshat NGA 的欧洲国家使用 **Paris Basin + Latium 同世纪实测均值**，并在
> `seshat_matched=0` 明确标记；这不是把法国数据当成英国观测，而是“同区域同期制度代理”。

### 目标与滞后

| 输出列 | 定义 |
| :--- | :--- |
| `next_gdppc_growth` | 同国下一年 `gdppc_growth`（回归目标） |
| `crisis_event` | 下一年 `gdppc_growth ≤ −2%`（1/0；末年 NaN） |
| `war_win` | Seshat 同 NGA 政体该世纪有外部战争且下一世纪疆域扩大（1/0）；仅直接匹配政体世纪有 76 条非空（24 胜 / 52 负），无匹配为 NaN |
| `prosperity_tier` | 同国**扩展窗口** 1/3、2/3 分位切分的 0/1/2 三档繁荣层级（不使用未来分位） |
| `prosperity_high` | `prosperity_tier == 2` |
| `lag1`–`lag3` | 同国前 1–3 年 `gdppc`（年度网格上计算；长缺口自然为 NaN） |

`crisis_event` 两类：2,464 稳定 / 822 危机（21 条末年无下一年观测）。

---

## 5. World Bank WDI（第 4 章 · 现代金融）

| 指标 | WDI code | 含义 |
| :--- | :--- | :--- |
| `gdp_growth` | `NY.GDP.MKTP.KD.ZG` | GDP 增速（不变价，年 %） |
| `cpi` | `FP.CPI.TOTL.ZG` | CPI 通胀（年 %） |
| `unemployment` | `SL.UEM.TOTL.ZS` | 失业率（ILO 模型估计，%） |
| `govt_consumption` | `NE.CON.GOVT.ZS` | 政府最终消费支出（% GDP） |
| `rd_expenditure` | `GB.XPD.RSDV.GD.ZS` | 研发支出（% GDP） |
| `education_expenditure` | `SE.XPD.TOTL.GD.ZS` | 教育支出（% GDP） |
| `trade_openness` | `NE.TRD.GNFS.ZS` | 贸易开放度（进出口合计 % GDP） |
| `real_interest_rate` | `FR.INR.RINR` | 实际利率（%） |
| `reserves_months` | `FI.RES.TOTL.MO` | 外汇储备（月进口额） |
| `current_account` | `BN.CAB.XOKA.GD.ZS` | 经常账户（% GDP） |
| `military_expenditure` | `MS.MIL.XPND.GD.ZS` | 军费支出（% GDP；`military_idx` 的真实分量） |

下载端点（世行官方 API v2，批量 CSV 出口；JSON 端点等价）：

```
https://api.worldbank.org/v2/en/indicator/<INDICATOR>?downloadformat=csv
https://api.worldbank.org/v2/country/<CODES>/indicator/<INDICATOR>?format=json&date=1970:2022&per_page=20000
```

原始压缩包 `data/raw/wdi/*.zip` 共 959,185 B，11 个指标。

### 输出
`data/processed/era4.csv`：**2,491 行 × 32 列，47 个经济体，1970–2022 年**。
`group_id = country_code`。覆盖 KOR, USA, JPN, CHN, DEU, GBR, FRA, ITA, CAN, AUS, THA, IDN,
MYS, PHL, SGP, MEX, BRA, ARG, TUR, IND, SWE, NLD, ESP, POL, AUT, BEL, CHE, DNK, FIN, NOR,
PRT, GRC, IRL, ISR, SAU, ZAF, RUS, UKR, CZE, HUN, CHL, COL, PER, NZL, EGY, NGA, VNM。

### 清洗与特征

- 缺失只在同国年度序列内插值，**缺口 ≤3 年**；更长缺口保留 NaN，不外推。
- 四维指数（0–100，同国扩展窗口 z 分数）：
  - `economy_idx` = `z(gdp_growth) − z(cpi) − z(unemployment)` 均值
  - `military_idx` = `z(military_expenditure)`
  - `society_idx` = `z(education_expenditure) − z(unemployment)` 均值
  - `diplomacy_idx` = `z(trade_openness) + z(current_account) + z(reserves_months)` 均值
- 5 个滑块映射：
  - `fiscal_stimulus` = `z(govt_consumption) + z(gdp_growth)`
  - `monetary_tightening` = `z(real_interest_rate) − z(cpi)`
  - `tech_rd` = `z(rd_expenditure)`
  - `social_safety` = `z(education_expenditure) − z(unemployment)`
  - `capital_openness` = `z(trade_openness) + z(reserves_months) + z(current_account)`
- 目标（全部 y+1）：
  - `next_gdp_growth`, `next_cpi`, `next_unemployment`
  - `crisis_onset` = 下一年 GDP 增速 ≤ −2% **或** CPI ≥ 10% **或** 失业率上升 ≥2 个百分点
  - `war_win` = 金融博弈胜出代理：下一年 GDP 增速 > 0 且 CPI < 10
- `lag1`–`lag3` = 同国前 1–3 年 `gdp_growth`。

### 1997 韩国金融风暴回测锚点（脚本断言）

`KOR 1990–2006` 共 17 行，真实 WDI 序列：

| year | gdp_growth | cpi | unemployment | crisis_onset |
| ---: | ---: | ---: | ---: | ---: |
| 1997 | 6.28% | 4.44% | 2.61% | 1 |
| 1998 | **−4.94%** | **7.51%** | **6.96%** | 0 |
| 1999 | **11.62%** | 0.81% | 6.34% | 0 |

1997 年标签 `crisis_onset=1` 正确指向 1998 年的产出骤降 + 通胀飙升；1999 年复苏清晰可见。

### Natural Earth 10m admin-1（era4 省份重建底料）

- 文件：`data/raw/ne_10m_admin_1.geojson`（40.7 MB，Natural Earth 10m Admin 1 – States, Provinces，v5.1.1，4893 个 admin-1 单元，含 `name_zh` 中文名）
- 来源：https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_1_states_provinces.geojson
- 下载日期：2026-10-23
- 用途：`data_pipeline/geo/build_provinces_era4.py` 以 `data/maps/world_1994.geojson` 为掩膜、按 `adm0_a3` 归组 NE 一级行政单元，重建 era4（1997）的 323 个真实行政区省份；韩国 17 个一级单位手工合并为 6 道，朝鲜 11 个单元合并为 6 省。
