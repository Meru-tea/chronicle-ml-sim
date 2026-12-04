# data/raw 原始数据来源与清洗说明

本目录存放脚本下载的原始档。`.gitignore` 已忽略 `*.zip / *.csv / *.geojson / *.xlsx / *.xls / *.tar.gz`，
**只有本 README 与 `.gitkeep` 入库**。复现方式：

```bash
python ml_pipeline/fetch_maps.py
python ml_pipeline/preprocess.py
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
| `MIDA.hostlev` + `MIDB.sidea/ccode` | `mid_hostility` | 该国参与的争端在当年存续期内的最高敌对等级（1–5，无则 0） |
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
- 原始缺失仅在**同国时间序列内**做线性插值 + 前向填充；
- 增长率分母为 0 / 首年无前值时保留 NaN，交由 sklearn `Pipeline` 按训练集插补；
- **不使用全样本均值或未来年份统计量**；
- 已灭亡政体不会外推（例如 `AUT` 仅到 1918 年）。

### 输出
`data/processed/era3.csv`：1,640 行 × 38 列，25 国，1870–1939；`DEU` 1905–1918 连续 14 行完整。
