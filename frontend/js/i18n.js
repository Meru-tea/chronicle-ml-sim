/**
 * i18n.js — 静态中文映射表。
 *
 * 后端下发的两处英文需要在此处落地为简体中文：
 *  1. kNN 史鉴的参考切片国名（era1 考古学文化 / era3 COW 代码 / era4 世行国名）；
 *  2. intro_briefing.ml_overview[].where_to_see —— 文案描述的是重写前的旧布局。
 *
 * 未命中时由调用方决定回退策略（保留原名 + 「暂无中文译名」标注），
 * 绝不在此处猜测或杜撰译名。
 */

import { riskTerm, warOutcomeTrust, warOutcomeLabel } from './format.js';
import { store } from './state.js';

/* --------------------------------------------------------------------------
   1. kNN 史鉴国名
   -------------------------------------------------------------------------- */

/** era1 · Seshat 考古学文化 / 政体名（86 条）。 */
const ERA1_POLITY = {
  'Akkadian Empire': '阿卡德帝国',
  Andronovo: '安德罗诺沃文化',
  'Atlantic Complex': '大西洋复合体',
  Badarian: '巴达里文化',
  Canaan: '迦南',
  'Deccan - Iron Age': '德干铁器时代',
  'Deccan - Neolithic': '德干新石器时代',
  'Early Bronze Age Beaker Culture': '早期青铜时代钟形杯文化',
  'Early Dynastic': '早王朝时期',
  'Early Jomon': '绳文时代早期',
  'Egypt - Classic Old Kingdom': '埃及·古王国鼎盛期',
  'Egypt - Dynasty 0': '埃及·第零王朝',
  'Egypt - Dynasty I': '埃及·第一王朝',
  'Egypt - Dynasty II': '埃及·第二王朝',
  'Egypt - Late Old Kingdom': '埃及·古王国晚期',
  'Egypt - Middle Kingdom': '埃及·中王国',
  'Egypt - New Kingdom Ramesside Period': '埃及·新王国拉美西斯时期',
  'Egypt - New Kingdom Thutmosid Period': '埃及·新王国图特摩斯时期',
  'Egypt - Period of the Regions': '埃及·中间期',
  'Egypt - Thebes-Hyksos Period': '埃及·底比斯-喜克索斯时期',
  'Elam - Awan Dynasty I': '埃兰·阿万王朝',
  'Elam - Early Sukkalmah': '埃兰·早期苏卡尔马赫',
  'Elam - Igihalkid Period': '埃兰·伊吉哈尔基德时期',
  'Elam - Kidinuid Period': '埃兰·基丁努伊德时期',
  'Elam - Late Sukkalmah': '埃兰·晚期苏卡尔马赫',
  'Elam - Shimashki Period': '埃兰·西马什基时期',
  'Elam - Shutrukid Period': '埃兰·舒特鲁基德时期',
  Erligang: '二里岗',
  Erlitou: '二里头',
  'Final Postpalatial Crete': '克里特·后宫殿期终段',
  'Formative Period': '形成期',
  'Hatti - New Kingdom': '赫梯·新王国',
  'Hatti - Old Kingdom': '赫梯·古王国',
  'Incipient Jomon': '绳文时代萌芽期',
  'Initial Jomon': '绳文时代初期',
  'Isin-Larsa': '伊辛-拉尔萨时期',
  'Kachi Plain - Aceramic Neolithic': '卡奇平原·无陶新石器',
  'Kachi Plain - Ceramic Neolithic': '卡奇平原·有陶新石器',
  'Kachi Plain - Chalcolithic': '卡奇平原·铜石并用',
  'Kachi Plain - Post-Urban Period': '卡奇平原·后城市期',
  'Kachi Plain - Pre-Urban Period': '卡奇平原·前城市期',
  'Kachi Plain - Proto-Historic Period': '卡奇平原·原史时期',
  'Kachi Plain - Urban Period I': '卡奇平原·城市一期',
  'Kachi Plain - Urban Period II': '卡奇平原·城市二期',
  'Kassite Babylonia': '加喜特巴比伦',
  Kenaan: '迦南',
  'Koktepe I': '科克捷佩一期',
  'Konya Plain - Ceramic Neolithic': '科尼亚平原·有陶新石器',
  'Konya Plain - Early Bronze Age': '科尼亚平原·早期青铜时代',
  'Konya Plain - Early Chalcolithic': '科尼亚平原·早期铜石并用',
  'Konya Plain - Early Neolithic': '科尼亚平原·早期新石器',
  'Konya Plain - Late Bronze Age II': '科尼亚平原·晚期青铜时代二期',
  'Konya Plain - Late Chalcolithic': '科尼亚平原·晚期铜石并用',
  'Konya Plain - Late Neolithic': '科尼亚平原·晚期新石器',
  'Late Jomon': '绳文时代晚期',
  'Late Shang': '商代晚期',
  'Latium - Bronze Age': '拉齐奥·青铜时代',
  'Latium - Copper Age': '拉齐奥·铜器时代',
  Longshan: '龙山文化',
  'Middle Bronze Age in Central Anatolia': '中安纳托利亚中期青铜时代',
  'Middle Jomon': '绳文时代中期',
  'Monopalatial Crete': '克里特·单宫殿期',
  'Naqada I': '涅伽达一期',
  'Naqada II': '涅伽达二期',
  'Neo-Hittite Kingdoms': '新赫梯诸国',
  'Neolithic Crete': '克里特·新石器时代',
  'New Palace Crete': '克里特·新宫殿期',
  'Oaxaca - Tierras Largas': '瓦哈卡·提耶拉斯拉尔加斯',
  'Postpalatial Crete': '克里特·后宫殿期',
  'Pre-Ceramic Period': '前陶时期',
  'Prepalatial Crete': '克里特·前宫殿期',
  Sarazm: '萨拉兹姆',
  'Second Dynasty of Isin': '伊辛第二王朝',
  'Susa I': '苏萨一期',
  'Susa II': '苏萨二期',
  'Susa III': '苏萨三期',
  'Susiana - Early Ubaid': '苏西安纳·早期欧贝德',
  'Susiana - Late Ubaid': '苏西安纳·晚期欧贝德',
  'Susiana - Muhammad Jaffar': '苏西安纳·穆罕默德·贾法尔期',
  'Susiana A': '苏西安纳 A 期',
  'Susiana B': '苏西安纳 B 期',
  'The Old Palace Crete': '克里特·旧宫殿期',
  Ubaid: '欧贝德文化',
  'Ur - Dynasty III': '乌尔第三王朝',
  Uruk: '乌鲁克',
  Yangshao: '仰韶文化',
};

/** era2 · Maddison 西欧面板国名（12 条）。 */
const ERA2_POLITY = {
  Belgium: '比利时',
  Egypt: '埃及',
  France: '法兰西',
  Germany: '德意志',
  Italy: '意大利',
  Netherlands: '尼德兰',
  Poland: '波兰',
  Portugal: '葡萄牙',
  Spain: '西班牙',
  Sweden: '瑞典',
  Turkey: '奥斯曼',
  'United Kingdom': '不列颠',
};

/** era3 · COW NMC 国家代码（25 条）。 */
const ERA3_POLITY = {
  ARG: '阿根廷',
  AUH: '奥匈帝国',
  BEL: '比利时',
  BRA: '巴西',
  BUL: '保加利亚',
  CHN: '中国',
  DEN: '丹麦',
  FRN: '法国',
  GMY: '德意志',
  GRC: '希腊',
  ITA: '意大利',
  JPN: '日本',
  MEX: '墨西哥',
  NOR: '挪威',
  NTH: '荷兰',
  POR: '葡萄牙',
  ROM: '罗马尼亚',
  RUS: '俄国',
  SPN: '西班牙',
  SWD: '瑞典',
  SWZ: '瑞士',
  TUR: '奥斯曼',
  UKG: '英国',
  USA: '美国',
  YUG: '南斯拉夫',
};

/** era4 · 世界银行 WDI 国名（46 条）。 */
const ERA4_POLITY = {
  Argentina: '阿根廷',
  Australia: '澳大利亚',
  Austria: '奥地利',
  Belgium: '比利时',
  Brazil: '巴西',
  Canada: '加拿大',
  Chile: '智利',
  China: '中国',
  Colombia: '哥伦比亚',
  Czechia: '捷克',
  Denmark: '丹麦',
  'Egypt, Arab Rep.': '埃及',
  Finland: '芬兰',
  France: '法国',
  Germany: '德国',
  Greece: '希腊',
  Hungary: '匈牙利',
  India: '印度',
  Indonesia: '印度尼西亚',
  Ireland: '爱尔兰',
  Israel: '以色列',
  Italy: '意大利',
  Japan: '日本',
  'Korea, Rep.': '韩国',
  Malaysia: '马来西亚',
  Mexico: '墨西哥',
  Netherlands: '荷兰',
  'New Zealand': '新西兰',
  Nigeria: '尼日利亚',
  Norway: '挪威',
  Peru: '秘鲁',
  Philippines: '菲律宾',
  Poland: '波兰',
  Portugal: '葡萄牙',
  'Saudi Arabia': '沙特阿拉伯',
  Singapore: '新加坡',
  'South Africa': '南非',
  Spain: '西班牙',
  Sweden: '瑞典',
  Switzerland: '瑞士',
  Thailand: '泰国',
  Turkiye: '土耳其',
  Ukraine: '乌克兰',
  'United Kingdom': '英国',
  'United States': '美国',
  'Viet Nam': '越南',
};

/** 合并查表：era2 与 era4 国名有重叠（Belgium 等），取值一致。 */
const POLITY_BY_NAME = {
  ...ERA1_POLITY,
  ...ERA2_POLITY,
  ...ERA4_POLITY,
};

const POLITY_BY_CODE = { ...ERA3_POLITY };

/**
 * kNN 参考切片国名 → 中文。
 * @returns {{ text: string, translated: boolean }}
 */
export function polityName(raw) {
  const key = String(raw ?? '').trim();
  if (!key) return { text: '未知政体', translated: false };
  const byCode = POLITY_BY_CODE[key.toUpperCase()];
  if (byCode) return { text: byCode, translated: true };
  const byName = POLITY_BY_NAME[key];
  if (byName) return { text: byName, translated: true };
  return { text: key, translated: false };
}

/** 供测试与文档核对：当前已覆盖的译名条数。 */
export const POLITY_MAP_SIZE = Object.keys(POLITY_BY_NAME).length + Object.keys(POLITY_BY_CODE).length;

/* --------------------------------------------------------------------------
   2. where_to_see 覆写（后端文案描述的是旧布局）
   -------------------------------------------------------------------------- */

const WHERE_TO_SEE = {
  get war_risk_model() { return `顶栏${riskTerm(store.game.eraMeta)}、外交卡与算法透视 · 归因列表`; },
  macro_regressor: '内政坞的下回合指标预测与史实双轨折线',
  war_outcome_model: '宣战确认的胜率环与战报',
  stacking_model: '算法透视 · 内阁圆桌与元共识',
  gmm_model: '算法透视 · 黑天鹅刻度与异常告警',
  cart_model: '算法透视 · 史官判词与回合结算摘要',
  lda_model: '算法透视 · 判别投影散点与分界线',
  knn_model: '算法透视 · 历史回声卡与参考年份',
  kmeans_model: '地图图层「发展流派」与算法透视 · 流派坐标',
  event_bayes_model: '情报页签的危机后验与事件触发提示',
};

/** 开局简报「界面观察位置」覆写；未命中模型键时原样返回后端文案。 */
export function whereToSee(model, fallback = '') {
  const key = String(model ?? '').trim();
  return WHERE_TO_SEE[key] || String(fallback || '界面观察位置待载入。');
}

/* --------------------------------------------------------------------------
   3. 事件触发来源 → 中文说明
   -------------------------------------------------------------------------- */

const EVENT_SOURCE = {
  historical: '史实事件 · 按年份必然触发',
  gmm_anomaly: '动态危机 · GMM 侦测到国策偏离历史分布',
  stacking_risk: '动态危机 · 内阁共识越过风险阈值',
};

export function eventSourceText(event) {
  const source = String(event?.source ?? '').trim();
  if (source && EVENT_SOURCE[source]) return EVENT_SOURCE[source];
  if (event?.is_historical === true) return EVENT_SOURCE.historical;
  return '动态危机 · 由本时代模型触发';
}

/* --------------------------------------------------------------------------
   4. 外交动作 → 中文说明（后端已下发 label，此处只补兜底）
   -------------------------------------------------------------------------- */

const ACTION_FALLBACK = {
  alliance: '缔结同盟',
  trade_pact: '签订商约',
  non_aggression_pact: '互不侵犯与调停',
  deterrence: '军事威慑',
  declare_war: '宣战',
};

export function actionLabel(id, fallback = '') {
  const key = String(id ?? '').trim();
  return String(fallback || ACTION_FALLBACK[key] || key || '未知行动');
}

/* --------------------------------------------------------------------------
   5. 地图图层名（唯一入口，禁止各面板硬编码）
   -------------------------------------------------------------------------- */

/**
 * 8 种地图图层模式，顺序即快捷键 1–8；group 区分「地理底图」与「ML 模型」两组。
 */
export const LAYER_MODES = Object.freeze([
  { id: 'political', label: '政治疆域', hint: '国界与操控国', group: 'geo' },
  { id: 'terrain', label: '自然地形', hint: '山体阴影与羊皮纸地貌', group: 'geo' },
  { id: 'manpower', label: '省份人力', hint: '各省战争人口储备热力', group: 'geo' },
  { id: 'prov_development', label: '省份发展度', hint: '各省经济与科技发展度', group: 'geo' },
  { id: 'crisis', label: '危机热力', get hint() { return `Logistic ${riskTerm(store.game.eraMeta)}`; }, group: 'ml' },
  { id: 'diplomacy', label: '外交军事', get hint() {
    const trusted = warOutcomeTrust(
      store.game.eraMeta,
      store.game.xray || store.game.guide,
      store.game.erasCatalog,
    );
    return `关系连线与 ${warOutcomeLabel(trusted)} 胜率`;
  }, group: 'ml' },
  { id: 'development', label: '发展流派', hint: 'KMeans 聚类着色', group: 'ml' },
  { id: 'anomaly', label: '黑天鹅预警', hint: 'GMM 对数似然分级', group: 'ml' },
]);

const LAYER_GROUP_LABEL = Object.freeze({
  geo: '地理',
  ml: 'ML 模型',
});

/** 图层分组（geo / ml）→ 分组标题。 */
export function layerGroupLabel(group) {
  return LAYER_GROUP_LABEL[String(group || '')] || '';
}

export function layerLabel(id) {
  return LAYER_MODES.find((item) => item.id === id)?.label || String(id || '未知图层');
}

/* --------------------------------------------------------------------------
   6. 指标胶囊的中性解读（不粉饰，只解释）
   -------------------------------------------------------------------------- */

/** 准确率 / ROC-AUC 类指标：低于 0.5 时说明其含义。 */
export function rateVerdict(value) {
  const n = num(value, NaN);
  if (!Number.isFinite(n)) return '';
  if (n < 0.5) return '低于随机基线';
  if (n < 0.6) return '略高于随机基线';
  if (n < 0.75) return '具备一定判别力';
  return '判别力较强';
}

/** R² 类指标：负值意味着测试集外推劣于均值基线。 */
export function r2Verdict(value) {
  const n = num(value, NaN);
  if (!Number.isFinite(n)) return '';
  if (n < 0) return '测试集外推劣于均值基线';
  if (n < 0.3) return '解释力有限';
  if (n < 0.6) return '解释力中等';
  return '解释力较强';
}

/** 轮廓系数。 */
export function silhouetteVerdict(value) {
  const n = num(value, NaN);
  if (!Number.isFinite(n)) return '';
  if (n < 0.25) return '簇结构不明显';
  if (n < 0.5) return '簇结构较弱';
  return '簇结构清晰';
}

/**
 * 按胶囊标签判定应使用哪种解读。
 * @returns {string} 解读文案；不适用时为空串。
 */
export function metricPillVerdict(label, value) {
  const text = String(label ?? '');
  if (/R²|R2|r2/.test(text)) return r2Verdict(value);
  if (/轮廓系数/.test(text)) return silhouetteVerdict(value);
  if (/准确率|ROC-AUC|AUC/.test(text)) return rateVerdict(value);
  return '';
}

function num(value, fallback = NaN) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}
