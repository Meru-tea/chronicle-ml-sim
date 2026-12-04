/* ==========================================================================
   menu.js · 主菜单 / 四剧本选择 / EU4 风双页签开局简报
   --------------------------------------------------------------------------
   纯原生 ES6 Module，零依赖、全离线。由 hud.js 在启动时实例化并调用：
     const menu = new MenuController({
       renderFlagSvg, onStartEra, onOpenGuide, onStartTutorial,
     });
     menu.openMainMenu(erasCatalog);
     menu.openIntroBriefing(eraMeta);
   ========================================================================== */

const ERA_ORDER = ['era1', 'era2', 'era3', 'era4'];

const MODEL_META = {
  war_risk_model: { label: '开战风险模型', short: 'Logistic 开战', algo: 'Logistic' },
  war_outcome_model: { label: '战力决算模型', short: 'RBF SVM 战力', algo: 'RBF SVM' },
  macro_regressor: { label: '宏观回归器', short: 'Ridge 宏观', algo: 'Ridge / GBDT' },
  stacking_model: { label: 'Stacking 内阁', short: 'Stacking 内阁', algo: 'Stacking' },
  gmm_model: { label: 'GMM 黑天鹅守夜', short: 'GMM 守夜', algo: 'GMM' },
  cart_model: { label: 'CART 史官', short: 'CART 史官', algo: 'CART' },
  lda_model: { label: 'LDA 决策空间', short: 'LDA 分界', algo: 'LDA' },
  knn_model: { label: 'kNN 史鉴', short: 'kNN 史鉴', algo: 'kNN' },
  event_bayes_model: { label: '贝叶斯危机预警', short: 'Naive Bayes', algo: 'GaussianNB' },
  neural_minister: { label: '神经大臣', short: 'MLP 大臣', algo: 'MLP' },
  kmeans_model: { label: 'KMeans 发展流派', short: 'KMeans 流派', algo: 'KMeans' },
  cabinet_models: { label: '内阁顾问团', short: '内阁顾问团', algo: 'Stacking' },
  ridge_model: { label: '岭回归推演', short: 'Ridge 推演', algo: 'Ridge' },
};

const CHAPTER_TITLES = {
  3: '线性模型',
  4: '决策树',
  5: '支持向量机',
  6: '神经网络',
  7: '贝叶斯分类器',
  8: '集成学习',
  9: '聚类',
  10: '降维与度量学习',
};

const ERA_RIVALS = {
  era1: ['斯巴达', '科林斯', '波斯'],
  era2: ['热那亚', '奥斯曼', '匈牙利'],
  era3: ['英国', '法国', '俄国'],
  era4: ['IMF', '美国', '日本', '中国'],
};

const FALLBACK_CATALOG = [
  {
    era_id: 'era1_ancient',
    skin: 'era1',
    title: '雅典的黄昏',
    subtitle: '前431–前401 · 提洛同盟与伯罗奔尼撒的三十年',
    player_country: 'ATH',
    player_country_name: '雅典',
    start_year: -431,
    end_year: -401,
    total_turns: 15,
    flag_id: 'ATH',
    difficulty: '中等',
    short_pitch: '伯罗奔尼撒战云压境，以提洛同盟的银币与三列桨舰队守住雅典的独立。',
    full_story:
      '前431年，雅典把希波战争后的提洛同盟锻造成海上帝国，却与斯巴达领衔的伯罗奔尼撒同盟迎头相撞。阿提卡的橄榄园与银矿养不起两线战争，黑海粮道与长墙是城邦真正的生命线。\n\n大瘟疫、远征西西里与斯巴达陆军年年入侵，让国库、舰队与民心同时被拉扯。你必须在十五个回合内撑到前401年，任何一项国力触底都会让雅典沦为霸权附庸。',
    objectives: {
      victory: '撑至前401年，四项国力均不低于存续下限，保持雅典独立与公民政体。',
      defeat: '社会稳定跌破 15、粮道断绝或战败，雅典被迫接受斯巴达驻军。',
    },
    ml_overview: [
      { model: 'war_risk_model', chapter: 3, role: '估计邻国开战概率并给出特征归因', where_to_see: '朝堂风险条与外交面板' },
      { model: 'stacking_model', chapter: 8, role: '熔炼四位顾问意见形成开战共识', where_to_see: '内阁预测卡' },
      { model: 'gmm_model', chapter: 9, role: '检测国策组合是否偏离历史流形', where_to_see: '算法透视图层' },
      { model: 'cart_model', chapter: 4, role: '沿决策树路径生成史官白话判词', where_to_see: '算法透视 · 史官判词' },
    ],
    signature_models: ['war_risk_model', 'stacking_model', 'gmm_model', 'cart_model'],
  },
  {
    era_id: 'era2_renaissance',
    skin: 'era2',
    title: '泻湖的复兴',
    subtitle: '1348–1378 · 黑死病、热那亚战争与威尼斯的海上重建',
    player_country: 'VEN',
    player_country_name: '威尼斯共和国',
    start_year: 1348,
    end_year: 1378,
    total_turns: 15,
    flag_id: 'VEN',
    difficulty: '困难',
    short_pitch: '黑死病掏空泻湖，率领威尼斯在热那亚封锁中重建商路与海上霸权。',
    full_story:
      '1348年，黑死病沿着商船航线抵达威尼斯，泻湖人口骤减，行会停摆、粮价飞涨。共和国尚未喘口气，热那亚舰队又封锁了东地中海的商路。\n\n威尼斯的本钱从来不是领土，而是账簿、兵工厂里的桨帆船，以及十人议会与各行会之间的脆弱契约。十五个回合内，你必须把经济推回瘟疫前的基准并守住社会稳定。',
    objectives: {
      victory: '在1378年前把经济推回 65 以上，并维持社会稳定不低于 40。',
      defeat: '经济跌破 35、财政破产、霸权瓦解或社会崩溃。',
    },
    ml_overview: [
      { model: 'war_risk_model', chapter: 3, role: '估计热那亚与奥斯曼的开战风险', where_to_see: '外交面板风险条' },
      { model: 'stacking_model', chapter: 8, role: '汇总十人议会顾问意见形成风险共识', where_to_see: '内阁预测卡' },
      { model: 'gmm_model', chapter: 9, role: '识别脱离历史流形的激进商路组合', where_to_see: '算法透视图层' },
      { model: 'knn_model', chapter: 10, role: '检索历史上最相似的商业危机回合', where_to_see: '历史回声卡' },
    ],
    signature_models: ['war_risk_model', 'stacking_model', 'gmm_model', 'knn_model'],
  },
  {
    era_id: 'era3_imperial',
    skin: 'era3',
    title: '欧洲火药桶',
    subtitle: '1905–1918 · 德意志帝国的十四年',
    player_country: 'DEU',
    player_country_name: '德意志帝国',
    start_year: 1905,
    end_year: 1918,
    total_turns: 14,
    flag_id: 'DEU',
    difficulty: '极难',
    short_pitch: '两线强敌环伺，以鲁尔的钢铁与舰队在十四年里让德意志帝国存续。',
    full_story:
      '1905年，德意志帝国已是欧洲工业的巨人，却被英法俄的协约网越收越紧。提尔皮茨的风险舰队刺激伦敦，施里芬计划把速决的希望押在西线，而巴尔干火药桶正等着萨拉热窝的那一声枪响。\n\n鲁尔的煤钢、电气化与化工支撑战争潜力，但动员会抽走工厂劳力，造舰会激怒英国，福利支出又挤压军费。十四个回合内，让帝国活到1918年。',
    objectives: {
      victory: '活到1918年，四项国力均不低于 20/20/20/10 的存续下限。',
      defeat: '任一国力跌破存续下限，或在战争中战败。',
    },
    ml_overview: [
      { model: 'war_risk_model', chapter: 3, role: '估计英法俄的宣战风险并提供系数归因', where_to_see: '外交风险条与开战预警' },
      { model: 'war_outcome_model', chapter: 5, role: '依据双方国力差决算战争胜负概率', where_to_see: '宣战确认弹窗的胜率圆环' },
      { model: 'stacking_model', chapter: 8, role: '熔炼参谋本部四位顾问意见形成共识', where_to_see: '内阁预测卡' },
      { model: 'lda_model', chapter: 10, role: '把当前国策投影到安全 / 危机判别轴', where_to_see: '算法透视二维投影' },
    ],
    signature_models: ['war_risk_model', 'war_outcome_model', 'stacking_model', 'lda_model'],
  },
  {
    era_id: 'era4_modern',
    skin: 'era4',
    title: '汉江风暴',
    subtitle: '1997–2006 · 外汇危机、财阀重组与产业升级的十年',
    player_country: 'KOR',
    player_country_name: '韩国',
    start_year: 1997,
    end_year: 2006,
    total_turns: 10,
    flag_id: 'KOR',
    difficulty: '困难',
    short_pitch: '外汇见底、财阀告急，用十年把汉江奇迹从 IMF 手中赎回。',
    full_story:
      '1997年，亚洲金融风暴撞开韩国外汇闸门，储备见底、韩元暴跌，财阀连锁违约，政府被迫接受 IMF 的苛刻救助协议。\n\n财政扩张能托住总需求，货币紧缩能稳住汇率却压垮负债企业；战略科技补贴押注半导体与通信的未来。十个回合内，化解违约风险、把经济推回 50 以上并完成产业升级。',
    objectives: {
      victory: '在2006年前把经济推到 50、外汇覆盖与就业物价回稳，并提前偿还 IMF 贷款。',
      defeat: '外汇储备见底违约、社会崩溃或陷入长期滞胀。',
    },
    ml_overview: [
      { model: 'war_risk_model', chapter: 3, role: '估计外部冲击与信用事件风险', where_to_see: '国际信用风险条' },
      { model: 'event_bayes_model', chapter: 7, role: '依据当前状态计算危机事件后验概率', where_to_see: '危机预警卡' },
      { model: 'neural_minister', chapter: 6, role: '给出非线性政策组合的风险判断', where_to_see: '内阁预测卡' },
      { model: 'kmeans_model', chapter: 9, role: '聚类识别当前发展流派与历史坐标', where_to_see: '算法透视发展流派' },
    ],
    signature_models: ['war_risk_model', 'event_bayes_model', 'neural_minister', 'kmeans_model'],
  },
];

/* ---------------------------------------------------------------- utils */

function escapeHtml(value) {
  return String(value == null ? '' : value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function asArray(value) {
  return Array.isArray(value) ? value : [];
}

function isFiniteYear(value) {
  return Number.isFinite(Number(value)) && Number(value) !== 0;
}

function formatYear(value) {
  if (!isFiniteYear(value)) return '—';
  const year = Number(value);
  return year < 0 ? `前${Math.abs(year)}` : String(year);
}

function yearRange(start, end) {
  if (!isFiniteYear(start) && !isFiniteYear(end)) return '年代待载';
  return `${formatYear(start)} – ${formatYear(end)}`;
}

function paragraphs(text) {
  const blocks = String(text || '')
    .split(/\n{2,}/)
    .map((block) => block.trim())
    .filter(Boolean);
  if (!blocks.length) return '<p class="cm-empty">简报文本待载入。</p>';
  return blocks
    .map((block) => `<p>${escapeHtml(block).replace(/\n/g, '<br>')}</p>`)
    .join('');
}

function difficultyClass(label) {
  const text = String(label || '');
  if (text.includes('极难') || text.includes('hardcore')) return 'is-extreme';
  if (text.includes('困难')) return 'is-hard';
  if (text.includes('中等')) return 'is-medium';
  if (text.includes('简单') || text.includes('容易')) return 'is-easy';
  return 'is-medium';
}

function prettifyModel(key) {
  const meta = MODEL_META[key];
  if (meta) return meta.label;
  return String(key || '未知模型')
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (char) => char.toUpperCase());
}

function modelShort(key) {
  const meta = MODEL_META[key];
  return meta ? meta.short : prettifyModel(key);
}

function chapterLabel(chapter) {
  const num = Number(chapter);
  if (!Number.isFinite(num) || num <= 0) return '教材章节待定';
  return `《机器学习》第 ${num} 章 · ${CHAPTER_TITLES[num] || '模型方法'}`;
}

function skinOf(entry) {
  const raw = String(
    (entry && (entry.skin || (entry.era_meta && entry.era_meta.skin) || entry.era_id)) || ''
  ).trim();
  if (ERA_ORDER.includes(raw)) return raw;
  const prefix = raw.slice(0, 4);
  return ERA_ORDER.includes(prefix) ? prefix : '';
}

function normalizeCatalog(raw) {
  const list = Array.isArray(raw) ? raw : asArray(raw && raw.eras_catalog);
  const merged = new Map(FALLBACK_CATALOG.map((entry) => [entry.skin, { ...entry }]));
  list.forEach((entry) => {
    if (!entry || typeof entry !== 'object') return;
    const skin = skinOf(entry);
    if (!skin) return;
    const base = merged.get(skin) || { era_id: entry.era_id || skin, skin };
    merged.set(skin, {
      ...base,
      ...entry,
      skin,
      era_id: String(entry.era_id || base.era_id || skin),
      objectives: { ...(base.objectives || {}), ...(entry.objectives || {}) },
      ml_overview: asArray(entry.ml_overview).length ? entry.ml_overview : base.ml_overview,
      signature_models: asArray(entry.signature_models).length
        ? entry.signature_models
        : base.signature_models,
    });
  });
  return ERA_ORDER.map((skin) => merged.get(skin)).filter(Boolean);
}

/* ---------------------------------------------------------------- flags */

let flagUid = 0;

function flagFrame(content, code, opts = {}) {
  const uid = `cmflag${++flagUid}`;
  const width = Number(opts.width) || 72;
  const height = Number(opts.height) || 48;
  return `
    <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeHtml(code)} 国旗"
         class="cm-flag-svg">
      <defs>
        <clipPath id="${uid}-clip"><rect x="1" y="1" width="${width - 2}" height="${height - 2}" rx="2"/></clipPath>
        <linearGradient id="${uid}-shine" x1="0" y1="0" x2="0.35" y2="1">
          <stop offset="0" stop-color="#ffffff" stop-opacity=".20"/>
          <stop offset=".42" stop-color="#ffffff" stop-opacity="0"/>
          <stop offset="1" stop-color="#000000" stop-opacity=".24"/>
        </linearGradient>
      </defs>
      <g clip-path="url(#${uid}-clip)">${content}</g>
      <rect x="1" y="1" width="${width - 2}" height="${height - 2}" fill="url(#${uid}-shine)"/>
      <rect x="1.5" y="1.5" width="${width - 3}" height="${height - 3}" rx="1.5"
            fill="none" stroke="rgba(244,223,166,.55)" stroke-width="1"/>
    </svg>`;
}

function buildDefaultFlag(code) {
  const id = String(code || 'UNK').toUpperCase();
  if (id === 'ATH') {
    return flagFrame(
      `<rect width="72" height="48" fill="#163a5f"/>
       <rect y="40" width="72" height="8" fill="#0e2742"/>
       <g fill="none" stroke="#d9b45e" stroke-width="1.4" opacity=".86">
         <path d="M19 31c2-10 9-16 17-16s15 6 17 16"/>
         <path d="M23 33c2-7 7-11 13-11s11 4 13 11"/>
       </g>
       <g fill="#eadbb0">
         <path d="M28.5 15.5l1.8-4.5 3.2 3.4z"/>
         <path d="M43.5 15.5l-1.8-4.5-3.2 3.4z"/>
         <path d="M36 14.5c-6.3 0-10.2 4.4-10.2 9.8 0 3.4 1.7 6.3 4.5 8l-1.6 5.2h14.6l-1.6-5.2c2.8-1.7 4.5-4.6 4.5-8 0-5.4-3.9-9.8-10.2-9.8z"/>
       </g>
       <g fill="#163a5f">
         <circle cx="32" cy="23.5" r="3.1"/>
         <circle cx="40" cy="23.5" r="3.1"/>
         <path d="M36 25.6l2 3.2h-4z"/>
       </g>
       <path d="M29.5 36.5h13" stroke="#163a5f" stroke-width="1" opacity=".32"/>`,
      id
    );
  }
  if (id === 'VEN') {
    return flagFrame(
      `<rect width="72" height="48" fill="#7a1f1c"/>
       <rect x="5" y="5" width="62" height="38" fill="none" stroke="#d9b45e" stroke-width="1.2" opacity=".58"/>
       <g fill="#e3c27a">
         <path d="M20 18c-5 2.5-8 6.6-8 11.2 0 2.4.7 4.6 2 6.4l3.2-2.1c-.8-1.2-1.2-2.6-1.2-4.1 0-3.2 2-5.7 5.2-7z"/>
         <path d="M52 18c5 2.5 8 6.6 8 11.2 0 2.4-.7 4.6-2 6.4l-3.2-2.1c.8-1.2 1.2-2.6 1.2-4.1 0-3.2-2-5.7-5.2-7z"/>
         <path d="M36 12l2 4.7-2 2.6-2-2.6z"/>
         <path d="M25 17l4.3 2.2-1.2 3.2z"/>
         <path d="M47 17l-4.3 2.2 1.2 3.2z"/>
         <circle cx="36" cy="26" r="7.6"/>
         <path d="M23 35h26v8H23z"/>
       </g>
       <g fill="#7a1f1c">
         <circle cx="33" cy="25" r="1.5"/>
         <circle cx="39" cy="25" r="1.5"/>
         <path d="M36 27l1.8 3h-3.6z"/>
       </g>
       <g stroke="#7a1f1c" stroke-width="1" opacity=".5">
         <path d="M27 38h18M27 40.4h18"/>
       </g>`,
      id
    );
  }
  if (id === 'DEU') {
    return flagFrame(
      `<rect width="72" height="16" fill="#161616"/>
       <rect y="16" width="72" height="16" fill="#efece2"/>
       <rect y="32" width="72" height="16" fill="#9d2b23"/>
       <path d="M33 17.5h6v3.1h3.1v6H39v3.1h-6v-3.1h-3.1v-6H33z"
             fill="#161616" opacity=".9"/>`,
      id
    );
  }
  if (id === 'KOR') {
    const trigram = (x, y, rotate) => `
      <g transform="translate(${x} ${y}) rotate(${rotate})" fill="#1b1b1b">
        <rect x="-7" y="-4.4" width="14" height="1.8"/>
        <rect x="-7" y="-1" width="14" height="1.8"/>
        <rect x="-7" y="2.4" width="14" height="1.8"/>
      </g>`;
    return flagFrame(
      `<rect width="72" height="48" fill="#f3efe3"/>
       <circle cx="36" cy="24" r="10" fill="#cd2e3a"/>
       <path d="M36 14a10 10 0 0 0 0 20 5 5 0 0 0 0-10 5 5 0 0 1 0-10z" fill="#0047a0"/>
       ${trigram(16, 12, -33)}
       ${trigram(56, 12, 33)}
       ${trigram(16, 36, 33)}
       ${trigram(56, 36, -33)}`,
      id
    );
  }
  const palettes = [
    ['#1c3b52', '#c9a45b', '#e7ddc4'],
    ['#3d1f2b', '#b5713f', '#e8d9bb'],
    ['#1d3328', '#9aa58c', '#d9cba6'],
    ['#232f3e', '#7d93ad', '#d7e0e4'],
  ];
  let hash = 0;
  for (let i = 0; i < id.length; i += 1) hash = (hash * 31 + id.charCodeAt(i)) % 997;
  const palette = palettes[hash % palettes.length];
  return flagFrame(
    `<rect width="72" height="48" fill="${palette[0]}"/>
     <rect y="12" width="72" height="8" fill="${palette[1]}"/>
     <rect y="28" width="72" height="8" fill="${palette[1]}"/>
     <circle cx="36" cy="24" r="10" fill="${palette[2]}" opacity=".92"/>
     <path d="M36 16.5l2.5 5.1 5.6.8-4 3.9.9 5.6-5-2.7-5 2.7.9-5.6-4-3.9 5.6-.8z"
           fill="${palette[0]}"/>`,
    id
  );
}

function brandCrestSvg() {
  return `
    <svg viewBox="0 0 132 132" class="cm-crest-svg" role="img" aria-label="Chronicle ML 徽章">
      <defs>
        <linearGradient id="cm-crest-gold" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#f7e6b4"/>
          <stop offset=".48" stop-color="#d9b45e"/>
          <stop offset="1" stop-color="#9c7536"/>
        </linearGradient>
        <radialGradient id="cm-crest-core" cx="50%" cy="38%" r="68%">
          <stop offset="0" stop-color="#22303a"/>
          <stop offset=".62" stop-color="#111b22"/>
          <stop offset="1" stop-color="#080e12"/>
        </radialGradient>
      </defs>
      <circle cx="66" cy="66" r="61" fill="none" stroke="url(#cm-crest-gold)" stroke-width="1.2" opacity=".8"/>
      <circle cx="66" cy="66" r="55" fill="url(#cm-crest-core)" stroke="url(#cm-crest-gold)" stroke-width="2"/>
      <circle cx="66" cy="66" r="48" fill="none" stroke="url(#cm-crest-gold)" stroke-width=".7" opacity=".5"/>
      <g stroke="url(#cm-crest-gold)" fill="none" opacity=".9">
        <path d="M66 16v9M66 107v9M16 66h9M107 66h9"/>
        <path d="M66 29l4.2 12.8L83 46l-12.8 4.2L66 63l-4.2-12.8L49 46l12.8-4.2z" opacity=".5"/>
      </g>
      <g fill="none" stroke="url(#cm-crest-gold)" stroke-width="1.5" opacity=".72">
        <path d="M34 94c-6-9-8-19-6-29"/>
        <path d="M98 94c6-9 8-19 6-29"/>
      </g>
      <g fill="url(#cm-crest-gold)" opacity=".8">
        <ellipse cx="30" cy="76" rx="3" ry="6" transform="rotate(-28 30 76)"/>
        <ellipse cx="29" cy="85" rx="3" ry="6" transform="rotate(-12 29 85)"/>
        <ellipse cx="102" cy="76" rx="3" ry="6" transform="rotate(28 102 76)"/>
        <ellipse cx="103" cy="85" rx="3" ry="6" transform="rotate(12 103 85)"/>
      </g>
      <text x="66" y="73" text-anchor="middle" font-family="Georgia, serif" font-size="30"
            font-weight="700" letter-spacing="2" fill="url(#cm-crest-gold)">CM</text>
      <text x="66" y="88" text-anchor="middle" font-family="Georgia, serif" font-size="6.2"
            letter-spacing="3.4" fill="#d9b45e" opacity=".82">CHRONICLE</text>
    </svg>`;
}

/* ---------------------------------------------------------------- class */

export class MenuController {
  constructor({ renderFlagSvg, onStartEra, onOpenGuide, onStartTutorial, onIntroClose } = {}) {
    this.renderFlagSvg = typeof renderFlagSvg === 'function' ? renderFlagSvg : null;
    this.onStartEra = typeof onStartEra === 'function' ? onStartEra : null;
    this.onOpenGuide = typeof onOpenGuide === 'function' ? onOpenGuide : null;
    this.onStartTutorial = typeof onStartTutorial === 'function' ? onStartTutorial : null;
    this.onIntroClose = typeof onIntroClose === 'function' ? onIntroClose : null;

    this.catalog = normalizeCatalog(null);
    this.root = null;
    this.introRoot = null;

    this._menuOpen = false;
    this._introOpen = false;
    this._view = 'main';
    this._hoverEra = null;
    this._selectedEra = null;
    this._flagCache = new Map();
    this._guideObserver = null;
    this._introKeyHandler = null;
    this._lastFocus = null;
    this._introData = null;
    this._scrollTimer = null;
    this._resizeHandler = null;
  }

  /* -------------------------------------------------------------- menu */

  openMainMenu(erasCatalog) {
    if (erasCatalog) this.catalog = normalizeCatalog(erasCatalog);
    this._hoverEra = null;
    this._view = 'main';
    this._ensureRoot();
    this._mountMenu();
    this._showMenu();
    return this;
  }

  openScenarioSelect(erasCatalog, preselectEraId) {
    if (erasCatalog) this.catalog = normalizeCatalog(erasCatalog);
    this._hoverEra = null;
    if (
      preselectEraId &&
      this.catalog.some((era) => era.era_id === preselectEraId || era.skin === preselectEraId)
    ) {
      const matched = this.catalog.find(
        (era) => era.era_id === preselectEraId || era.skin === preselectEraId
      );
      this._selectedEra = matched.era_id;
    }
    this._view = 'scenarios';
    this._ensureRoot();
    this._mountMenu();
    this._showMenu();
    return this;
  }

  closeMenu(immediate = false) {
    if (!this.root) {
      this._menuOpen = false;
      return;
    }
    this._menuOpen = false;
    this._guideObserver?.disconnect();
    this._guideObserver = null;
    this.root.classList.remove('is-open', 'is-behind');
    if (immediate) {
      this.root.hidden = true;
      return;
    }
    const root = this.root;
    window.setTimeout(() => {
      if (!root.classList.contains('is-open')) root.hidden = true;
    }, 220);
  }

  isMenuOpen() {
    return Boolean(this._menuOpen && this.root && !this.root.hidden);
  }

  _ensureRoot() {
    if (this.root) return;
    const root = document.createElement('div');
    root.id = 'cm-menu-root';
    root.className = 'cm-menu';
    root.hidden = true;
    const host = document.getElementById('app') || document.body;
    host.appendChild(root);
    this.root = root;
    this._resizeHandler = () => this._syncCardScroll();
    window.addEventListener('resize', this._resizeHandler, { passive: true });
  }

  _showMenu() {
    if (!this.root) return;
    this.root.hidden = false;
    // 强制一次布局，确保从 opacity:0 进入的淡入动画不被浏览器合并掉。
    void this.root.offsetWidth;
    this.root.classList.add('is-open');
    this._menuOpen = true;
  }

  _mountMenu() {
    if (!this.root) return;
    const html = this._view === 'scenarios' ? this._scenarioHtml() : this._mainHtml();
    this.root.innerHTML = `
      <div class="cm-menu-bg" aria-hidden="true"></div>
      <div class="cm-menu-frame" aria-hidden="true"></div>
      <button class="cm-menu-close" type="button" aria-label="关闭主菜单">×</button>
      <div class="cm-menu-inner ${this._view === 'scenarios' ? 'is-scenarios' : ''}">${html}</div>`;
    this.root.querySelector('.cm-menu-close')?.addEventListener('click', () => this.closeMenu());
    if (this._view === 'scenarios') {
      this._bindScenarios();
    } else {
      this._bindMain();
    }
    this._updateScenarioStates();
  }

  _mainHtml() {
    const chips = this.catalog
      .map(
        (era, index) => `
        <button class="cm-era-chip" type="button" data-era="${escapeHtml(era.era_id)}">
          <span class="cm-chip-index">${String(index + 1).padStart(2, '0')}</span>
          <span class="cm-chip-title">${escapeHtml(era.title)}</span>
          <span class="cm-chip-years">${escapeHtml(yearRange(era.start_year, era.end_year))}</span>
        </button>`
      )
      .join('');

    return `
      <div class="cm-main">
        <div class="cm-crest">${brandCrestSvg()}</div>
        <p class="cm-eyebrow">CHRONICLE · MACHINE LEARNING · GRAND STRATEGY</p>
        <h1 class="cm-title">跨时代治国模拟<span>· CHRONICLE ML</span></h1>
        <p class="cm-subtitle">真实历史面板 × 经典机器学习驱动的 P 社风治国沙盘</p>
        <div class="cm-ornament" aria-hidden="true"><i></i><span>◆</span><i></i></div>
        <div class="cm-era-strip" aria-label="四个历史时代">${chips}</div>
        <div class="cm-main-actions">
          <button class="cm-btn cm-btn-primary cm-btn-hero" type="button" data-act="start">
            <span>开始游戏</span><b>▸</b>
          </button>
          <button class="cm-btn" type="button" data-act="tutorial">新手教程</button>
          <button class="cm-btn" type="button" data-act="guide">📖 模型图鉴</button>
        </div>
        <p class="cm-menu-foot">零构建 · 全离线运行 · 四段真实历史 · 《机器学习》第 3–10 章</p>
      </div>`;
  }

  _bindMain() {
    const root = this.root;
    if (!root) return;
    root.querySelectorAll('.cm-era-chip').forEach((chip) => {
      chip.addEventListener('click', () => {
        this.openScenarioSelect(null, chip.dataset.era);
      });
    });
    root.querySelector('[data-act="start"]')?.addEventListener('click', () => {
      this.openScenarioSelect();
    });
    root.querySelector('[data-act="tutorial"]')?.addEventListener('click', () => {
      this.closeMenu(true);
      this.onStartTutorial?.();
    });
    root.querySelector('[data-act="guide"]')?.addEventListener('click', () => {
      this._openGuide();
    });
  }

  _scenarioHtml() {
    return `
      <div class="cm-scenario-view">
        <header class="cm-scenario-head">
          <button class="cm-back" type="button" data-act="back"><span>←</span> 返回主菜单</button>
          <div class="cm-scenario-heading">
            <span class="cm-eyebrow">SCENARIO ARCHIVE · 剧本档案</span>
            <h2>选择历史剧本</h2>
          </div>
          <p class="cm-scenario-guide">悬停预览 · 点击锁定 · 再次确认</p>
        </header>
        <div class="cm-scenario-grid" role="list">
          ${this.catalog.map((era, index) => this._scenarioCardHtml(era, index)).join('')}
        </div>
        <p class="cm-scenario-foot">每段历史都由真实面板、历史基线和实时机器学习推演共同驱动。</p>
      </div>`;
  }

  _scenarioCardHtml(era, index) {
    const tags = this._signatureTags(era);
    const selected = this._selectedEra === era.era_id;
    const objective = era.objectives || {};
    return `
      <article class="cm-scenario ${selected ? 'is-selected' : ''}" role="listitem"
               data-era="${escapeHtml(era.era_id)}" tabindex="0" aria-pressed="${selected}">
        <span class="cm-card-corner" aria-hidden="true"></span>
        <span class="cm-card-watermark" aria-hidden="true">${String(index + 1).padStart(2, '0')}</span>
        <div class="cm-scenario-top">
          <div class="cm-flag">${this._flag(era.flag_id || era.player_country)}</div>
          <div class="cm-scenario-id">
            <span class="cm-card-code">${escapeHtml(era.flag_id || era.player_country || '—')}</span>
            <span class="cm-diff ${difficultyClass(era.difficulty)}">${escapeHtml(era.difficulty || '未评级')}</span>
          </div>
        </div>
        <div class="cm-scenario-main">
          <div class="cm-scenario-heading-card">
            <span class="cm-era-no">剧本 ${String(index + 1).padStart(2, '0')}</span>
            <h3>${escapeHtml(era.title)}</h3>
            <p class="cm-country">${escapeHtml(era.player_country_name || era.player_country || '')}</p>
            <p class="cm-years">${escapeHtml(yearRange(era.start_year, era.end_year))}
              <em>· ${Number(era.total_turns) || '—'} 回合</em></p>
          </div>
          <p class="cm-pitch">${escapeHtml(era.short_pitch || '')}</p>
          <div class="cm-card-detail">
            <div class="cm-detail-inner">
              <p class="cm-detail-kicker">历史危局</p>
              <div class="cm-detail-story">${paragraphs(era.full_story)}</div>
              <div class="cm-objective-row">
                <div class="cm-objective is-victory">
                  <span>胜利条件</span>
                  <p>${escapeHtml(objective.victory || '待载入')}</p>
                </div>
                <div class="cm-objective is-defeat">
                  <span>失败红线</span>
                  <p>${escapeHtml(objective.defeat || '待载入')}</p>
                </div>
              </div>
              <div class="cm-tag-block">
                <span class="cm-detail-kicker">招牌机器学习算法</span>
                <div class="cm-tags">${tags.map((tag) => `<span>${escapeHtml(tag)}</span>`).join('')}</div>
              </div>
            </div>
          </div>
          <p class="cm-card-peek"><span>◇</span>悬停展开完整简报<em>点击锁定剧本</em></p>
        </div>
        <div class="cm-card-confirm">
          <button class="cm-btn cm-btn-primary cm-btn-start" type="button" data-start="${escapeHtml(era.era_id)}">
            <span>开始游戏</span><b>▸</b>
          </button>
        </div>
      </article>`;
  }

  _signatureTags(era) {
    const keys = asArray(era.signature_models).length
      ? era.signature_models
      : asArray(era.ml_overview).map((item) => item && item.model).filter(Boolean);
    const unique = Array.from(new Set(keys.map(String)));
    return (unique.length ? unique : ['war_risk_model', 'macro_regressor', 'stacking_model'])
      .slice(0, 5)
      .map(modelShort);
  }

  _bindScenarios() {
    const root = this.root;
    if (!root) return;
    root.querySelector('[data-act="back"]')?.addEventListener('click', () => {
      this._hoverEra = null;
      this._view = 'main';
      this._mountMenu();
    });

    root.querySelectorAll('.cm-scenario').forEach((card) => {
      const eraId = card.dataset.era;
      const select = () => {
        if (this._selectedEra === eraId) return;
        this._selectedEra = eraId;
        this._updateScenarioStates();
        this._bindScenarioStart();
        card.focus({ preventScroll: true });
      };
      card.addEventListener('mouseenter', () => {
        this._hoverEra = eraId;
        this._updateScenarioStates();
      });
      card.addEventListener('mouseleave', () => {
        if (this._hoverEra === eraId) this._hoverEra = null;
        this._updateScenarioStates();
      });
      card.addEventListener('focusin', () => {
        this._hoverEra = eraId;
        this._updateScenarioStates();
      });
      card.addEventListener('focusout', (event) => {
        if (card.contains(event.relatedTarget)) return;
        if (this._hoverEra === eraId) this._hoverEra = null;
        this._updateScenarioStates();
      });
      card.addEventListener('click', (event) => {
        if (event.target.closest('[data-start]')) return;
        select();
      });
      card.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          select();
        }
      });
    });
    this._bindScenarioStart();
  }

  _bindScenarioStart() {
    this.root?.querySelectorAll('[data-start]').forEach((button) => {
      button.onclick = (event) => {
        event.stopPropagation();
        this._startEra(button.dataset.start);
      };
    });
  }

  _updateScenarioStates() {
    if (!this.root || this._view !== 'scenarios') return;
    const hasActive = Boolean(this._hoverEra || this._selectedEra);
    this.root.querySelectorAll('.cm-scenario').forEach((card) => {
      const id = card.dataset.era;
      const hovered = this._hoverEra === id;
      const selected = this._selectedEra === id;
      card.classList.toggle('is-hover', hovered);
      card.classList.toggle('is-selected', selected);
      card.classList.toggle('is-muted', hasActive && !hovered && !selected);
      card.setAttribute('aria-pressed', selected ? 'true' : 'false');
    });
    window.clearTimeout(this._scrollTimer);
    this._scrollTimer = window.setTimeout(() => this._syncCardScroll(), 430);
  }

  _syncCardScroll() {
    if (!this.root || this._view !== 'scenarios') return;
    this.root.querySelectorAll('.cm-scenario').forEach((card) => {
      const detail = card.querySelector('.cm-card-detail');
      const inner = card.querySelector('.cm-detail-inner');
      if (!detail || !inner) return;
      const active = card.classList.contains('is-hover') || card.classList.contains('is-selected');
      detail.classList.toggle(
        'is-scrollable',
        active && inner.scrollHeight > inner.clientHeight + 4
      );
    });
  }

  _startEra(eraId) {
    if (!eraId) return;
    this._selectedEra = eraId;
    this.closeMenu(true);
    this.onStartEra?.(eraId);
  }

  _openGuide() {
    if (!this.onOpenGuide) return;
    if (this.root) this.root.classList.add('is-behind');
    const modal = document.getElementById('modal-root');
    if (!modal) {
      this.onOpenGuide();
      window.setTimeout(() => this.root?.classList.remove('is-behind'), 600);
      return;
    }
    this._guideObserver?.disconnect();
    const restore = () => {
      if (!modal.hidden && modal.children.length) return;
      this.root?.classList.remove('is-behind');
      this._guideObserver?.disconnect();
      this._guideObserver = null;
    };
    this._guideObserver = new MutationObserver(restore);
    this._guideObserver.observe(modal, {
      attributes: true,
      attributeFilter: ['hidden'],
      childList: true,
    });
    this.onOpenGuide();
  }

  _flag(code) {
    const key = String(code || 'UNK').toUpperCase();
    if (this._flagCache.has(key)) return this._flagCache.get(key);
    let svg = '';
    if (this.renderFlagSvg) {
      try {
        svg = this.renderFlagSvg(key, { size: 72, width: 72, height: 48 });
      } catch {
        svg = '';
      }
    }
    if (typeof svg !== 'string' || !svg.trim()) svg = buildDefaultFlag(key);
    this._flagCache.set(key, svg);
    return svg;
  }

  /* ------------------------------------------------------------- intro */

  openIntroBriefing(eraMeta) {
    const data = this._normalizeBriefing(eraMeta);
    this._introData = data;
    this.closeMenu(true);
    if (this._introKeyHandler) {
      document.removeEventListener('keydown', this._introKeyHandler);
      this._introKeyHandler = null;
    }
    this._ensureIntroRoot();
    this._renderIntro(data);
    this._introOpen = true;
    this.introRoot.hidden = false;
    this.introRoot.classList.add('is-open');

    this._lastFocus = document.activeElement;
    this._introKeyHandler = (event) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        this.closeIntro(false, 'dismiss');
      }
    };
    document.addEventListener('keydown', this._introKeyHandler);
    window.setTimeout(() => {
      this.introRoot?.querySelector('.cm-briefing')?.focus({ preventScroll: true });
    }, 60);
    return this;
  }

  closeIntro(immediate = false, reason = 'dismiss') {
    if (!this.introRoot) {
      this._introOpen = false;
      return;
    }
    this._introOpen = false;
    if (this._introKeyHandler) {
      document.removeEventListener('keydown', this._introKeyHandler);
      this._introKeyHandler = null;
    }
    const root = this.introRoot;
    root.classList.remove('is-open');
    if (immediate) {
      root.hidden = true;
    } else {
      window.setTimeout(() => {
        if (!root.classList.contains('is-open')) root.hidden = true;
      }, 220);
    }
    if (this._lastFocus && typeof this._lastFocus.focus === 'function') {
      try { this._lastFocus.focus({ preventScroll: true }); } catch { /* ignore */ }
    }
    const eraId = this._introData?.eraId || '';
    this.onIntroClose?.({ reason, eraId });
  }

  _ensureIntroRoot() {
    if (this.introRoot) return;
    const root = document.createElement('div');
    root.id = 'cm-intro-root';
    root.className = 'cm-intro';
    root.hidden = true;
    const host = document.getElementById('app') || document.body;
    host.appendChild(root);
    this.introRoot = root;
  }

  _normalizeBriefing(eraMeta) {
    const source = eraMeta && typeof eraMeta === 'object' ? eraMeta : {};
    const meta = source.era_meta && typeof source.era_meta === 'object' ? source.era_meta : {};
    const briefing = source.intro_briefing && typeof source.intro_briefing === 'object'
      ? source.intro_briefing
      : source.briefing && typeof source.briefing === 'object'
        ? source.briefing
        : {};
    const eraId = String(source.era_id || meta.skin || source.skin || '').trim();
    const skin = skinOf({ ...source, era_meta: meta }) || eraId;
    const catalogEntry = this.catalog.find(
      (era) => era.era_id === eraId || era.skin === skin || era.skin === eraId
    ) || {};

    const pick = (...values) => values.find((value) => value !== undefined && value !== null && value !== '');

    return {
      eraId,
      skin,
      title: pick(source.title, meta.title, catalogEntry.title, '未知剧本'),
      subtitle: pick(source.subtitle, meta.subtitle, catalogEntry.subtitle, ''),
      country: pick(
        source.player_country_name,
        catalogEntry.player_country_name,
        source.player_country,
        catalogEntry.player_country,
        '未知政权'
      ),
      startYear: pick(source.start_year, meta.start_year, catalogEntry.start_year),
      endYear: pick(source.end_year, meta.end_year, catalogEntry.end_year),
      turns: pick(source.total_turns, meta.total_turns, catalogEntry.total_turns),
      flag: pick(briefing.flag_id, source.flag_id, catalogEntry.flag_id, source.player_country, catalogEntry.player_country),
      difficulty: pick(briefing.difficulty, source.difficulty, catalogEntry.difficulty, '未评级'),
      story: pick(briefing.full_story, source.full_story, catalogEntry.full_story, ''),
      objectives: briefing.objectives || source.objectives || catalogEntry.objectives || {},
      models: asArray(briefing.ml_overview || source.ml_overview || catalogEntry.ml_overview),
      rivals: asArray(source.rivals || catalogEntry.rivals).length
        ? asArray(source.rivals || catalogEntry.rivals)
        : ERA_RIVALS[skin] || ERA_RIVALS[eraId] || [],
    };
  }

  _renderIntro(data) {
    if (!this.introRoot) return;
    const victory = data.objectives.victory || '目标数据待载入。';
    const defeat = data.objectives.defeat || '失败条件待载入。';
    const rivals = data.rivals.length
      ? data.rivals.map((name) => `<span>${escapeHtml(name)}</span>`).join('')
      : '<span class="cm-rival-empty">对手情报待载入</span>';

    this.introRoot.innerHTML = `
      <div class="cm-intro-backdrop" aria-hidden="true"></div>
      <div class="cm-briefing" role="dialog" aria-modal="true" aria-labelledby="cm-brief-title" tabindex="-1">
        <span class="cm-brief-corner tl" aria-hidden="true"></span>
        <span class="cm-brief-corner tr" aria-hidden="true"></span>
        <span class="cm-brief-corner bl" aria-hidden="true"></span>
        <span class="cm-brief-corner br" aria-hidden="true"></span>

        <header class="cm-brief-head">
          <div class="cm-brief-flag">${this._flag(data.flag)}</div>
          <div class="cm-brief-heading">
            <span class="cm-eyebrow">IMPERIAL BRIEFING · 御前简报</span>
            <h2 id="cm-brief-title">${escapeHtml(data.country)}</h2>
            <p>${escapeHtml(data.title)} · ${escapeHtml(yearRange(data.startYear, data.endYear))}
              <em>· ${Number(data.turns) || '—'} 回合</em></p>
          </div>
          <div class="cm-brief-meta">
            <span class="cm-diff ${difficultyClass(data.difficulty)}">${escapeHtml(data.difficulty)}</span>
            <button class="cm-brief-close" type="button" aria-label="关闭简报">×</button>
          </div>
        </header>

        <nav class="cm-tabs" role="tablist" aria-label="开局简报页签">
          <button class="cm-tab is-active" id="cm-tab-story" type="button" role="tab"
                  aria-selected="true" aria-controls="cm-panel-story" data-tab="story">
            <span class="cm-tab-index">Ⅰ</span>时代背景与历史危局
          </button>
          <button class="cm-tab" id="cm-tab-models" type="button" role="tab"
                  aria-selected="false" aria-controls="cm-panel-models" data-tab="models">
            <span class="cm-tab-index">Ⅱ</span>核心模型与算法职责
          </button>
        </nav>

        <div class="cm-brief-body">
          <section class="cm-brief-panel is-active" id="cm-panel-story" role="tabpanel"
                   aria-labelledby="cm-tab-story" data-panel="story">
            <div class="cm-brief-story">${paragraphs(data.story)}</div>
            <div class="cm-rival-card">
              <div class="cm-rival-head">
                <span class="cm-detail-kicker">核心外交对手</span>
                <em>开战风险由 Logistic 模型实时估计</em>
              </div>
              <div class="cm-rivals">${rivals}</div>
            </div>
            <div class="cm-objectives">
              <article class="cm-objective is-victory">
                <span class="cm-objective-mark">胜</span>
                <div><h4>胜利条件</h4><p>${escapeHtml(victory)}</p></div>
              </article>
              <article class="cm-objective is-defeat">
                <span class="cm-objective-mark">败</span>
                <div><h4>失败红线</h4><p>${escapeHtml(defeat)}</p></div>
              </article>
            </div>
          </section>

          <section class="cm-brief-panel" id="cm-panel-models" role="tabpanel"
                   aria-labelledby="cm-tab-models" data-panel="models" hidden>
            ${this._modelCardsHtml(data.models)}
          </section>
        </div>

        <footer class="cm-brief-foot">
          <span class="cm-brief-hint"><kbd>ESC</kbd> 关闭简报 · 所有模型均在本地离线推理</span>
          <div class="cm-brief-actions">
            <button class="cm-btn" type="button" data-intro-act="tutorial">先看操作教程</button>
            <button class="cm-btn cm-btn-primary" type="button" data-intro-act="start">
              <span>开始治国</span><b>▸</b>
            </button>
          </div>
        </footer>
      </div>`;

    this._bindIntro();
  }

  _modelCardsHtml(models) {
    if (!models.length) {
      return '<p class="cm-empty">本剧本的模型职责清单待载入。</p>';
    }
    return `
      <div class="cm-model-grid">
        ${models
          .map((item, index) => {
            if (!item || typeof item !== 'object') return '';
            const modelKey = String(item.model || '');
            const meta = MODEL_META[modelKey] || {};
            return `
            <article class="cm-model-card">
              <div class="cm-model-top">
                <span class="cm-model-index">${String(index + 1).padStart(2, '0')}</span>
                <div class="cm-model-name">
                  <h3>${escapeHtml(meta.label || prettifyModel(modelKey))}</h3>
                  <span class="cm-model-chapter">${escapeHtml(chapterLabel(item.chapter))}</span>
                </div>
                <span class="cm-model-algo">${escapeHtml(meta.algo || 'ML')}</span>
              </div>
              <p class="cm-model-role">${escapeHtml(item.role || '实时决策职责待载入。')}</p>
              <p class="cm-model-where"><span>◈</span>${escapeHtml(item.where_to_see || '界面观察位置待载入。')}</p>
            </article>`;
          })
          .join('')}
      </div>`;
  }

  _bindIntro() {
    const root = this.introRoot;
    if (!root) return;
    root.querySelector('.cm-brief-close')?.addEventListener('click', () => this.closeIntro(false, 'dismiss'));

    root.querySelectorAll('.cm-tab').forEach((tab) => {
      tab.addEventListener('click', () => this._switchIntroTab(tab.dataset.tab));
      tab.addEventListener('keydown', (event) => {
        if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return;
        event.preventDefault();
        const nextTab = tab.dataset.tab === 'story' ? 'models' : 'story';
        this._switchIntroTab(nextTab);
        root.querySelector(`.cm-tab[data-tab="${nextTab}"]`)?.focus({ preventScroll: true });
      });
    });

    root.querySelector('[data-intro-act="tutorial"]')?.addEventListener('click', () => {
      this.closeIntro(true, 'tutorial');
      this.onStartTutorial?.();
    });
    root.querySelector('[data-intro-act="start"]')?.addEventListener('click', () => {
      this.closeIntro(true, 'start');
    });
  }

  _switchIntroTab(tabName) {
    if (!this.introRoot) return;
    this.introRoot.querySelectorAll('.cm-tab').forEach((tab) => {
      const active = tab.dataset.tab === tabName;
      tab.classList.toggle('is-active', active);
      tab.setAttribute('aria-selected', active ? 'true' : 'false');
    });
    this.introRoot.querySelectorAll('.cm-brief-panel').forEach((panel) => {
      const active = panel.dataset.panel === tabName;
      panel.classList.toggle('is-active', active);
      panel.hidden = !active;
    });
  }
}

export default MenuController;
