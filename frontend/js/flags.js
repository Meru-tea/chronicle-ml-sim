/**
 * flags.js — 本地离线国旗库（真实素材优先，内联 SVG 兜底）。
 *
 * 启动时异步读取 assets/flags/manifest.json；命中 by_code / by_name 时直接
 * 渲染本地真实国旗图片，未收录的古代 / 小国回退到内联 SVG。整个模块不发
 * 任何外部网络请求。
 */

const RATIO = 22 / 32;
const MANIFEST_URL = 'assets/flags/manifest.json';

let flagManifest = null;
let manifestPromise = null;

/** 读取一次本地真实国旗索引；文件缺失或格式异常时静默返回 null。 */
export async function loadFlagManifest() {
  if (manifestPromise) return manifestPromise;
  manifestPromise = (async () => {
    try {
      const response = await fetch(MANIFEST_URL, {
        cache: 'force-cache',
        credentials: 'same-origin',
      });
      if (!response.ok) return null;
      const data = await response.json();
      if (!data || typeof data !== 'object') return null;
      flagManifest = {
        by_code: data.by_code && typeof data.by_code === 'object' ? data.by_code : {},
        by_name: data.by_name && typeof data.by_name === 'object' ? data.by_name : {},
      };
      return flagManifest;
    } catch {
      flagManifest = null;
      return null;
    }
  })();
  return manifestPromise;
}

export function hasFlagManifest() {
  return Boolean(flagManifest);
}

function escapeAttr(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function manifestFile(code, name) {
  if (!flagManifest) return null;
  const key = String(code || '').toUpperCase();
  const byCode = key ? flagManifest.by_code?.[key] : null;
  const byName = name ? flagManifest.by_name?.[name] : null;
  const file = byCode || byName;
  return typeof file === 'string' && file.trim() ? file.trim() : null;
}

const HISTORIC_COLORS = {
  ATH: '#2e6fa3',
  VEN: '#8f1f2e',
  DEU: '#2a2a2a',
  KOR: '#f4f1e8',
  SPA: '#a63232',
  PER: '#7d4b8a',
  COR: '#bf7e38',
  THE: '#5e7a45',
  OTT: '#2f7d57',
  GEN: '#c48a3a',
  HRE: '#bfa048',
  PAP: '#c7b98b',
  GBR: '#b33b3b',
  FRA: '#355f96',
  RUS: '#3a7a52',
  AUT: '#c9a24b',
  USA: '#34517a',
  JPN: '#b83b4d',
  CHN: '#bd3c30',
  IMF: '#29999c',
  GRC: '#3f6f9e',
  ITA: '#4f7a52',
};

const GENERIC_PALETTE = [
  '#6d7a6a', '#8a6f52', '#5f6f7a', '#7a6553', '#6b7d6f', '#86765a',
  '#586b78', '#7c6858', '#6f7a5c', '#8a7358', '#5f6b6d', '#7b6a4f',
];

function hashString(value) {
  let hash = 2166136261;
  const text = String(value || '');
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function wrap(inner, { size = 32, code = '', className = '' } = {}) {
  const width = Number(size) || 32;
  const height = Math.round(width * RATIO * 100) / 100;
  const cls = className ? ` ${className}` : '';
  return `<svg class="flag-svg${cls}" width="${width}" height="${height}" viewBox="0 0 32 22" preserveAspectRatio="xMidYMid slice" role="img" aria-label="${escapeAttr(code)} 国旗" focusable="false">${inner}</svg>`;
}

function field(color) {
  return `<rect width="32" height="22" fill="${color}"/>`;
}

function border() {
  return '<rect x=".5" y=".5" width="31" height="21" fill="none" stroke="rgba(0,0,0,.38)" stroke-width="1"/>';
}

/* ------------------------------------------------------------------ 主角国 */
function athens() {
  const leaves = [];
  for (let i = 0; i < 9; i += 1) {
    const angle = (-40 + i * 10) * (Math.PI / 180);
    const x = 16 + Math.cos(angle) * 8.4;
    const y = 11.4 + Math.sin(angle) * 7.2;
    leaves.push(`<ellipse cx="${x.toFixed(2)}" cy="${y.toFixed(2)}" rx="1.15" ry=".5" fill="#d9b45a" transform="rotate(${(-40 + i * 10) + 90} ${x.toFixed(2)} ${y.toFixed(2)})"/>`);
  }
  return wrap(`
    ${field('#2e6fa3')}
    <circle cx="16" cy="11.4" r="9.1" fill="none" stroke="#d9b45a" stroke-width=".55" opacity=".75"/>
    ${leaves.join('')}
    <ellipse cx="16" cy="12.4" rx="3.1" ry="5" fill="#e2c27a"/>
    <ellipse cx="16" cy="12.4" rx="2.1" ry="3.9" fill="#b98f43"/>
    <circle cx="16" cy="7.9" r="2.5" fill="#e2c27a"/>
    <circle cx="14.9" cy="7.7" r="1.05" fill="#f6ecd2"/>
    <circle cx="17.1" cy="7.7" r="1.05" fill="#f6ecd2"/>
    <circle cx="14.9" cy="7.7" r=".48" fill="#22303f"/>
    <circle cx="17.1" cy="7.7" r=".48" fill="#22303f"/>
    <path d="M15.5 9.1 L16.5 9.1 L16 10.1 Z" fill="#8c6423"/>
    <path d="M12.8 11.4 q-1.5 1.6 0 3.4 M19.2 11.4 q1.5 1.6 0 3.4" fill="none" stroke="#8c6423" stroke-width=".7" stroke-linecap="round"/>
    <path d="M13.9 16.2 l-1.4 2.2 M18.1 16.2 l1.4 2.2" stroke="#d9b45a" stroke-width=".8" stroke-linecap="round"/>
    ${border()}
  `, { code: 'ATH' });
}

function venice() {
  return wrap(`
    ${field('#8f1f2e')}
    <rect x="0" y="0" width="32" height="2.2" fill="#c9a24b"/>
    <rect x="0" y="19.8" width="32" height="2.2" fill="#c9a24b"/>
    <path d="M9 5.2 h14 v8.2 c0 4.2 -4.2 6.2 -7 7.2 c-2.8 -1 -7 -3 -7 -7.2 Z" fill="#a32636" stroke="#e3bf74" stroke-width=".8"/>
    <path d="M11.2 7.1 h9.6 v6.1 c0 2.8 -2.7 4.4 -4.8 5.2 c-2.1 -.8 -4.8 -2.4 -4.8 -5.2 Z" fill="#c9a24b" opacity=".16"/>
    <path d="M13.2 12.6 c1.5 -1 2.1 -2.2 2.5 -3.6 c.3 .9 .9 1.6 1.8 2.2 c-.4 1.6 -1.1 2.7 -2.2 3.5 c-1.1 -.6 -1.8 -1.3 -2.1 -2.1 Z" fill="#e3bf74"/>
    <path d="M17.5 9 c2.4 -.6 4.1 .2 5.2 1.5 c-1.4 .2 -2.4 .8 -3.1 1.7 c.2 1.5 -.3 2.7 -1.4 3.6 c-.3 -1.7 -1 -2.8 -2 -3.5 c1.1 -.7 1.7 -1.8 1.3 -3.3 Z" fill="#e3bf74"/>
    <path d="M16.1 13.7 l.5 -4.1 l1.3 3.5" fill="none" stroke="#8f1f2e" stroke-width=".55" stroke-linecap="round"/>
    <circle cx="18.9" cy="8.7" r=".9" fill="#f3db9f"/>
    <path d="M9.4 17.4 h13.2" stroke="#e3bf74" stroke-width=".6" stroke-linecap="round"/>
    ${border()}
  `, { code: 'VEN' });
}

function germany() {
  return wrap(`
    <rect width="32" height="7.34" fill="#1b1b1b"/>
    <rect y="7.34" width="32" height="7.33" fill="#f2eee4"/>
    <rect y="14.67" width="32" height="7.33" fill="#b33b3b"/>
    <path d="M16 5.2 l1.1 2.4 h2.6 l-2.1 1.7 .8 2.5 -2.4 -1.5 -2.4 1.5 .8 -2.5 -2.1 -1.7 h2.6 Z" fill="#1b1b1b"/>
    <path d="M11.4 11 h3.1 l1.5 1.9 l1.5 -1.9 h3.1 v1.1 h-2.5 l-1.4 1.8 h-1.4 l-1.4 -1.8 h-2.5 Z" fill="#1b1b1b"/>
    <path d="M12.9 13.1 l3.1 2.3 l3.1 -2.3" fill="none" stroke="#a9822f" stroke-width=".55"/>
    <circle cx="16" cy="15.1" r="1.5" fill="none" stroke="#a9822f" stroke-width=".55"/>
    <path d="M16 13.9 v2.4 M14.8 15.1 h2.4" stroke="#a9822f" stroke-width=".45"/>
    ${border()}
  `, { code: 'DEU' });
}

function korea() {
  const trigram = (x, y, rotation) => {
    const bars = [-1, 0, 1].map((offset) => {
      const broken = offset !== 0;
      const cx = x;
      const cy = y + offset * 1.35;
      return broken
        ? `<path d="M${cx - 2.4} ${cy} h1.5 M${cx + .9} ${cy} h1.5" stroke="#222" stroke-width=".62"/>`
        : `<path d="M${cx - 2.4} ${cy} h4.8" stroke="#222" stroke-width=".62"/>`;
    }).join('');
    return `<g transform="rotate(${rotation} ${x} ${y})">${bars}</g>`;
  };
  return wrap(`
    ${field('#f4f1e8')}
    <circle cx="16" cy="11" r="4.6" fill="#c9333d"/>
    <path d="M11.4 11 a4.6 4.6 0 0 0 9.2 0 a2.3 2.3 0 0 0 -4.6 0 a2.3 2.3 0 0 1 -4.6 0 Z" fill="#2e5aa8"/>
    <circle cx="13.7" cy="11" r="2.3" fill="#c9333d"/>
    ${trigram(6.2, 4.6, -33)}
    ${trigram(25.8, 4.6, 33)}
    ${trigram(6.2, 17.4, 33)}
    ${trigram(25.8, 17.4, -33)}
    ${border()}
  `, { code: 'KOR' });
}

/* ------------------------------------------------------------ 核心邻国 */
function spain() {
  return wrap(`${field('#a63232')}<rect y="5.5" width="32" height="11" fill="#d8b04a"/><circle cx="9" cy="11" r="2.1" fill="#a63232" opacity=".8"/>${border()}`, { code: 'SPA' });
}

function persia() {
  return wrap(`
    <rect width="10.67" height="22" fill="#3f7a4f"/>
    <rect x="10.67" width="10.66" height="22" fill="#f0e6cf"/>
    <rect x="21.33" width="10.67" height="22" fill="#a63232"/>
    <path d="M15 8 c1.4 -.8 2.4 -.2 2.6 1.2 c1.2 -.4 2.2 .3 2.2 1.5 c0 1.4 -1.2 2.2 -2.4 2.2 l-.4 2.4 l-1.4 -.2 l.5 -2.5 c-1.1 -.5 -1.7 -1.5 -1.5 -2.7 Z" fill="#c9a24b"/>
    ${border()}
  `, { code: 'PER' });
}

function corinth() {
  return wrap(`
    ${field('#bf7e38')}
    <path d="M9 16.5 c1.5 -4 4.2 -6.5 8 -7.5 l.5 1.8 c-2.2 .9 -3.4 2 -4.2 3.5 c2.2 -1.4 4.4 -1.5 6.4 -.6 c-1.4 1.8 -3.4 2.8 -5.8 3.1 l-1.9 2.2 Z" fill="#2e2620"/>
    <path d="M12.2 9.8 l2.4 -2.6 l2.4 .9 l-2.2 2.5 Z" fill="#2e2620"/>
    ${border()}
  `, { code: 'COR' });
}

function thebes() {
  return wrap(`
    ${field('#5e7a45')}
    <path d="M8.2 5.6 l3.1 3.1 l-1.2 1.2 l-3.1 -3.1 Z" fill="#efe6cf"/>
    <path d="M23.8 5.6 l-3.1 3.1 l1.2 1.2 l3.1 -3.1 Z" fill="#efe6cf"/>
    <path d="M16 9.2 l2.2 3.2 l2.4 -1.4 l-1.4 4.1 l-3.2 .6 l-3.2 -.6 l-1.4 -4.1 l2.4 1.4 Z" fill="#efe6cf"/>
    ${border()}
  `, { code: 'THE' });
}

function ottoman() {
  return wrap(`
    ${field('#a72f36')}
    <circle cx="15.2" cy="11" r="5" fill="#f1e7cf"/>
    <circle cx="17.3" cy="10.2" r="4.2" fill="#a72f36"/>
    <path d="M21.4 7.4 l.65 1.5 l1.6 .2 l-1.2 1.1 l.35 1.6 l-1.4 -.85 l-1.4 .85 l.35 -1.6 l-1.2 -1.1 l1.6 -.2 Z" fill="#f1e7cf"/>
    ${border()}
  `, { code: 'OTT' });
}

function genoa() {
  return wrap(`
    ${field('#f0ece2')}
    <path d="M13.7 0 h4.6 v22 h-4.6 Z" fill="#a63232"/>
    <path d="M0 8.8 h32 v4.4 h-32 Z" fill="#a63232"/>
    ${border()}
  `, { code: 'GEN' });
}

function hre() {
  return wrap(`
    ${field('#bfa048')}
    <path d="M16 3.2 l1.2 2.4 l2.6 -.3 l-1.4 2.2 l2 1.6 l-2.6 .5 l-1.8 2 l-1.8 -2 l-2.6 -.5 l2 -1.6 l-1.4 -2.2 l2.6 .3 Z" fill="#1e2420"/>
    <path d="M8.5 12.6 c1.8 -1.2 3.4 -1.2 4.9 .2 c1.1 -.9 1.7 -1.2 2.6 -1.2 c.9 0 1.5 .3 2.6 1.2 c1.5 -1.4 3.1 -1.4 4.9 -.2 c-1.6 1 -2.4 2.3 -2.6 3.9 h-10 c-.2 -1.6 -1 -2.9 -2.4 -3.9 Z" fill="#1e2420"/>
    ${border()}
  `, { code: 'HRE' });
}

function papacy() {
  return wrap(`
    ${field('#c7b98b')}
    <path d="M9.5 14.5 l3.2 -6 l1.4 .8 l-3.2 6 Z M22.5 14.5 l-3.2 -6 l-1.4 .8 l3.2 6 Z" fill="#8a6a2f"/>
    <circle cx="12.5" cy="8.7" r="1.35" fill="none" stroke="#8a6a2f" stroke-width=".7"/>
    <circle cx="19.5" cy="8.7" r="1.35" fill="none" stroke="#8a6a2f" stroke-width=".7"/>
    <path d="M11 14.5 h10 M14 14.5 v3.4 M18 14.5 v3.4" stroke="#8a6a2f" stroke-width=".75"/>
    ${border()}
  `, { code: 'PAP' });
}

function britain() {
  const star = (x, y) => `<circle cx="${x}" cy="${y}" r=".45" fill="#f0ece2"/>`;
  return wrap(`
    ${field('#2f4f86')}
    <path d="M0 0 L32 22 M32 0 L0 22" stroke="#f0ece2" stroke-width="5"/>
    <path d="M0 0 L32 22 M32 0 L0 22" stroke="#b33b3b" stroke-width="2.1"/>
    <path d="M16 0 v22 M0 11 h32" stroke="#f0ece2" stroke-width="7"/>
    <path d="M16 0 v22 M0 11 h32" stroke="#b33b3b" stroke-width="3.6"/>
    ${star(4.5, 3.5)}${star(9, 3.5)}${star(4.5, 7.5)}${star(9, 7.5)}
    ${border()}
  `, { code: 'GBR' });
}

function france() {
  return wrap(`<rect width="10.67" height="22" fill="#355f96"/><rect x="10.67" width="10.66" height="22" fill="#f0ece2"/><rect x="21.33" width="10.67" height="22" fill="#a63232"/>${border()}`, { code: 'FRA' });
}

function russia() {
  return wrap(`<rect width="32" height="7.33" fill="#f0ece2"/><rect y="7.33" width="32" height="7.33" fill="#355f96"/><rect y="14.66" width="32" height="7.34" fill="#a63232"/><circle cx="16" cy="11" r="2.6" fill="none" stroke="#c9a24b" stroke-width=".5"/>${border()}`, { code: 'RUS' });
}

function austria() {
  return wrap(`
    <rect width="32" height="7.33" fill="#a63232"/>
    <rect y="7.33" width="32" height="7.33" fill="#f0ece2"/>
    <rect y="14.66" width="32" height="7.34" fill="#a63232"/>
    <path d="M13.2 7.4 h5.6 v5.4 c0 2.1 -2.8 3.3 -2.8 3.3 s-2.8 -1.2 -2.8 -3.3 Z" fill="#c9a24b" stroke="#8a6a2f" stroke-width=".45"/>
    ${border()}
  `, { code: 'AUT' });
}

function usa() {
  const stripes = [];
  for (let i = 0; i < 13; i += 1) {
    if (i % 2 === 0) stripes.push(`<rect y="${i * 1.69}" width="32" height="1.69" fill="#a63232"/>`);
  }
  const stars = [];
  for (let row = 0; row < 4; row += 1) {
    for (let col = 0; col < 5; col += 1) {
      stars.push(`<circle cx="${2.4 + col * 2.2 + (row % 2) * 1.1}" cy="${2.2 + row * 2.2}" r=".38" fill="#f0ece2"/>`);
    }
  }
  return wrap(`${field('#f0ece2')}${stripes.join('')}<rect width="13.4" height="8.8" fill="#2f4f86"/>${stars.join('')}${border()}`, { code: 'USA' });
}

function japan() {
  return wrap(`${field('#f4f1e8')}<circle cx="16" cy="11" r="6" fill="#b83b4d"/>${border()}`, { code: 'JPN' });
}

function china() {
  const minor = [
    [20.5, 5.2], [22.4, 7.4], [22.1, 10], [20.4, 12.1],
  ].map(([x, y]) => `<circle cx="${x}" cy="${y}" r=".75" fill="#e3bf74"/>`).join('');
  return wrap(`
    ${field('#bd3c30')}
    <path d="M8 4.4 l1.1 2.4 l2.6 .2 l-2 1.7 l.7 2.5 l-2.4 -1.4 l-2.4 1.4 l.7 -2.5 l-2 -1.7 l2.6 -.2 Z" fill="#e3bf74"/>
    ${minor}
    ${border()}
  `, { code: 'CHN' });
}

function imf() {
  return wrap(`
    ${field('#29999c')}
    <circle cx="16" cy="11" r="7.2" fill="none" stroke="#e3bf74" stroke-width=".8"/>
    <ellipse cx="16" cy="11" rx="3.2" ry="7.2" fill="none" stroke="#e3bf74" stroke-width=".55"/>
    <path d="M9 8 h14 M9 14 h14 M16 3.8 v14.4" stroke="#e3bf74" stroke-width=".45"/>
    <path d="M6 18.4 h20" stroke="#e3bf74" stroke-width=".7"/>
    ${border()}
  `, { code: 'IMF' });
}

function greece() {
  return wrap(`
    <rect width="32" height="22" fill="#3f6f9e"/>
    <rect y="2.44" width="32" height="2.44" fill="#f0ece2"/>
    <rect y="7.33" width="32" height="2.44" fill="#f0ece2"/>
    <rect y="12.22" width="32" height="2.44" fill="#f0ece2"/>
    <rect y="17.11" width="32" height="2.44" fill="#f0ece2"/>
    <rect width="12.8" height="12.2" fill="#2f4f86"/>
    <path d="M6.4 0 v12.2 M0 6.1 h12.8" stroke="#f0ece2" stroke-width="2.1"/>
    ${border()}
  `, { code: 'GRC' });
}

function italy() {
  return wrap(`<rect width="10.67" height="22" fill="#4f7a52"/><rect x="10.67" width="10.66" height="22" fill="#f0ece2"/><rect x="21.33" width="10.67" height="22" fill="#a63232"/>${border()}`, { code: 'ITA' });
}

/* --------------------------------------------------------------- 兜底 */
function generic(code) {
  const color = HISTORIC_COLORS[code] || GENERIC_PALETTE[hashString(code) % GENERIC_PALETTE.length];
  const initials = String(code || '?').slice(0, 2).toUpperCase();
  return wrap(`
    ${field(color)}
    <path d="M0 0 h32 v22 h-32 Z" fill="none" stroke="rgba(0,0,0,.28)" stroke-width="1"/>
    <text x="16" y="14.2" text-anchor="middle" font-family="Georgia, serif" font-size="7.4"
          fill="rgba(248,242,224,.9)" letter-spacing=".5">${initials}</text>
  `, { code });
}

const RENDERERS = {
  ATH: athens,
  VEN: venice,
  DEU: germany,
  KOR: korea,
  SPA: spain,
  PER: persia,
  COR: corinth,
  THE: thebes,
  OTT: ottoman,
  GEN: genoa,
  HRE: hre,
  PAP: papacy,
  GBR: britain,
  FRA: france,
  RUS: russia,
  AUT: austria,
  USA: usa,
  JPN: japan,
  CHN: china,
  IMF: imf,
  GRC: greece,
  ITA: italy,
};

/**
 * 返回国旗 HTML：命中本地真实素材时输出 <span class="flag-frame"><img …>，
 * 否则回退到内联 SVG。函数名保持向后兼容。
 */
export function renderFlagSvg(code, { size = 32, className = '', name = '' } = {}) {
  const key = String(code || '').toUpperCase();
  const width = Math.max(8, Number(size) || 32);
  const file = manifestFile(key, name);
  if (file) {
    const height = Math.round(width * RATIO * 100) / 100;
    const cls = className ? ` ${className}` : '';
    const alt = `${name || key} 国旗`;
    return `<span class="flag-frame${cls}" style="--flag-w:${width}px;--flag-h:${height}px">`
      + `<img class="flag-img" src="assets/flags/${encodeURIComponent(file)}" alt="${escapeAttr(alt)}" loading="lazy" decoding="async" /></span>`;
  }
  const render = RENDERERS[key] || generic;
  const svg = render(key);
  const height = Math.round(width * RATIO * 100) / 100;
  const cls = className ? ` ${className}` : '';
  return svg
    .replace(/width="32"/, `width="${width}"`)
    .replace(/height="22"/, `height="${height}"`)
    .replace('class="flag-svg"', `class="flag-svg${cls}"`);
}

export const FLAG_CODES = Object.freeze(Object.keys(RENDERERS));

export default renderFlagSvg;
