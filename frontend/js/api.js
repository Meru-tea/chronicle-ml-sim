/**
 * api.js — 6 个 RESTful 接口的统一封装。
 * 无第三方依赖；仅使用 fetch。所有失败统一抛出 ApiError，并广播到注册的错误处理器。
 */

export class ApiError extends Error {
  constructor(message, { status = 0, payload = null, context = '' } = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.payload = payload;
    this.context = context;
  }
}

const errorHandlers = new Set();

/** 注册统一错误提示处理器，返回取消注册函数。 */
export function onApiError(handler) {
  errorHandlers.add(handler);
  return () => errorHandlers.delete(handler);
}

function emitError(error, context) {
  for (const handler of errorHandlers) {
    try {
      handler(error, context);
    } catch (nested) {
      console.error('[api] 错误处理器自身异常', nested);
    }
  }
  try {
    window.dispatchEvent(new CustomEvent('api:error', { detail: { error, context } }));
  } catch {
    /* 非浏览器环境忽略 */
  }
}

const CONTEXT_LABEL = {
  startEra: '载入时代剧本',
  previewTurn: '推演政策影响',
  diplomacyAct: '外交行动结算',
  nextTurn: '推进回合',
  continueEndless: '进入自由延续模式',
  regimeAct: '颁布政体决议',
  provinceAct: '执行省份建设/行动',
  polities: '读取政体注册表',
  polityDetail: '读取政体详情',
  subjectAct: '属国管理行动',
  colonyAct: '殖民地管理行动',
  xray: '读取算法透视',
  modelGuide: '读取模型图鉴',
};

async function request(path, { method = 'GET', body, signal } = {}) {
  let response;
  try {
    response = await fetch(path, {
      method,
      cache: 'no-store',
      credentials: 'same-origin',
      headers: body === undefined ? { Accept: 'application/json' } : { Accept: 'application/json', 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
  } catch (error) {
    if (error?.name === 'AbortError') throw error;
    throw new ApiError('无法连接后端服务，请确认本地服务已启动。', { status: 0, payload: null });
  }

  const text = await response.text();
  let payload = null;
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      throw new ApiError('后端返回了无法解析的响应。', { status: response.status, payload: text });
    }
  }

  if (!response.ok) {
    const detail = payload && (payload.detail || payload.message || payload.error);
    const message = typeof detail === 'string' && detail ? detail : `请求失败（HTTP ${response.status}）`;
    throw new ApiError(message, { status: response.status, payload });
  }

  if (payload === null) {
    throw new ApiError('后端返回了空响应。', { status: response.status });
  }

  return payload;
}

async function guard(name, run) {
  try {
    return await run();
  } catch (error) {
    if (error?.name === 'AbortError') throw error;
    const apiError = error instanceof ApiError
      ? error
      : new ApiError(error?.message || '未知网络错误', {});
    apiError.context = CONTEXT_LABEL[name] || name;
    emitError(apiError, CONTEXT_LABEL[name] || name);
    throw apiError;
  }
}

export const api = {
  /** POST /api/era/start */
  startEra(eraId, difficulty = 'standard') {
    const mode = difficulty === 'hardcore' ? 'hardcore' : 'standard';
    return guard('startEra', () => request('/api/era/start', {
      method: 'POST',
      body: { era_id: eraId, difficulty: mode },
    }));
  },

  /** POST /api/turn/preview（可选 signal：新推演 / 换局时中止在途请求） */
  previewTurn(eraId, sliders, signal) {
    return guard('previewTurn', () => request('/api/turn/preview', {
      method: 'POST',
      body: { era_id: eraId, sliders: { ...sliders } },
      signal,
    }));
  },

  /**
   * POST /api/diplomacy/act
   * @param peaceProvinces 省份级和谈选择（v3 §5.3，仅 sue_peace 时下发）。
   */
  diplomacyAct(targetCountry, action, peaceTerms = null, allyIds = null, peaceProvinces = null) {
    const body = { target_country: targetCountry, action };
    if (Array.isArray(peaceTerms) && peaceTerms.length) {
      body.peace_terms = peaceTerms;
    }
    // 仅在有明确名单时下发，保持对 RequestModel(extra="forbid") 的完全兼容。
    if (Array.isArray(allyIds) && allyIds.length > 0) {
      body.ally_ids = allyIds;
    }
    if (Array.isArray(peaceProvinces) && peaceProvinces.length > 0) {
      body.peace_provinces = peaceProvinces.map((item) => String(item));
    }
    return guard('diplomacyAct', () => request('/api/diplomacy/act', {
      method: 'POST',
      body,
    }));
  },

  /** GET /api/polities —— v3 §3.1：政体注册表全景（含属国 / 殖民地 / 泛化战争）。 */
  polities() {
    return guard('polities', () => request('/api/polities'));
  },

  /** GET /api/polities/{code} —— v3 §3.1：单政体详情（未知政体 404）。 */
  polityDetail(code) {
    const safe = encodeURIComponent(String(code || '').trim());
    return guard('polityDetail', () => request(`/api/polities/${safe}`));
  },

  /** POST /api/subject/act —— v3 §4.1：属国管理动作（点数不足 400）。 */
  subjectAct(code, action, params = null) {
    return guard('subjectAct', () => request('/api/subject/act', {
      method: 'POST',
      body: { code, action, params: (params && typeof params === 'object') ? params : {} },
    }));
  },

  /** POST /api/colony/act —— v3 §4.2：殖民地管理动作（点数不足 400）。 */
  colonyAct(colonyId, action, params = null) {
    return guard('colonyAct', () => request('/api/colony/act', {
      method: 'POST',
      body: { colony_id: colonyId, action, params: (params && typeof params === 'object') ? params : {} },
    }));
  },

  /** POST /api/turn/next */
  nextTurn(sliders, selectedEventOptionId = null) {
    return guard('nextTurn', () => request('/api/turn/next', {
      method: 'POST',
      body: { sliders: { ...sliders }, selected_event_option_id: selectedEventOptionId },
    }));
  },

  /** POST /api/game/continue —— 剧本回合结束后进入无限延续模式（无事件）。 */
  continueEndless() {
    return guard('continueEndless', () => request('/api/game/continue', {
      method: 'POST',
    }));
  },

  /** POST /api/regime/act */
  regimeAct(action) {
    return guard('regimeAct', () => request('/api/regime/act', {
      method: 'POST',
      body: { action },
    }));
  },

  /** POST /api/province/act —— Phase 2 预留：省份发展投资 / 修筑堡垒等建设行动。 */
  provinceAct(provinceId, action) {
    return guard('provinceAct', () => request('/api/province/act', {
      method: 'POST',
      body: { province_id: provinceId, action },
    }));
  },

  /** GET /api/turn/xray */
  xray(signal) {
    return guard('xray', () => request('/api/turn/xray', { signal }));
  },

  /** GET /api/models/guide */
  modelGuide() {
    return guard('modelGuide', () => request('/api/models/guide'));
  },

  /**
   * 静默探测后端是否已有进行中的对局。
   *
   * 直连 request（绕过 guard），因此 409 / 网络失败 / 无对局都不会弹出错误 Toast，
   * 也不会写入全局错误广播，仅返回布尔值供引导页决定下一步。
   */
  async probeActiveGame() {
    try {
      await request('/api/turn/xray');
      return true;
    } catch (error) {
      if (error?.name === 'AbortError') throw error;
      return false;
    }
  },
};

export default api;
