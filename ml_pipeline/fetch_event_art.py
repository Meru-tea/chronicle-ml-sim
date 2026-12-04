"""采集四时代 84 个事件选项的历史配图并离线化到 ``frontend/assets/events/``。

数据源：Wikimedia Commons 检索 API（``generator=search`` + ``gsrnamespace=6``），
按每个选项的具体历史主题取公有领域名画、古典雕塑/陶瓶画、文艺复兴油画、
一战档案照片/军事画作、现代首尔与金融区真实摄影。

流程：
1. 读取 ``backend/era_configs/era{1..4}.json`` 的 28 个事件 / 84 个选项，逐项校验 id；
2. 每个选项按差异化的英文检索词组检索，按取景比例、分辨率、关键词命中打分择优；
3. 全局去重：同一张 Commons 源图只允许使用一次（84 张互不重复）；
4. Pillow 统一 ``ImageOps.fit`` 居中裁切为 480×300（16:10），JPEG quality=82 optimize；
5. 写出 ``manifest.json``（by_option / by_event / credits），并自检覆盖度与文件合法性。

用法：
    python ml_pipeline/fetch_event_art.py [--force] [--only era1]

产物：
* ``frontend/assets/events/<option_id>.jpg``（84 张，480×300）；
* ``frontend/assets/events/manifest.json``：前端 eventArt.js 直接查表，运行时零联网。
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
from pathlib import Path

import requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
ERA_DIR = ROOT / "backend" / "era_configs"
ART_DIR = ROOT / "frontend" / "assets" / "events"
MANIFEST_PATH = ART_DIR / "manifest.json"

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "chronicle-ml-sim/1.0 (offline event art sync; educational history game)"
TARGET_SIZE = (480, 300)
JPEG_QUALITY = 82
THUMB_WIDTH = 640
SEARCH_LIMIT = 24
RETRIES = 3
TIMEOUT = (15, 90)

# 非画作/非场景素材：图徽、地图、图表、扫描页、印章等一票否决。
BLOCKED = (
    "logo", "icon", "flag", "map", "diagram", "signature", "text", "page",
    "scan", "pdf", "coat_of_arms", "coat of arms", "seal", "chart", "svg",
    "graph", "plan.", "template", "wikidata", "noimage", "placeholder",
    "disambig", "commons-logo", "edit-", "banner", "journal", "cover",
    "catalogue", "catalog", "magazine", "postcard", "stamp", "book plate",
    "greatest nations", "all nations", "historical library", "exhibition",
    "coin", "numismatic", "banknote", "text-book", "textbook",
    "state plan", "floor plan", "site plan", "grundriss", " plan of",
    "architectural drawing", "reconstruction drawing", "cross section", "restored",
    "reflections of lost", "ceiling", "ceilling", "treatise", "text book",
)

# 检索式里的通用词：不参与主题词命中判断，避免「painting」把无关画作顶上来。
STOPWORDS = frozenset(
    """ancient greek painting paintings oil engraving photo photograph century
    19th 18th 17th 16th medieval renaissance historical history old master
    portrait scene view art museum with from that this their over into
    the and of in on at to for by century-style merchant merchants""".split()
)

MIN_INTERVAL = 1.1  # Commons 对匿名检索限流较紧，逐次请求留出间隔
_last_call = 0.0

# ---------------------------------------------------------------------------
# 84 个选项的差异化检索词（q = 按优先级排列的检索式，p = 命中加权的主题词）
# ---------------------------------------------------------------------------
SPECS: dict[str, dict[str, object]] = {
    # ===================== 第一章 雅典（前 5 世纪） =====================
    "plague_quarantine": {
        "q": ["Plague of Athens Sweerts", "Plague in an Ancient City painting", "Athens Acropolis Parthenon"],
        "p": ["plague", "athens", "painting", "oil"],
    },
    "plague_rural_evacuation": {
        "q": ["olive grove Greece painting", "Attica landscape painting 19th century", "Greek village painting"],
        "p": ["olive", "greece", "landscape", "painting"],
    },
    "plague_negotiate_truce": {
        "q": ["Peace of Nicias", "ancient Greek herald kerykeion", "Mercury caduceus painting"],
        "p": ["peace", "herald", "caduceus"],
    },
    "sicily_launch": {
        "q": ["Athenian trireme vase", "Greek ship vase painting", "oared ship Greek vase"],
        "p": ["trireme", "vase", "oars"],
        "m": ("trireme", "vase", "oars", "ship"),
    },
    "sicily_recon_only": {
        "q": ["Akrotiri ship fresco", "ancient Greek ship fresco", "Aegean Bronze Age ship"],
        "p": ["fresco", "ship", "akrotiri"],
        "m": ("fresco", "akrotiri", "ship"),
    },
    "sicily_recall_alcibiades": {
        "q": ["Alcibiades", "Alcibiades Socrates painting", "ostracism ostracon Athens"],
        "p": ["alcibiades", "socrates", "ostracon"],
    },
    "aegospotami_disperse": {
        "q": ["Lysander Sparta", "ancient Greek naval battle painting", "trireme ramming battle"],
        "p": ["lysander", "naval", "battle"],
        "m": ("lysander", "naval", "battle", "trireme"),
    },
    "aegospotami_concentrate": {
        "q": ["Battle of Salamis painting", "Greek trireme battle painting", "Aegean ancient warship"],
        "p": ["salamis", "battle", "trireme"],
    },
    "aegospotami_negotiate": {
        "q": ["Long Walls Athens", "ancient Athens city walls", "Spartan army ancient Greece"],
        "p": ["wall", "athens", "sparta"],
    },
    "dyn_revolt_relief": {
        "q": ["Treasury of the Athenians Delphi", "Athenian tribute inscription", "Parthenon frieze"],
        "p": ["treasury", "delphi", "tribute"],
        "m": ("treasury", "delphi", "tribute", "frieze", "inscription"),
    },
    "dyn_revolt_fleet": {
        "q": ["Piraeus ancient harbour", "Athenian fleet painting", "Greek trireme harbour"],
        "p": ["piraeus", "harbour", "fleet"],
    },
    "dyn_revolt_council": {
        "q": ["Theatre of Delos", "Delos sanctuary ruins", "Delos temple ruins"],
        "p": ["delos", "theatre"],
        "m": ("delos",),
    },
    "dyn_grain_buy": {
        "q": ["Alexandria harbour 19th century", "Alexandria panorama engraving", "ancient Alexandria Pharos"],
        "p": ["alexandria", "harbour"],
        "m": ("alexandria",),
    },
    "dyn_grain_ration": {
        "q": ["ancient Greek agora painting", "bread grain sacks painting", "Greek market ancient"],
        "p": ["agora", "market", "grain"],
    },
    "dyn_grain_convoy": {
        "q": ["ancient Greek sailing ship", "Roman grain ship", "Greek merchant vessel ancient"],
        "p": ["sailing", "ship", "grain"],
    },
    "dyn_oligarch_suppress": {
        "q": ["Greek hoplite painting", "Athenian guard spear", "ancient Greek soldier arrest"],
        "p": ["hoplite", "greek", "soldier"],
    },
    "dyn_oligarch_compromise": {
        "q": ["Demosthenes orator painting", "ancient Greek orator", "Athenian assembly painting"],
        "p": ["demosthenes", "orator", "assembly"],
        "m": ("demosthenes", "orator", "assembly"),
    },
    "dyn_oligarch_assembly": {
        "q": ["Athenian democracy painting", "ostraca Athens Agora", "Greek citizen assembly vote"],
        "p": ["democracy", "ostraca", "athenian"],
    },
    "dyn_raid_wall": {
        "q": ["hoplite phalanx painting", "Battle of Plataea", "Spartan army marching"],
        "p": ["hoplite", "phalanx", "plataea"],
        "m": ("hoplite", "phalanx", "plataea", "spartan"),
    },
    "dyn_raid_sortie": {
        "q": ["Athenian cavalry painting", "ancient Greek horseman vase", "Greek cavalry relief"],
        "p": ["cavalry", "horseman", "greek"],
    },
    "dyn_raid_negotiate": {
        "q": ["Corinth ancient temple", "ancient Corinth ruins painting", "Temple of Corinth"],
        "p": ["corinth", "temple", "greece"],
    },
    # ===================== 第二章 威尼斯（14 世纪） =====================
    "plague_health_board": {
        "q": ["Venice plague doctor", "Lazzaretto Venice", "Venice quarantine 14th century"],
        "p": ["plague", "venice", "lazzaretto"],
    },
    "plague_charity_trade": {
        "q": ["Scuola Grande Venice painting", "Venice Grand Canal Bellini", "Venetian confraternity painting"],
        "p": ["venice", "canal", "painting"],
    },
    "plague_lockdown": {
        "q": ["Venice lagoon painting", "Venice Arsenal gate", "Canaletto Venice view"],
        "p": ["venice", "lagoon", "canaletto"],
    },
    "genoa_sapienza_battle": {
        "q": ["Battle of Sapienza", "Venetian galley battle painting", "galley naval battle 14th century"],
        "p": ["galley", "battle", "venetian"],
    },
    "genoa_lagoon_defense": {
        "q": ["Chioggia War Venice", "Malamocco fort Venice", "Venetian lagoon fortress"],
        "p": ["chioggia", "malamocco", "fortress"],
        "m": ("chioggia", "malamocco", "fortress", "fort"),
    },
    "genoa_papal_mediation": {
        "q": ["Doge of Venice painting", "Treaty of Turin 1381", "pope mediation painting"],
        "p": ["doge", "pope", "venice"],
    },
    "levant_ottoman_treaty": {
        "q": ["Constantinople Ottoman painting", "Sultan Mehmed II painting", "Bosphorus painting 19th century"],
        "p": ["constantinople", "ottoman", "sultan"],
    },
    "levant_armed_convoy": {
        "q": ["Venetian war galley painting", "galley at sea engraving", "oared galley Mediterranean"],
        "p": ["galley", "fleet", "oar"],
        "m": ("galley", "fleet", "oared", "rowing"),
    },
    "levant_alexandria": {
        "q": ["Alexandria harbour painting 19th century", "Mamluk Cairo painting", "spice trade painting"],
        "p": ["alexandria", "mamluk", "spice"],
    },
    "dyn_lazzaretto_enforce": {
        "q": ["The Plague of Ashdod Poussin", "Poussin plague painting", "plague of Ashdod"],
        "p": ["ashdod", "poussin"],
        "m": ("ashdod", "poussin"),
    },
    "dyn_lazzaretto_relief": {
        "q": ["Scuola Grande di San Rocco Tintoretto", "Venetian brotherhood painting", "charity distribution painting"],
        "p": ["scuola", "charity", "brotherhood"],
        "m": ("scuola", "charity", "brotherhood", "almsgiving"),
    },
    "dyn_lazzaretto_lift": {
        "q": ["Rialto market Venice painting", "Venice merchants painting", "Venice cargo unloading"],
        "p": ["rialto", "market", "venice"],
    },
    "dyn_pirates_escort": {
        "q": ["Barbary pirates painting", "corsair galley", "pirate ship painting 17th century"],
        "p": ["pirate", "corsair", "galley"],
    },
    "dyn_pirates_insurance": {
        "q": ["Rialto Bridge Venice", "Venetian banker painting", "marine insurance 17th century"],
        "p": ["rialto", "bank", "venice"],
    },
    "dyn_pirates_bribe": {
        "q": ["Venetian ambassador Istanbul", "Ottoman tribute", "bribery painting old master"],
        "p": ["ambassador", "ottoman", "tribute"],
    },
    "dyn_debt_forced_loan": {
        "q": ["Doge's Palace interior Venice", "Venetian Senate hall", "Council of Ten Venice"],
        "p": ["senate", "doge", "venice"],
    },
    "dyn_debt_austerity": {
        "q": ["counting money painting", "Venetian mint", "money changer painting Renaissance"],
        "p": ["money", "mint", "banker"],
    },
    "dyn_debt_monte": {
        "q": ["Piazza San Marco Venice painting", "Venetian Renaissance palace", "Venice archive room"],
        "p": ["venice", "piazza", "palace"],
    },
    "dyn_strike_concede": {
        "q": ["Venice Arsenal shipyard", "arsenal workers Venice painting", "Venetian shipwright"],
        "p": ["arsenal", "shipyard", "venice"],
    },
    "dyn_strike_break": {
        "q": ["weaving workshop painting", "guild workshop medieval", "wool workers loom"],
        "p": ["weaver", "workshop", "guild"],
        "m": ("weav", "workshop", "guild", "loom", "wool"),
    },
    "dyn_strike_mediate": {
        "q": ["St Mark's Basilica Venice", "Venetian patriarch procession", "religious procession Venice painting"],
        "p": ["basilica", "procession", "venice"],
    },
    # ===================== 第三章 德意志（1908–1914） =====================
    "bosnia_back_austria": {
        "q": ["Franz Joseph I portrait painting", "Emperor Franz Joseph 1908", "Franz Joseph uniform"],
        "p": ["franz", "joseph", "emperor"],
        "m": ("portrait", "emperor", "franz joseph"),
    },
    "bosnia_international_conference": {
        "q": ["Congress of Berlin 1878", "European diplomats conference 19th century", "Congress of Vienna painting"],
        "p": ["congress", "berlin", "diplomat"],
    },
    "bosnia_press_russia": {
        "q": ["Nicholas II of Russia portrait", "Russian Empire foreign minister", "Saint Petersburg 1900s"],
        "p": ["nicholas", "russia", "petersburg"],
    },
    "agadir_gunboat": {
        "q": ["SMS Panther gunboat", "Agadir crisis 1911", "gunboat Panther Morocco"],
        "p": ["panther", "agadir", "gunboat"],
    },
    "agadir_negotiate": {
        "q": ["Morocco Agadir 1911", "French colonial Morocco painting", "Tangier 1900s"],
        "p": ["morocco", "agadir", "tangier"],
    },
    "agadir_silent": {
        "q": ["Kaiserliche Marine battleship", "German dreadnought 1910", "Kiel shipyard 1910"],
        "p": ["battleship", "navy", "german"],
    },
    "sarajevo_blank_cheque": {
        "q": ["Archduke Franz Ferdinand portrait", "Sarajevo assassination illustration", "Gavrilo Princip"],
        "p": ["ferdinand", "sarajevo", "princip"],
        "m": ("ferdinand", "archduke", "princip", "assassinat"),
    },
    "sarajevo_restrain_austria": {
        "q": ["Hague Peace Conference 1899", "Peace Palace The Hague", "Bertha von Suttner"],
        "p": ["hague", "peace", "conference"],
    },
    "sarajevo_mobilize_only": {
        "q": ["German mobilization 1914", "Berlin 1914 crowd", "German soldiers 1914 departing"],
        "p": ["mobilization", "1914", "german"],
    },
    "dyn_border_apologize": {
        "q": ["soldiers 1914 trench", "border patrol soldiers 1914", "infantry outpost 1914"],
        "p": ["soldier", "trench", "patrol"],
        "m": ("soldier", "trench", "patrol", "outpost"),
    },
    "dyn_border_reinforce": {
        "q": ["German infantry 1914", "Prussian army parade", "military column march 1914"],
        "p": ["infantry", "prussian", "army"],
    },
    "dyn_border_arbitrate": {
        "q": ["Permanent Court of Arbitration", "Hague tribunal", "international court 1900"],
        "p": ["arbitration", "hague", "court"],
    },
    "dyn_arms_concede": {
        "q": ["Krupp factory Essen", "steel mill workers 1910", "Ruhr coal mine 1900"],
        "p": ["krupp", "steel", "factory"],
    },
    "dyn_arms_crackdown": {
        "q": ["Streik Berlin 1910", "German strike 1912", "labour strike Germany 1910"],
        "p": ["streik", "strike"],
        "m": ("streik", "strike"),
    },
    "dyn_arms_mediate": {
        "q": ["church service painting 19th century", "congregation church painting", "prayer meeting painting"],
        "p": ["congregation", "service", "prayer"],
        "m": ("congregation", "service", "prayer", "worship"),
    },
    "dyn_isolation_summit": {
        "q": ["diplomats meeting 1914", "peace conference delegates", "political congress 1910"],
        "p": ["diplomat", "delegate", "congress"],
        "m": ("diplomat", "delegate", "congress", "conference"),
    },
    "dyn_isolation_bribe": {
        "q": ["Reichsbank Berlin", "German gold mark banknotes", "German loan 1914"],
        "p": ["reichsbank", "gold", "loan"],
    },
    "dyn_isolation_autarky": {
        "q": ["harvest painting 19th century", "rye field painting", "farm labourers painting"],
        "p": ["harvest", "rye", "farm"],
        "m": ("harvest", "rye", "farm", "field"),
    },
    "dyn_fiscal_austerity": {
        "q": ["Reichstag building Berlin 1900", "Berlin street 1900", "German Empire parliament"],
        "p": ["reichstag", "berlin", "parliament"],
    },
    "dyn_fiscal_relief": {
        "q": ["Volksküche Berlin 1900", "soup kitchen Berlin", "poor relief Germany 1900"],
        "p": ["volksküche", "soup", "relief"],
        "m": ("volksküche", "soup", "suppenküche", "relief"),
    },
    "dyn_fiscal_war_bonds": {
        "q": ["Kriegsanleihe Plakat", "German war loan poster 1918", "Zeichnet Kriegsanleihe"],
        "p": ["kriegsanleihe", "anleihe", "poster"],
        "m": ("kriegsanleihe", "anleihe"),
    },
    # ===================== 第四章 韩国（1997–2000） =====================
    "imf_accept": {
        "q": ["Yeouido Seoul skyline", "Seoul financial district", "Seoul skyline Han river"],
        "p": ["yeouido", "seoul"],
        "m": ("seoul", "yeouido"),
    },
    "imf_reject_capital_controls": {
        "q": ["Bank of Korea headquarters", "Korean won banknotes", "currency exchange rate board"],
        "p": ["korea", "won", "currency"],
        "m": ("bank of korea", "won", "currency"),
    },
    "imf_renegotiate": {
        "q": ["IMF meeting", "International Monetary Fund conference", "negotiation meeting table"],
        "p": ["imf", "monetary", "negotiat"],
        "m": ("imf", "monetary", "negotiat"),
    },
    "chaebol_reform": {
        "q": ["Hyundai Heavy Industries shipyard", "Ulsan shipyard", "Samsung factory"],
        "p": ["hyundai", "shipyard", "ulsan"],
        "m": ("hyundai", "shipyard", "ulsan", "samsung"),
    },
    "chaebol_gold_campaign": {
        "q": ["gold jewellery shop window", "gold rings jewellery", "gold bars vault"],
        "p": ["gold", "jewellery", "ring"],
        "m": ("gold",),
    },
    "chaebol_nationalize": {
        "q": ["Ulsan industrial complex", "POSCO steel plant", "Korean steel mill"],
        "p": ["ulsan", "steel", "posco"],
        "m": ("ulsan", "steel", "posco"),
    },
    "dotcom_tech_pivot": {
        "q": ["data center server room", "server racks data centre", "semiconductor wafer fabrication"],
        "p": ["server", "data center", "wafer"],
        "m": ("server", "data center", "data centre", "wafer"),
    },
    "dotcom_export_austerity": {
        "q": ["Busan port containers", "Korean shipyard", "container ship export"],
        "p": ["busan", "container", "port"],
    },
    "dotcom_bubble_bailout": {
        "q": ["Nasdaq stock market 2000", "stock market crash screen", "stock trading floor 2000"],
        "p": ["nasdaq", "stock", "trading"],
    },
    "dyn_fx_hike": {
        "q": ["Korea Exchange Bank", "currency trading floor", "Yeouido Seoul finance"],
        "p": ["exchange", "currency", "seoul"],
    },
    "dyn_fx_controls": {
        "q": ["bureau de change", "foreign exchange kiosk", "currency exchange counter"],
        "p": ["exchange", "change", "currency"],
        "m": ("exchange", "currency", "change"),
    },
    "dyn_fx_swap": {
        "q": ["Bank of Japan headquarters", "finance ministry building", "central bank building"],
        "p": ["bank", "ministry"],
        "m": ("bank", "ministry"),
    },
    "dyn_chaebol_workout": {
        "q": ["bank officials meeting", "creditor bank meeting", "finance ministry meeting"],
        "p": ["meeting", "creditor"],
        "m": ("meeting", "creditor"),
    },
    "dyn_chaebol_bailout": {
        "q": ["press conference 1998", "Korean government building", "taxpayer protest"],
        "p": ["press", "government", "korea"],
    },
    "dyn_chaebol_liquidation": {
        "q": ["bankruptcy auction", "closed factory 1990s", "empty office building"],
        "p": ["bankrupt", "factory", "closed"],
    },
    "dyn_labor_concede": {
        "q": ["vocational training classroom", "job training workers", "skill training centre"],
        "p": ["training", "vocational", "classroom"],
        "m": ("training", "vocational", "classroom"),
    },
    "dyn_labor_crackdown": {
        "q": ["riot police Seoul 1990s", "Korean police protest", "water cannon protest"],
        "p": ["police", "riot", "seoul"],
    },
    "dyn_labor_tripartite": {
        "q": ["tripartite commission Korea", "labour council Korea", "trade union negotiation"],
        "p": ["tripartite", "labour", "union"],
        "m": ("tripartite", "labour", "union"),
    },
    "dyn_stag_hawk": {
        "q": ["supermarket shelf prices", "grocery store 1990s", "food price inflation"],
        "p": ["supermarket", "grocery", "price"],
        "m": ("supermarket", "grocery", "price"),
    },
    "dyn_stag_dove": {
        "q": ["apartment construction Korea", "construction site crane", "public works construction"],
        "p": ["construction", "crane", "apartment"],
        "m": ("construction", "crane", "apartment", "site"),
    },
    "dyn_stag_supply": {
        "q": ["oil refinery storage tanks", "grain silo", "strategic petroleum reserve"],
        "p": ["refinery", "silo", "oil"],
    },
}

# 关键词兜底：某选项前几组检索式都无合格结果时使用，仍受全局去重约束。
ERA_FALLBACK = {
    1: ["ancient Greece painting", "Athens ancient ruins", "Greek vase painting", "ancient Mediterranean ship"],
    2: ["Venice painting", "Venetian galley", "medieval Italy painting", "Renaissance Venice painting"],
    3: ["German Empire 1914", "World War I photograph", "Imperial Germany army", "Berlin 1914"],
    4: ["Seoul cityscape", "South Korea 1990s", "bank building Korea", "Korean industry"],
}


# ---------------------------------------------------------------------------
# 读取与校验脚本数据
# ---------------------------------------------------------------------------
def load_events() -> tuple[list[dict], dict[str, list[str]], set[str]]:
    """读取四个时代的事件，返回 (事件列表, event_id -> option_ids, 全部 option_ids)。"""
    events: list[dict] = []
    by_event: dict[str, list[str]] = {}
    option_ids: set[str] = set()
    for era in (1, 2, 3, 4):
        path = ERA_DIR / f"era{era}.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        for event in config["historical_events"] + config["dynamic_crisis_pool"]:
            opts = [opt["id"] for opt in event["options"]]
            assert len(opts) == 3, f"{event['id']} 选项数不是 3：{opts}"
            assert event["id"] not in by_event, f"事件 id 重复：{event['id']}"
            for opt in event["options"]:
                assert opt.get("text") and opt.get("description"), f"{opt['id']} 缺文案"
            by_event[event["id"]] = opts
            option_ids.update(opts)
            events.append({"era": era, "id": event["id"], "options": opts})
    assert len(events) == 28, f"事件数应为 28，实际 {len(events)}"
    assert len(option_ids) == 84, f"选项数应为 84，实际 {len(option_ids)}"
    assert set(SPECS) == option_ids, (
        f"检索词与选项不匹配：多 {sorted(set(SPECS) - option_ids)}，"
        f"缺 {sorted(option_ids - set(SPECS))}"
    )
    return events, by_event, option_ids


# ---------------------------------------------------------------------------
# Commons 检索与打分
# ---------------------------------------------------------------------------
def _norm(title: str) -> str:
    return title.removeprefix("File:").strip().lower()


def _blocked(title: str, allow: tuple[str, ...]) -> bool:
    low = _norm(title)
    if any(word in low for word in allow):
        return False
    return any(word in low for word in BLOCKED)


def _throttle() -> None:
    global _last_call
    wait = MIN_INTERVAL - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.monotonic()


def search(session: requests.Session, query: str, era: int) -> list[dict]:
    """``generator=search`` 取 File 命名空间候选，附带 640px 缩略图地址。"""
    params = {
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": 6,
        "gsrlimit": SEARCH_LIMIT,
        "prop": "imageinfo",
        "iiprop": "url|mime|size|extmetadata",
        "iiurlwidth": THUMB_WIDTH,
    }
    payload: dict = {}
    for attempt in range(RETRIES + 2):
        _throttle()
        try:
            resp = session.get(API, params=params, timeout=TIMEOUT)
            if resp.status_code == 429:
                # 匿名额度耗尽：退避更久再试，绝不静默换成劣质兜底图。
                time.sleep(6.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            payload = resp.json()
            break
        except Exception as exc:  # noqa: BLE001 - 网络抖动统一重试
            if attempt == RETRIES + 1:
                print(f"[warn] 检索失败「{query}」：{type(exc).__name__}: {exc}")
                return []
            time.sleep(2.0 * (attempt + 1))
    pages = (payload.get("query") or {}).get("pages") or []
    out: list[dict] = []
    for page in pages:
        info = (page.get("imageinfo") or [{}])[0]
        mime = info.get("mime", "")
        width, height = info.get("width", 0), info.get("height", 0)
        if mime not in ("image/jpeg", "image/png"):
            continue
        if width < 320 or height < 200:
            continue
        url = info.get("thumburl") or info.get("url")
        if not url:
            continue
        categories = (info.get("extmetadata") or {}).get("Categories", {}).get("value", "")
        low_cat = categories.lower()
        # Commons 分类是最可靠的「不是画作」信号：地图、统计图表、教科书插图。
        if any(
            tag in low_cat
            for tag in ("maps", " map", "atlas", "statistic", "textbook", "text-book",
                        "diagram", "logo", "charts", "coats of arms", "seals of")
        ):
            continue
        out.append(
            {
                "title": page["title"],
                "url": url,
                "width": width,
                "height": height,
                "era": era,
            }
        )
    return out


ERA_HINTS = {
    1: ("painting", "oil", "fresco", "greek", "athens", "ancient", "vase", "engraving"),
    2: ("venice", "venetian", "painting", "oil", "galley", "renaissance", "14th"),
    3: ("1914", "1908", "1911", "german", "prussian", "war", "kaiser"),
    4: ("korea", "korean", "seoul", "1997", "1998", "2000"),
}

# 古画/版画优先：前两章要求「名画、雕塑、陶瓶、版画」，照片只在无画作时兜底。
MEDIUM = {
    "painting": 18, "oil": 12, "engraving": 16, "etching": 14, "fresco": 16,
    "lithograph": 14, "watercolour": 12, "watercolor": 12, "woodcut": 12,
    "mosaic": 12, "vase": 12, "frescoes": 16,
}
MEDIUM_WEIGHT = {1: 1.0, 2: 1.0, 3: 0.45, 4: 0.0}


def subject_tokens(spec: dict) -> tuple[str, ...]:
    """主题词：优先用显式 ``m``；否则从检索式去掉通用词后取长度 ≥ 4 的词。"""
    if spec.get("m"):
        return tuple(spec["m"])
    tokens: list[str] = []
    for query in spec["q"]:
        for raw in re.split(r"[^0-9A-Za-z]+", query):
            low = raw.lower()
            if len(low) >= 4 and low not in STOPWORDS and low not in tokens:
                tokens.append(low)
    return tuple(tokens)


def score(cand: dict, spec: dict, query_index: int, strict: bool, tokens: tuple[str, ...]) -> float:
    """取景越接近 16:10、检索式越靠前、主题词命中越多，得分越高。"""
    ratio = cand["width"] / max(cand["height"], 1)
    if strict and ratio < 1.15:
        return -1e9
    low = _norm(cand["title"])
    hits = sum(1 for token in tokens if token in low)
    if tokens and hits == 0:
        return -1e9  # 与检索主题毫无交集：宁缺毋滥
    value = 100.0 - 14.0 * query_index
    if 1.25 <= ratio <= 2.1:
        value += 30
    elif 2.1 < ratio <= 3.0:
        value += 16
    elif 1.05 <= ratio < 1.25:
        value += 6
    elif ratio > 3.6:
        value -= 18
    if cand["width"] >= 1200:
        value += 10
    elif cand["width"] < 560:
        value -= 12
    value += 34 * min(hits, 2)
    value += 16 * sum(1 for token in spec.get("p", ()) if token in low)
    value += 5 * sum(1 for token in ERA_HINTS[cand["era"]] if token in low)
    medium = sum(bonus for word, bonus in MEDIUM.items() if word in low)
    value += min(medium, 24) * MEDIUM_WEIGHT[cand["era"]]
    return value


def candidates(
    session: requests.Session,
    option_id: str,
    spec: dict,
    era: int,
    used: set[str],
    tried: set[str],
    enforce: bool = True,
    per_query: int = 3,
):
    """按检索优先级逐个产出候选（先严格横向，再放宽），供调用方择优落地。"""
    tokens = subject_tokens(spec) if enforce else ()
    for strict in (True, False):
        for index, query in enumerate(spec["q"]):
            key = (option_id, query, strict, enforce)
            if key in tried:
                continue
            tried.add(key)
            ranked = [
                cand
                for cand in search(session, query, era)
                if not _blocked(cand["title"], ())
                and _norm(cand["title"]) not in used
            ]
            ranked.sort(key=lambda c: score(c, spec, index, strict, tokens), reverse=True)
            for cand in ranked[:per_query]:
                if score(cand, spec, index, strict, tokens) > -1e8:
                    yield cand


def fetch_bytes(session: requests.Session, url: str) -> bytes | None:
    for attempt in range(RETRIES):
        try:
            resp = session.get(url, timeout=TIMEOUT)
            resp.raise_for_status()
            data = resp.content
            if data[:2] == b"\xff\xd8" or data[:8] == b"\x89PNG\r\n\x1a\n":
                return data
            print(f"[warn] 非图片响应 {len(data)} B：{url[:90]}")
            return None
        except Exception as exc:  # noqa: BLE001
            if attempt == RETRIES - 1:
                print(f"[warn] 下载失败 {url[:90]}：{type(exc).__name__}")
                return None
            time.sleep(1.2 * (attempt + 1))
    return None


def render(data: bytes, dest: Path) -> None:
    """统一居中裁切 480×300，高质量 JPEG；随即回读校验。"""
    with Image.open(io.BytesIO(data)) as img:
        fitted = ImageOps.fit(
            img.convert("RGB"), TARGET_SIZE, method=Image.Resampling.LANCZOS
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    fitted.save(dest, "JPEG", quality=JPEG_QUALITY, optimize=True)
    with Image.open(dest) as check:
        check.verify()
    with Image.open(dest) as check:
        assert check.size == TARGET_SIZE, f"{dest.name} 尺寸异常 {check.size}"
        assert check.format == "JPEG", f"{dest.name} 不是 JPEG"


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="采集 84 个事件选项的历史配图")
    parser.add_argument("--force", action="store_true", help="忽略本地缓存重新采集")
    parser.add_argument("--only", default="", help="只处理某个时代，如 era1")
    parser.add_argument("--ids", default="", help="只重采指定选项，逗号分隔")
    args = parser.parse_args()

    events, by_event, option_ids = load_events()
    EVENT_OPTIONS = {event["id"]: event["options"] for event in events}
    EVENT_ERA = {event["id"]: event["era"] for event in events}
    wanted = {s.strip() for s in args.ids.split(",") if s.strip()}

    ART_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    only_era = int(args.only.replace("era", "")) if args.only else 0
    used: set[str] = set()
    tried: set[str] = set()
    credits: dict[str, str] = {}
    missing: list[str] = []

    previous: dict[str, str] = {}
    if MANIFEST_PATH.exists():
        try:
            previous = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("credits", {})
        except Exception:  # noqa: BLE001
            previous = {}
    if wanted:
        # 局部重采时，把其他选项已占用的源图全部视为已用，避免跨批次撞图。
        used.update(_norm(title) for title in previous.values() if title)

    for event_id, opts in EVENT_OPTIONS.items():
        era = EVENT_ERA[event_id]
        if only_era and era != only_era:
            continue
        for option_id in opts:
            spec = SPECS[option_id]
            dest = ART_DIR / f"{option_id}.jpg"
            if wanted and option_id not in wanted:
                continue
            if dest.exists() and not args.force:
                try:
                    with Image.open(dest) as img:
                        img.verify()
                    with Image.open(dest) as img:
                        if img.size == TARGET_SIZE and img.format == "JPEG":
                            print(f"[skip] {dest.name} ({dest.stat().st_size} B)")
                            if previous.get(option_id):
                                used.add(_norm(previous[option_id]))
                                credits[option_id] = previous[option_id]
                            continue
                except Exception:  # noqa: BLE001 - 损坏则重采
                    pass

            attempts: list[tuple[dict, bool]] = [(spec, True)]
            attempts += [({"q": [q], "p": spec.get("p", ())}, True) for q in ERA_FALLBACK[era]]
            # 末位兜底：放弃主题词约束，只保证横向可用，绝不留空图。
            attempts.append(({"q": ERA_FALLBACK[era][:2], "p": ()}, False))

            saved = False
            for attempt_spec, enforce in attempts:
                for cand in candidates(session, option_id, attempt_spec, era, used, tried, enforce):
                    data = fetch_bytes(session, cand["url"])
                    if data is None:
                        continue
                    try:
                        render(data, dest)
                    except Exception as exc:  # noqa: BLE001
                        print(f"[warn] {option_id} 图像处理失败：{type(exc).__name__}: {exc}")
                        continue
                    used.add(_norm(cand["title"]))
                    credits[option_id] = cand["title"].removeprefix("File:")
                    print(
                        f"[get ] {dest.name} <- {credits[option_id]} "
                        f"({cand['width']}×{cand['height']}, {dest.stat().st_size} B)"
                    )
                    saved = True
                    break
                if saved:
                    break
            if not saved:
                print(f"[miss] {option_id}：所有检索式均无合格图片")
                missing.append(option_id)
                continue
            time.sleep(0.25)

    # ---- manifest ----
    by_option: dict[str, str] = {}
    for option_id in sorted(option_ids):
        path = ART_DIR / f"{option_id}.jpg"
        if path.exists():
            by_option[option_id] = path.name
    by_event_out: dict[str, str] = {}
    for event_id, opts in by_event.items():
        for option_id in opts:
            if option_id in by_option:
                by_event_out[event_id] = by_option[option_id]
                break

    previous = {k: v for k, v in previous.items() if k in by_option and v}
    merged_credits = dict(previous)
    merged_credits.update({k: v for k, v in credits.items() if v})

    manifest = {
        "by_option": by_option,
        "by_event": by_event_out,
        "credits": dict(sorted(merged_credits.items())),
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    total = sum(p.stat().st_size for p in ART_DIR.glob("*.jpg"))
    print(
        f"[done] by_option={len(by_option)}/84，by_event={len(by_event_out)}/28，"
        f"图片合计 {total / 1024:.1f} KB"
    )
    if missing:
        print(f"[warn] 缺失 {len(missing)} 张：{sorted(missing)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
