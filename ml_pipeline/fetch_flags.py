"""联网下载真实国旗/徽标素材到 frontend/assets/flags/，供 .exe 断网运行。

素材来源（均为公开、可再分发的旗图）：
* Wikimedia Commons ``Special:FilePath``：历史政权旗（威尼斯、奥斯曼、神圣罗马、
  大清黄龙旗、奥匈、古希腊城邦纹章等），优先使用；
* FlagCDN ``flagcdn.com/<iso2>.svg``：现代国家旗，作为兜底与批量来源。

用法：
    python ml_pipeline/fetch_flags.py [--force]

产物：
* ``frontend/assets/flags/<KEY>.svg``（或 ``.png``，个别只有位图的历史旗）；
* ``frontend/assets/flags/manifest.json``：``by_code``（GeoJSON code -> 文件名）与
  ``by_name``（中文显示名 -> 文件名），前端 flags.js 直接查表，禁止运行时联网。

校验：拒绝 HTML/JSON 错误页，SVG 必须含 ``<svg`` 根元素，PNG 必须含文件头；
位图 ≥200 字节。极简三色旗官方 SVG 只有约 180 字节，故对 SVG 只做结构校验。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP_DIR = ROOT / "data" / "maps"
FLAG_DIR = ROOT / "frontend" / "assets" / "flags"
MANIFEST_PATH = FLAG_DIR / "manifest.json"

COMMONS_FILE = "https://commons.wikimedia.org/wiki/Special:FilePath/{name}"
FLAGCDN_SVG = "https://flagcdn.com/{iso2}.svg"
USER_AGENT = "chronicle-ml-sim/1.0 (offline flag sync; python-urllib)"

MIN_RASTER_BYTES = 200
MIN_SVG_BYTES = 120
RETRIES = 3
TIMEOUT = 45

# 全部 20 个剧本核心政体 + 大清（QNG）+ 明朝（1400 底图中国）
CORE_ACTOR_CODES = {
    "ATH", "SPA", "PER", "COR", "THE",
    "VEN", "OTT", "GEN", "HRE", "PAP",
    "DEU", "GBR", "FRA", "RUS", "AUT",
    "KOR", "USA", "JPN", "CHN", "IMF",
}

# key -> {chinese, commons, iso2, aliases}
FLAGS: dict[str, dict] = {}


def _flag(
    key: str,
    chinese: str,
    aliases: tuple[str, ...] = (),
    commons: tuple[str, ...] = (),
    iso2: str = "",
) -> None:
    FLAGS[key] = {
        "chinese": chinese,
        "aliases": aliases,
        "commons": commons,
        "iso2": iso2,
    }


# —— 20 个核心剧本政体 ——
_flag("ATH", "雅典", ("Attica",), ("Owl of Athena.svg",))
_flag("SPA", "斯巴达", ("Laconia",), ("Fictional flag of Sparta.png",))
_flag("PER", "波斯帝国", ("Achaemenid Empire",), ("Standard of Cyrus the Great (Achaemenid Empire).svg",))
_flag("COR", "科林斯", ("Corinthia",), ("Flag of Greece.svg",))
_flag("THE", "底比斯", ("Boeotia",), ("Flag of Greece.svg",))
_flag("VEN", "威尼斯共和国", ("Venice",), ("Flag of Republic of Venice.svg",))
_flag("OTT", "奥斯曼帝国", ("Ottoman Empire",), ("Flag of the Ottoman Empire.svg",))
_flag("GEN", "热那亚共和国", ("Republic of Genoa",), ("Flag of Genoa.svg",))
_flag(
    "HRE",
    "神圣罗马帝国",
    ("Holy Roman Empire",),
    ("Banner of the Holy Roman Emperor without haloes (1400-1806).svg",),
)
_flag(
    "PAP",
    "教皇国",
    ("Papal States",),
    ("Flag of the Papal States (pre 1808).svg", "Flag of the Papal States (1825-1870).svg"),
)
_flag(
    "DEU",
    "德意志帝国",
    ("German Empire",),
    ("Flag of the German Empire.svg",),
    "de",
)
_flag("GBR", "大英帝国", ("United Kingdom of Great Britain and Ireland",), ("Flag of the United Kingdom.svg",), "gb")
_flag("FRA", "法兰西第三共和国", ("France",), ("Flag of France.svg",), "fr")
_flag("RUS", "俄罗斯帝国", ("Russian Empire",), ("Flag of Russia.svg",), "ru")
_flag(
    "AUT",
    "奥匈帝国",
    ("Austro-Hungarian Empire",),
    ("Flag of Austria-Hungary (1869-1918).svg", "Flag of Austria-Hungary.svg"),
)
_flag("KOR", "韩国", ("Korea, Republic of",), ("Flag of South Korea.svg",), "kr")
_flag("USA", "美国", ("United States",), ("Flag of the United States.svg",), "us")
_flag("JPN", "日本", ("Japan", "Empire of Japan"), ("Flag of Japan.svg",), "jp")
_flag("CHN", "中国", ("China",), ("Flag of the People's Republic of China.svg",), "cn")
_flag("IMF", "国际货币基金组织", ("International Monetary Fund",), ("Imf-logo.png",))
_flag("QNG", "大清帝国", ("Qing Empire", "Manchu Empire"), ("Flag of China (1889–1912).svg",))
_flag("MING", "明朝", ("Great Khanate", "Zhou states"), ("Flag of Ming Dynasty.svg",))

# —— 现代国家（ISO 3166-1 alpha-2 作为文件名主干，来自 flagcdn）——
MODERN: list[tuple[str, str, tuple[str, ...]]] = [
    ("CA", "加拿大", ("Canada", "Dominion of Newfoundland")),
    ("MX", "墨西哥", ("Mexico", "Maya city-states", "Mixtec Empire", "Zapotec Empire")),
    ("BR", "巴西", ("Brazil",)),
    ("AR", "阿根廷", ("Argentina",)),
    ("CL", "智利", ("Chile",)),
    ("PE", "秘鲁", ("Peru", "Chimú Empire")),
    ("CO", "哥伦比亚", ("Colombia",)),
    ("VE", "委内瑞拉", ("Venezuela",)),
    ("EC", "厄瓜多尔", ("Ecuador",)),
    ("BO", "玻利维亚", ("Bolivia", "Aymara kingdoms")),
    ("PY", "巴拉圭", ("Paraguay",)),
    ("UY", "乌拉圭", ("Uruguay",)),
    ("CU", "古巴", ("Cuba",)),
    ("DO", "多米尼加", ("Dominican Republic",)),
    ("HT", "海地", ("Haiti",)),
    ("JM", "牙买加", ("Jamaica",)),
    ("TT", "特立尼达", ("Trinidad",)),
    ("BS", "巴哈马", ("Bahamas",)),
    ("BB", "巴巴多斯", ("Barbados",)),
    ("BZ", "伯利兹", ("Belize",)),
    ("GT", "危地马拉", ("Guatemala",)),
    ("HN", "洪都拉斯", ("Honduras",)),
    ("SV", "萨尔瓦多", ("El Salvador",)),
    ("NI", "尼加拉瓜", ("Nicaragua",)),
    ("CR", "哥斯达黎加", ("Costa Rica",)),
    ("PA", "巴拿马", ("Panama",)),
    ("PR", "波多黎各", ("Puerto Rico",)),
    ("GL", "格陵兰", ("Greenland",)),
    ("GB", "英国", ("United Kingdom", "Scotland", "English territory")),
    ("IE", "爱尔兰", ("Ireland",)),
    ("FR", "法国", ("French Guiana", "Corsica",)),
    ("DE", "德国", ("Germany",)),
    ("IT", "意大利", ("Italy", "Kingdom of Italy", "Roman Republic", "Sicily", "Sardinia")),
    ("ES", "西班牙", ("Spain", "Castile", "Aragón", "Navarre", "Granada")),
    ("PT", "葡萄牙", ("Portugal",)),
    ("NL", "荷兰", ("Netherlands",)),
    ("BE", "比利时", ("Belgium",)),
    ("LU", "卢森堡", ("Luxembourg",)),
    ("CH", "瑞士", ("Switzerland",)),
    ("AT", "奥地利", ("Austria",)),
    ("SE", "瑞典", ("Sweden",)),
    ("NO", "挪威", ("Norway",)),
    ("DK", "丹麦", ("Denmark", "Kalmar Union")),
    ("FI", "芬兰", ("Finland", "Grand Duchy of Finland")),
    ("IS", "冰岛", ("Iceland",)),
    ("PL", "波兰", ("Poland", "Poland-Lithuania")),
    ("CZ", "捷克", ("Czech Republic",)),
    ("SK", "斯洛伐克", ("Slovakia",)),
    ("HU", "匈牙利", ("Hungary", "Kingdom of Hungary")),
    ("RO", "罗马尼亚", ("Romania", "Principality of Wallachia")),
    ("BG", "保加利亚", ("Bulgaria",)),
    ("GR", "希腊", ("Greece", "Greek city-states", "Byzantine Empire")),
    ("HR", "克罗地亚", ("Croatia",)),
    ("SI", "斯洛文尼亚", ("Slovenia",)),
    ("RS", "塞尔维亚", ("Serbia",)),
    ("BA", "波斯尼亚和黑塞哥维那", ("Bosnia and Herzegovina", "Bosnia")),
    ("ME", "黑山", ("Montenegro",)),
    ("MK", "马其顿", ("Macedonia",)),
    ("AL", "阿尔巴尼亚", ("Albania",)),
    ("EE", "爱沙尼亚", ("Estonia",)),
    ("LV", "拉脱维亚", ("Latvia",)),
    ("LT", "立陶宛", ("Lithuania",)),
    ("BY", "白俄罗斯", ("Byelarus",)),
    ("UA", "乌克兰", ("Ukraine",)),
    ("MD", "摩尔多瓦", ("Moldova",)),
    ("RU", "俄罗斯", ("Russia", "Novgorod", "Sakhalin (RU)")),
    ("TR", "土耳其", ("Turkey", "Trebizond")),
    ("CY", "塞浦路斯", ("Cyprus",)),
    ("GE", "格鲁吉亚", ("Georgia",)),
    ("AM", "亚美尼亚", ("Armenia",)),
    ("AZ", "阿塞拜疆", ("Azerbaijan",)),
    ("KZ", "哈萨克斯坦", ("Kazakhstan",)),
    ("UZ", "乌兹别克斯坦", ("Uzbekistan",)),
    ("TM", "土库曼斯坦", ("Turkmenistan",)),
    ("TJ", "塔吉克斯坦", ("Tajikistan",)),
    ("KG", "吉尔吉斯斯坦", ("Kyrgyzstan",)),
    ("AF", "阿富汗", ("Afghanistan",)),
    ("PK", "巴基斯坦", ("Pakistan",)),
    ("IN", "印度", ("India", "British Raj", "Sultanate of Delhi", "Magadha", "Chola Empire")),
    ("BD", "孟加拉国", ("Bangladesh",)),
    ("LK", "斯里兰卡", ("Sri Lanka", "Ceylon", "Sinhalese kingdom", "Simhala")),
    ("NP", "尼泊尔", ("Nepal",)),
    ("BT", "不丹", ("Bhutan",)),
    ("MM", "缅甸", ("Burma",)),
    ("TH", "泰国", ("Thailand", "Rattanakosin Kingdom", "Ayutthaya", "Sukhothai")),
    ("VN", "越南", ("Vietnam", "Đại Việt", "Champa", "French Indochina")),
    ("LA", "老挝", ("Laos",)),
    ("KH", "柬埔寨", ("Cambodia", "Khmer Empire")),
    ("MY", "马来西亚", ("Malaysia", "Malaya")),
    ("SG", "新加坡", ("Singapore",)),
    ("ID", "印度尼西亚", ("Indonesia", "Netherlands Indies", "Srivijaya Empire", "Kediri")),
    ("PH", "菲律宾", ("Philippines",)),
    ("BN", "文莱", ("Brunei",)),
    ("KP", "朝鲜", ("Korea, Democratic People's Republic of", "Gojoseon")),
    ("MN", "蒙古", ("Mongolia", "Xiongnu")),
    ("AU", "澳大利亚", ("Australia",)),
    ("NZ", "新西兰", ("New Zealand",)),
    ("PG", "巴布亚新几内亚", ("Papua New Guinea",)),
    ("FJ", "斐济", ("Fiji",)),
    ("EG", "埃及", ("Egypt", "Mamluke Sultanate")),
    ("LY", "利比亚", ("Libya",)),
    ("TN", "突尼斯", ("Tunisia", "Hafsid Caliphate", "Carthaginian Empire")),
    ("DZ", "阿尔及利亚", ("Algeria",)),
    ("MA", "摩洛哥", ("Morocco", "Spanish Morocco")),
    ("EH", "西撒哈拉", ("Western Sahara", "Spanish Sahara", "Rio De Oro")),
    ("SD", "苏丹", ("Sudan", "Anglo-Egyptian Sudan", "Kush")),
    ("ET", "埃塞俄比亚", ("Ethiopia", "Abyssinia")),
    ("ER", "厄立特里亚", ("Eritrea",)),
    ("DJ", "吉布提", ("Djibouti",)),
    ("SO", "索马里", ("Somalia", "Italian Somaliland", "British Somaliland")),
    ("KE", "肯尼亚", ("Kenya", "British East Africa")),
    ("UG", "乌干达", ("Uganda",)),
    ("TZ", "坦桑尼亚", ("Tanzania, United Republic of", "German E. Africa (Tanganyika)")),
    ("RW", "卢旺达", ("Rwanda",)),
    ("BI", "布隆迪", ("Burundi",)),
    ("CD", "扎伊尔", ("Zaire", "Belgian Congo")),
    ("CG", "刚果", ("Congo",)),
    ("CM", "喀麦隆", ("Cameroon", "Kamerun")),
    ("CF", "中非共和国", ("Central African Republic",)),
    ("TD", "乍得", ("Chad",)),
    ("NE", "尼日尔", ("Niger",)),
    ("NG", "尼日利亚", ("Nigeria", "Kanem-Bornu")),
    ("GH", "加纳", ("Ghana", "Gold Coast")),
    ("CI", "科特迪瓦", ("Ivory Coast",)),
    ("SN", "塞内加尔", ("Senegal",)),
    ("ML", "马里", ("Mali",)),
    ("BF", "布基纳法索", ("Burkina Faso",)),
    ("BJ", "贝宁", ("Benin",)),
    ("TG", "多哥", ("Togo", "Togoland")),
    ("GM", "冈比亚", ("Gambia, The",)),
    ("GW", "几内亚比绍", ("Guinea-Bissau", "Portuguese Guinea")),
    ("GN", "几内亚", ("Guinea",)),
    ("SL", "塞拉利昂", ("Sierra Leone",)),
    ("LR", "利比里亚", ("Liberia",)),
    ("MR", "毛里塔尼亚", ("Mauritania",)),
    ("ZA", "南非", ("South Africa",)),
    ("NA", "纳米比亚", ("Namibia", "German South-West Africa")),
    ("BW", "博茨瓦纳", ("Botswana",)),
    ("ZW", "津巴布韦", ("Zimbabwe", "Rhodesia", "Great Zimbabwe")),
    ("ZM", "赞比亚", ("Zambia",)),
    ("MZ", "莫桑比克", ("Mozambique",)),
    ("MW", "马拉维", ("Malawi",)),
    ("MG", "马达加斯加", ("Madagascar", "Madagascar (France)", "Merina Kingdom")),
    ("LS", "莱索托", ("Lesotho",)),
    ("SZ", "斯威士兰", ("Swaziland",)),
    ("AO", "安哥拉", ("Angola",)),
    ("GA", "加蓬", ("Gabon",)),
    ("GQ", "赤道几内亚", ("Equatorial Guinea", "Spanish Guinea")),
    ("SA", "沙特阿拉伯", ("Saudi Arabia", "Arabia (Nejd)")),
    ("AE", "阿拉伯联合酋长国", ("United Arab Emirates",)),
    ("QA", "卡塔尔", ("Qatar",)),
    ("KW", "科威特", ("Kuwait",)),
    ("OM", "阿曼", ("Oman", "Muscat")),
    ("YE", "也门", ("Yemen", "Hadramaut")),
    ("IQ", "伊拉克", ("Iraq",)),
    ("IR", "伊朗", ("Iran", "Persia", "Timurid Empire")),
    ("IL", "以色列", ("Israel",)),
    ("JO", "约旦", ("Jordan",)),
    ("LB", "黎巴嫩", ("Lebanon",)),
    ("SY", "叙利亚", ("Syria",)),
]

for _iso2, _chinese, _aliases in MODERN:
    _flag(_iso2, _chinese, _aliases, (), _iso2.lower())

ACTOR_ORDER = [
    "ATH", "SPA", "PER", "COR", "THE",
    "VEN", "OTT", "GEN", "HRE", "PAP",
    "DEU", "GBR", "FRA", "RUS", "AUT",
    "KOR", "USA", "JPN", "CHN", "IMF",
    "QNG", "MING",
]

ERAS = ("bc400", "1400", "1914", "1994")


def _candidates(spec: dict) -> list[str]:
    urls = [COMMONS_FILE.format(name=urllib.parse.quote(name)) for name in spec["commons"]]
    if spec["iso2"]:
        urls.append(FLAGCDN_SVG.format(iso2=spec["iso2"]))
    return urls


def _sniff(data: bytes) -> str | None:
    """识别真实图片扩展名；HTML 错误页一律判为无效。"""
    head = data[:1024].lstrip().lower()
    if head.startswith(b"<!doctype html") or b"<html" in head or b"<error" in head:
        return None
    if b"<svg" in head:
        return "svg" if len(data) >= MIN_SVG_BYTES else None
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png" if len(data) >= MIN_RASTER_BYTES else None
    return None


def _fetch(url: str) -> bytes:
    last: Exception | None = None
    for attempt in range(RETRIES):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:  # SSL 中断也走重试
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"下载失败 {url}: {last}")


def _existing(key: str) -> Path | None:
    for ext in ("svg", "png"):
        path = FLAG_DIR / f"{key}.{ext}"
        if path.exists() and _sniff(path.read_bytes()):
            return path
    return None


def download_flag(key: str, spec: dict, force: bool = False) -> Path | None:
    if not force:
        cached = _existing(key)
        if cached:
            print(f"[skip] {cached.name} ({cached.stat().st_size} B)")
            return cached
    for url in _candidates(spec):
        try:
            data = _fetch(url)
        except RuntimeError as exc:
            print(f"[warn] {key}: {exc}")
            continue
        ext = _sniff(data)
        if not ext:
            print(f"[warn] {key}: {url} 返回的不是有效图片（{len(data)} B）")
            continue
        dest = FLAG_DIR / f"{key}.{ext}"
        dest.write_bytes(data)
        for other in ("svg", "png"):
            stale = FLAG_DIR / f"{key}.{other}"
            if stale != dest and stale.exists():
                stale.unlink()
        print(f"[get ] {key}.{ext} <- {url} ({len(data)} B)")
        return dest
    return None


def _load_maps() -> list[dict]:
    features: list[dict] = []
    for era in ERAS:
        path = MAP_DIR / f"world_{era}.geojson"
        if not path.exists():
            continue
        collection = json.loads(path.read_text(encoding="utf-8"))
        features.extend(collection["features"])
    return features


def build_manifest(entries: dict[str, str]) -> dict[str, dict[str, str]]:
    name_to_key: dict[str, str] = {}
    for key, spec in FLAGS.items():
        for alias in spec["aliases"]:
            name_to_key.setdefault(alias, key)

    by_code: dict[str, str] = {}
    by_name: dict[str, str] = {}
    for feature in _load_maps():
        props = feature["properties"]
        key = name_to_key.get(props["name"]) or (props["code"] if props["code"] in entries else None)
        filename = entries.get(key or "")
        if not filename:
            continue
        by_code.setdefault(props["code"], filename)
        by_name.setdefault(props["display_name"], filename)

    # 20 个核心政体按 code 强制指向自己的旗，避免被同名别名覆盖
    for key in ACTOR_ORDER:
        if key in entries:
            by_code[key] = entries[key]
            by_name.setdefault(FLAGS[key]["chinese"], entries[key])

    return {"by_code": dict(sorted(by_code.items())), "by_name": dict(sorted(by_name.items()))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="忽略本地缓存重新下载")
    args = parser.parse_args()

    FLAG_DIR.mkdir(parents=True, exist_ok=True)
    entries: dict[str, str] = {}
    failed: list[str] = []

    for key in ACTOR_ORDER + [k for k in FLAGS if k not in ACTOR_ORDER]:
        spec = FLAGS[key]
        path = download_flag(key, spec, force=args.force)
        if path is None:
            failed.append(key)
        else:
            entries[key] = path.name

    missing_core = [code for code in CORE_ACTOR_CODES if code not in entries]
    assert not missing_core, f"核心政体国旗下载失败：{missing_core}"

    manifest = build_manifest(entries)
    for filename in set(manifest["by_code"].values()) | set(manifest["by_name"].values()):
        path = FLAG_DIR / filename
        assert path.exists() and path.stat().st_size > 0, f"manifest 引用了缺失文件：{filename}"
        assert _sniff(path.read_bytes()), f"manifest 引用了非法图片：{filename}"

    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    total_bytes = sum(p.stat().st_size for p in FLAG_DIR.glob("*.*") if p.suffix in (".svg", ".png"))
    print(
        f"[done] {len(entries)}/{len(FLAGS)} 面国旗，{total_bytes / 1024:.1f} KB；"
        f"by_code={len(manifest['by_code'])}，by_name={len(manifest['by_name'])}"
    )
    if failed:
        print(f"[warn] 未取得（非核心）：{failed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
