"""四大历史政体 × 机器学习深度融合系统。

每个剧本绑定一种截然不同的政体中枢、专属计量条、真实 ML 诊断与 3 项每 3 回合冷却的国本级大决议：
- era1_ancient（雅典）：古典城邦直接民主制（普尼克斯公民大会 · Stacking + kNN）
- era2_renaissance（威尼斯）：贵族商业寡头共和制（大议会与十人委员会 · CART + KMeans + GMM）
- era3_imperial（德意志帝国）：二元制君主立宪帝国（皇权御前与总参谋部 · LDA + RBF SVM）
- era4_modern（韩国）：现代总统制与市场民主（青瓦台与财经决策委员会 · GaussianNB + MLP + GMM）
"""

from __future__ import annotations

from typing import Any

METRIC_KEYS = ("economy", "military", "society", "diplomacy")

REGIME_COOLDOWN_TURNS = 3
REGIME_CRISIS_THRESHOLD = 25.0
REGIME_GOLDEN_THRESHOLD = 75.0


def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(value)))


REGIME_SPECS: dict[str, dict[str, Any]] = {
    "era1_ancient": {
        "regime_id": "direct_democracy",
        "regime_name": "古典城邦直接民主制",
        "institution_name": "普尼克斯公民大会",
        "meter_label": "公民大会支持度",
        "initial_meter": 64.0,
        "ml_drivers": ["Stacking 内阁共识", "kNN 史鉴"],
        "rule_summary": "政策效能与公民大会民意共振：顾问分歧可控时获城邦动员红利（正效 +8%）；支持度跌破 25 将触发寡头政变危机（政策效率 ×0.82）。",
        "actions": [
            {
                "id": "athens_assembly_oration",
                "title": "普尼克斯公民演说",
                "ml_tag": "Stacking 共识",
                "benefit": "支持度 +22 · 社会 +6 · 外交 +4 · 2 回合免政体折减",
                "cost": "库银动员拨款：经济 -3.5",
                "effects": {"economy": -3.5, "society": 6.0, "diplomacy": 4.0},
                "meter_delta": 22.0,
                "buff": {"crisis_shield_turns": 2},
                "dispatch_title": "雅典公民大会在普尼克斯山通过慷慨动员令",
            },
            {
                "id": "athens_knn_precedent",
                "title": "援引先贤史鉴（kNN）",
                "ml_tag": "kNN 史鉴",
                "benefit": "2 回合预算 +10 · 经济 +5 · 军备 +4 · 支持度 +10",
                "cost": "激进辩论损耗：社会 -2.5 · 非战邻国关系 -3",
                "effects": {"economy": 5.0, "military": 4.0, "society": -2.5},
                "meter_delta": 10.0,
                "neighbor_rel_delta": -3.0,
                "buff": {"budget_bonus": 10.0, "budget_turns": 2},
                "dispatch_title": "雅典援引马拉松—萨拉米斯先贤判例临时扩充城邦预算",
            },
            {
                "id": "athens_ostracism",
                "title": "陶片放逐主战政敌",
                "ml_tag": "Stacking 稳盘",
                "benefit": "支持度 +16 · 社会 +8 · 非战邻国关系 +6",
                "cost": "军方指挥震荡：军备 -5.5 · 经济 -2",
                "effects": {"economy": -2.0, "military": -5.5, "society": 8.0},
                "meter_delta": 16.0,
                "neighbor_rel_delta": 6.0,
                "dispatch_title": "雅典举行陶片放逐投票，流放激进派以换取公民大会与周边缓和",
            },
        ],
    },
    "era2_renaissance": {
        "regime_id": "mercantile_oligarchy",
        "regime_name": "贵族商业寡头共和制",
        "institution_name": "大议会与十人委员会",
        "meter_label": "大议会商团稳固度",
        "initial_meter": 66.0,
        "ml_drivers": ["CART 决策树", "KMeans 发展流派", "GMM 黑天鹅"],
        "rule_summary": "商团根据 KMeans 发展流派共鸣与 CART 风险评估决定注资或撤资；稳固度跌破 25 将触发十人委员会内讧危机（政策效率 ×0.82）。",
        "actions": [
            {
                "id": "venice_guild_charter",
                "title": "大议会商团特许包税",
                "ml_tag": "CART 商律",
                "benefit": "3 回合预算 +14 · 商业经济 +7 · 稳固度 +14",
                "cost": "平民行会盘剥：社会 -4.5 · 外交 -2",
                "effects": {"economy": 7.0, "society": -4.5, "diplomacy": -2.0},
                "meter_delta": 14.0,
                "buff": {"budget_bonus": 14.0, "budget_turns": 3},
                "dispatch_title": "威尼斯大议会授予金册贵族行会三年海税包办权",
            },
            {
                "id": "venice_council_of_ten",
                "title": "十人委员会紧急密令",
                "ml_tag": "GMM 警戒",
                "benefit": "社会 +9 · 军备 +6 · 稳固度 +12 · 2 回合免政体折减",
                "cost": "秘密审讯反噬：外交 -4 · 经济 -2",
                "effects": {"economy": -2.0, "military": 6.0, "society": 9.0, "diplomacy": -4.0},
                "meter_delta": 12.0,
                "buff": {"crisis_shield_turns": 2},
                "dispatch_title": "威尼斯十人委员会颁布秘密防谍密令，铁腕弹压城邦异议",
            },
            {
                "id": "venice_kmeans_syndicate",
                "title": "同流派银团联保（KMeans）",
                "ml_tag": "KMeans 流派",
                "benefit": "外交 +8 · 经济 +5 · 稳固度 +10 · 同流派邻国关系 +10",
                "cost": "削减常备卫队：军备 -3.5",
                "effects": {"economy": 5.0, "military": -3.5, "diplomacy": 8.0},
                "meter_delta": 10.0,
                "neighbor_rel_delta": 4.0,
                "same_cluster_bonus": 6.0,
                "dispatch_title": "威尼斯牵头同流派邦国签署海事银团联保，重塑商路信用",
            },
        ],
    },
    "era3_imperial": {
        "regime_id": "constitutional_monarchy",
        "regime_name": "二元制君主立宪帝国",
        "institution_name": "皇权御前与总参谋部",
        "meter_label": "皇权与议会平衡度",
        "initial_meter": 62.0,
        "ml_drivers": ["LDA 线性判别轴", "RBF SVM 战力决算"],
        "rule_summary": "LDA 投影度量皇权与帝国议会张力：可凭御批敕令突破预算铁律，但过度倾轧社会或扩军会压低平衡度；跌破 25 将触发宪政大罢工（政策效率 ×0.82）。",
        "actions": [
            {
                "id": "germany_imperial_decree",
                "title": "皇帝御批特别预算敕令",
                "ml_tag": "皇权特批",
                "benefit": "3 回合预算 +18 · 军备 +8 · 工业经济 +5",
                "cost": "绕开帝国议会反噬：平衡度 -10 · 社会 -4.5 · 非战邻国关系 -4",
                "effects": {"economy": 5.0, "military": 8.0, "society": -4.5},
                "meter_delta": -10.0,
                "neighbor_rel_delta": -4.0,
                "buff": {"budget_bonus": 18.0, "budget_turns": 3},
                "dispatch_title": "德皇绕开帝国议会颁布特别军工预算御批敕令，鲁尔与造船厂全力开动",
            },
            {
                "id": "germany_general_staff",
                "title": "总参谋部战时接管（RBF SVM）",
                "ml_tag": "RBF SVM 决算",
                "benefit": "3 回合 RBF SVM 胜率 +6% 与前线 +5%；战时立刻强推前线 +8% · 士气 +10（平时军备 +9）",
                "cost": "军事官僚压迫：平衡度 -6 · 外交 -4.5 · 社会 -3",
                "effects": {"society": -3.0, "diplomacy": -4.5},
                "peace_bonus": {"military": 9.0},
                "war_boost": {"frontline": 8.0, "morale": 10.0},
                "meter_delta": -6.0,
                "buff": {"general_staff_turns": 3},
                "dispatch_title": "德意志帝国总参谋部接管前线与铁路调度，全面强化战局决算能力",
            },
            {
                "id": "germany_social_insurance",
                "title": "帝国社会保障法案（LDA 纠偏）",
                "ml_tag": "LDA 平衡",
                "benefit": "平衡度 +24 · 社会稳定 +10 · 外交空间 +5",
                "cost": "财政与军费让步：工业经济 -4.5 · 军备 -2",
                "effects": {"economy": -4.5, "military": -2.0, "society": 10.0, "diplomacy": 5.0},
                "meter_delta": 24.0,
                "dispatch_title": "帝国首相向议会推出劳工与社保一揽子妥协法案，弥合国内阶层裂痕",
            },
        ],
    },
    "era4_modern": {
        "regime_id": "presidential_market",
        "regime_name": "现代总统制与市场民主",
        "institution_name": "青瓦台与财经决策委员会",
        "meter_label": "总统民调与市场信心",
        "initial_meter": 58.0,
        "ml_drivers": ["GaussianNB 危机后验", "MLP 神经大臣", "GMM 黑天鹅"],
        "rule_summary": "GaussianNB 后验危机率与 GMM 异常度实时撼动资本市场预期：市场恐慌持续侵蚀总统民调；信心跌破 25 将触发国会弹劾与外资挤兑危机（政策效率 ×0.82）。",
        "actions": [
            {
                "id": "korea_emergency_fx_order",
                "title": "总统紧急财经稳汇令",
                "ml_tag": "GMM 护盾",
                "benefit": "外汇安全 +10 · 宏观景气 +6 · 民调信心 +12 · 2 回合黑天鹅惩罚减半",
                "cost": "强行紧缩阵痛：就业物价 -4 · 国际信用 -2",
                "effects": {"economy": 6.0, "military": 10.0, "society": -4.0, "diplomacy": -2.0},
                "meter_delta": 12.0,
                "buff": {"gmm_shield_turns": 2},
                "dispatch_title": "青瓦台签署总统紧急财经稳汇令，动用央行平准基金稳住外汇生命线",
            },
            {
                "id": "korea_chaebol_hearing",
                "title": "国会财阀重组听证（MLP）",
                "ml_tag": "MLP 非线性",
                "benefit": "民调信心 +20 · 就业物价 +9 · 国际信用 +8 · 2 回合预算 +10",
                "cost": "财阀投资短期观望：宏观景气 -4.5",
                "effects": {"economy": -4.5, "society": 9.0, "diplomacy": 8.0},
                "meter_delta": 20.0,
                "buff": {"budget_bonus": 10.0, "budget_turns": 2},
                "dispatch_title": "韩国国会召开财阀透明化与债务重组听证会，大幅提振民众与制度信用",
            },
            {
                "id": "korea_imf_roadshow",
                "title": "主权信用路演与预期管理",
                "ml_tag": "GaussianNB 稳预期",
                "benefit": "国际信用 +10 · 外汇安全 +6 · 民调信心 +14 · 非战外方关系 +7",
                "cost": "开放让利代价：就业物价 -3.5 · 宏观景气 -2",
                "effects": {"economy": -2.0, "military": 6.0, "society": -3.5, "diplomacy": 10.0},
                "meter_delta": 14.0,
                "neighbor_rel_delta": 7.0,
                "dispatch_title": "韩国财政团队赴纽约与东京展开主权信用路演，成功引导外部预期回暖",
            },
        ],
    },
}


def get_regime_summary(era_id: str) -> dict[str, Any]:
    spec = REGIME_SPECS.get(era_id) or REGIME_SPECS["era1_ancient"]
    return {
        "regime_id": spec["regime_id"],
        "regime_name": spec["regime_name"],
        "institution_name": spec["institution_name"],
        "meter_label": spec["meter_label"],
        "ml_drivers": list(spec["ml_drivers"]),
        "rule_summary": spec["rule_summary"],
        "action_titles": [a["title"] for a in spec["actions"]],
    }


def _active_buffs_list(regime: dict[str, Any]) -> list[dict[str, Any]]:
    buffs: list[dict[str, Any]] = []
    if int(regime.get("budget_turns", 0)) > 0 and float(regime.get("budget_bonus", 0.0)) > 0:
        buffs.append({
            "id": "budget_bonus",
            "label": f"预算扩容 +{regime['budget_bonus']:.0f}",
            "turns_left": int(regime["budget_turns"]),
            "tone": "ok",
        })
    if int(regime.get("general_staff_turns", 0)) > 0:
        buffs.append({
            "id": "general_staff",
            "label": "总参谋部统帅（SVM +6% · 前线 +5%）",
            "turns_left": int(regime["general_staff_turns"]),
            "tone": "accent",
        })
    if int(regime.get("gmm_shield_turns", 0)) > 0:
        buffs.append({
            "id": "gmm_shield",
            "label": "金融黑天鹅护盾（GMM 惩罚减半）",
            "turns_left": int(regime["gmm_shield_turns"]),
            "tone": "ok",
        })
    if int(regime.get("crisis_shield_turns", 0)) > 0:
        buffs.append({
            "id": "crisis_shield",
            "label": "政体动员令（豁免危机折减）",
            "turns_left": int(regime["crisis_shield_turns"]),
            "tone": "ok",
        })
    return buffs


def _ml_diagnostics(
    era_id: str,
    meter: float,
    prediction: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
    lda_scalar: float | None = None,
    cluster_match_count: int = 0,
) -> tuple[str, list[dict[str, Any]]]:
    pred = prediction or {}
    cabinet = pred.get("cabinet_predictions") or {}
    stacking = float((pred.get("stacking_consensus") or {}).get("war_risk", 0.35))
    bayes_p = float(pred.get("bayes_crisis_prob", 0.30))
    anom = bool(pred.get("is_anomaly", False))
    lda_val = float(lda_scalar) if isinstance(lda_scalar, (int, float)) else None

    readings: list[dict[str, Any]] = []
    if era_id == "era1_ancient":
        supporters = sum(
            1 for v in cabinet.values() if float((v or {}).get("war_risk", 0.5)) < 0.50
        )
        readings.append({"label": "顾问稳健席位", "value": f"{supporters} / {max(len(cabinet), 4)} 席", "tone": "ok" if supporters >= 3 else "warn"})
        readings.append({"label": "Stacking 战争共识", "value": f"{stacking * 100:.1f}%", "tone": "danger" if stacking >= 0.55 else "ok"})
        readings.append({"label": "公民大会效率", "value": "×1.08" if meter >= REGIME_GOLDEN_THRESHOLD else ("×0.82 危机" if meter < REGIME_CRISIS_THRESHOLD else "×1.00"), "tone": "danger" if meter < REGIME_CRISIS_THRESHOLD else "accent"})
        diag = (
            f"普尼克斯公民大会实投：{supporters}/4 位算法顾问倾向稳健治理，Stacking 战争压力 {stacking * 100:.1f}%。"
            + (" 公民大会高涨，全城邦正享 +8% 施政红利！" if meter >= REGIME_GOLDEN_THRESHOLD else (" 警告：支持度跌破 25，寡头政变阴云导致政策执行折减至 82%！" if meter < REGIME_CRISIS_THRESHOLD else " 建议保持共识可控或用演说/放逐稳固民意。"))
        )
        return diag, readings

    if era_id == "era2_renaissance":
        readings.append({"label": "KMeans 同流派盟友", "value": f"{cluster_match_count} 国", "tone": "ok" if cluster_match_count >= 1 else "warn"})
        readings.append({"label": "GMM 市场流形", "value": "异常警戒" if anom else "稳健流形", "tone": "danger" if anom else "ok"})
        readings.append({"label": "商团执行效率", "value": "×1.08" if meter >= REGIME_GOLDEN_THRESHOLD else ("×0.82 内讧" if meter < REGIME_CRISIS_THRESHOLD else "×1.00"), "tone": "danger" if meter < REGIME_CRISIS_THRESHOLD else "accent"})
        diag = (
            f"大议会依据 KMeans 流派测得 {cluster_match_count} 个同轨强国，GMM 监测目前处于{'异常波动区' if anom else '商道稳健流形'}。"
            + (" 商团信心充沛，贸易税收稳步反哺。" if meter >= 55 else (" 十人委员会与行会分裂：稳固度 < 25，政策效能折减至 82%！" if meter < REGIME_CRISIS_THRESHOLD else " 可通过特许包税或银团联保重聚贵族商团。"))
        )
        return diag, readings

    if era_id == "era3_imperial":
        soc = float((metrics or {}).get("society", 55.0))
        lda_text = f"{lda_val:+.2f}" if lda_val is not None else "待测"
        readings.append({"label": "LDA 判别轴偏移", "value": lda_text, "tone": "warn" if abs(lda_val or 0.0) > 1.2 else "ok"})
        readings.append({"label": "国内社会承压", "value": f"{soc:.0f} / 100", "tone": "danger" if soc < 38 else "ok"})
        readings.append({"label": "宪政运行状态", "value": "×1.08" if meter >= REGIME_GOLDEN_THRESHOLD else ("×0.82 罢工" if meter < REGIME_CRISIS_THRESHOLD else "×1.00"), "tone": "danger" if meter < REGIME_CRISIS_THRESHOLD else "accent"})
        diag = (
            f"LDA 线形判别投影 {lda_text} 刻画帝国威权与议会博弈。皇帝敕令虽可突破军费上限，"
            + ("但平衡度已跌破 25，帝国议会发起宪政罢工（政策效能 ×0.82）！请尽快推出社保法案纠偏。" if meter < REGIME_CRISIS_THRESHOLD else "需防范社会稳定过低引爆议会宪政反弹。")
        )
        return diag, readings

    # era4_modern
    mlp_risk = float((cabinet.get("neural_minister") or {}).get("war_risk", 0.35))
    readings.append({"label": "GaussianNB 危机后验", "value": f"{bayes_p * 100:.1f}%", "tone": "danger" if bayes_p >= 0.55 else ("warn" if bayes_p >= 0.35 else "ok")})
    readings.append({"label": "MLP 神经大臣风险", "value": f"{mlp_risk * 100:.1f}%", "tone": "warn" if mlp_risk >= 0.5 else "ok"})
    readings.append({"label": "GMM 资本流形", "value": "黑天鹅异常" if anom else "正常", "tone": "danger" if anom else "ok"})
    diag = (
        f"财经委员会测得 GaussianNB 危机后验 {bayes_p * 100:.1f}%、MLP 神经风险 {mlp_risk * 100:.1f}%。"
        + (" 市场信心跌破 25 引发外资挤兑与弹劾风潮，政策执行折减至 82%！" if meter < REGIME_CRISIS_THRESHOLD else " 可通过稳汇令、财阀听证会或主权路演主动锚定金融市场预期。")
    )
    return diag, readings


# 公开名称：引擎等外部调用方不应依赖下划线私有符号。
ml_diagnostics = _ml_diagnostics


def init_regime_state(
    era_id: str,
    prediction: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
    lda_scalar: float | None = None,
    cluster_match_count: int = 0,
) -> dict[str, Any]:
    spec = REGIME_SPECS.get(era_id) or REGIME_SPECS["era1_ancient"]
    meter = float(spec["initial_meter"])
    diag, readings = _ml_diagnostics(era_id, meter, prediction, metrics, lda_scalar, cluster_match_count)
    return {
        "era_id": era_id,
        "regime_id": spec["regime_id"],
        "regime_name": spec["regime_name"],
        "institution_name": spec["institution_name"],
        "meter_label": spec["meter_label"],
        "meter_value": meter,
        "crisis_threshold": REGIME_CRISIS_THRESHOLD,
        "in_crisis": meter < REGIME_CRISIS_THRESHOLD,
        "cooldown_remaining": 0,
        "cooldown_total": REGIME_COOLDOWN_TURNS,
        "ml_drivers": list(spec["ml_drivers"]),
        "rule_summary": spec["rule_summary"],
        "ml_diagnosis": diag,
        "ml_readings": readings,
        "budget_bonus": 0.0,
        "budget_turns": 0,
        "general_staff_turns": 0,
        "gmm_shield_turns": 0,
        "crisis_shield_turns": 0,
        "last_decree_note": "",
        "active_buffs": [],
        "actions": [
            {
                "id": a["id"],
                "title": a["title"],
                "ml_tag": a["ml_tag"],
                "benefit": a["benefit"],
                "cost": a["cost"],
                "available": True,
                "reason": None,
            }
            for a in spec["actions"]
        ],
    }


def refresh_regime_view(regime: dict[str, Any]) -> dict[str, Any]:
    era_id = str(regime.get("era_id", "era1_ancient"))
    spec = REGIME_SPECS.get(era_id) or REGIME_SPECS["era1_ancient"]
    cd = max(0, int(regime.get("cooldown_remaining", 0)))
    meter = float(regime.get("meter_value", spec["initial_meter"]))
    in_crisis = meter < REGIME_CRISIS_THRESHOLD and int(regime.get("crisis_shield_turns", 0)) <= 0
    regime["in_crisis"] = in_crisis
    regime["active_buffs"] = _active_buffs_list(regime)
    regime["actions"] = [
        {
            "id": a["id"],
            "title": a["title"],
            "ml_tag": a["ml_tag"],
            "benefit": a["benefit"],
            "cost": a["cost"],
            "available": cd == 0,
            "reason": f"政体决议冷却中，还需等待 {cd} 个回合" if cd > 0 else None,
        }
        for a in spec["actions"]
    ]
    return regime


def regime_macro_multiplier(regime: dict[str, Any]) -> float:
    """正常 1.0；黄金支持度 >=75 时正效 +8%（1.08）；危机 <25 且无豁免时效率 0.82。"""
    if not regime:
        return 1.0
    meter = float(regime.get("meter_value", 60.0))
    if meter < REGIME_CRISIS_THRESHOLD and int(regime.get("crisis_shield_turns", 0)) <= 0:
        return 0.82
    if meter >= REGIME_GOLDEN_THRESHOLD:
        return 1.08
    return 1.0


def tick_regime_turn(
    regime: dict[str, Any],
    *,
    prediction: dict[str, Any],
    metrics: dict[str, float],
    lda_scalar: float | None = None,
    cluster_match_count: int = 0,
    summary: list[str] | None = None,
) -> None:
    """推进 1 回合：先递减冷却与 buff，再依据真实 ML 推理更新政体计量条与诊断。"""
    if not regime:
        return
    era_id = str(regime.get("era_id", "era1_ancient"))
    regime["cooldown_remaining"] = max(0, int(regime.get("cooldown_remaining", 0)) - 1)
    for key in ("budget_turns", "general_staff_turns", "gmm_shield_turns", "crisis_shield_turns"):
        regime[key] = max(0, int(regime.get(key, 0)) - 1)
    if int(regime.get("budget_turns", 0)) == 0:
        regime["budget_bonus"] = 0.0

    stacking = float((prediction.get("stacking_consensus") or {}).get("war_risk", 0.35))
    bayes_p = float(prediction.get("bayes_crisis_prob", 0.30))
    anom = bool(prediction.get("is_anomaly", False))
    soc = float(metrics.get("society", 50.0))
    econ = float(metrics.get("economy", 50.0))

    delta = 0.0
    if era_id == "era1_ancient":
        cabinet = prediction.get("cabinet_predictions") or {}
        doves = sum(1 for v in cabinet.values() if float((v or {}).get("war_risk", 0.5)) < 0.50)
        if stacking < 0.62 or (doves >= 2 and soc >= 46.0):
            delta = 2.0
        elif stacking >= 0.82 or doves == 0 or soc < 30.0:
            delta = -4.5
        else:
            delta = -1.5
    elif era_id == "era2_renaissance":
        if not anom and (cluster_match_count >= 1 or econ >= 42.0):
            delta = 2.5
            if cluster_match_count >= 1:
                metrics["economy"] = round(_clamp(float(metrics.get("economy", 0.0)) + 0.6), 2)
        elif anom or econ < 28.0:
            delta = -4.5
        else:
            delta = -1.0
    elif era_id == "era3_imperial":
        if soc >= 42.0 and stacking < 0.58:
            delta = 2.5
        elif soc < 30.0 or stacking >= 0.68:
            delta = -5.0
        else:
            delta = -1.5
    else:  # era4_modern
        if not anom and bayes_p < 0.58 and soc >= 38.0:
            delta = 2.5
        elif anom or bayes_p >= 0.68 or soc < 28.0:
            delta = -5.0
        else:
            delta = -1.5

    meter = round(_clamp(float(regime.get("meter_value", 60.0)) + delta), 1)
    regime["meter_value"] = meter

    if meter < REGIME_CRISIS_THRESHOLD and int(regime.get("crisis_shield_turns", 0)) <= 0:
        if era_id == "era1_ancient":
            metrics["society"] = round(_clamp(float(metrics.get("society", 0.0)) - 1.2), 2)
            note = "【政体危机】公民大会支持度跌破 25，寡头密谋扰动城邦（社会 -1.2，政策效能 82%）！"
        elif era_id == "era2_renaissance":
            metrics["economy"] = round(_clamp(float(metrics.get("economy", 0.0)) - 1.2), 2)
            note = "【政体危机】大议会商团抽资内讧（经济 -1.2，政策效能 82%）！"
        elif era_id == "era3_imperial":
            metrics["society"] = round(_clamp(float(metrics.get("society", 0.0)) - 1.2), 2)
            note = "【政体危机】帝国议会宪政对抗引爆大罢工（社会 -1.2，政策效能 82%）！"
        else:
            metrics["diplomacy"] = round(_clamp(float(metrics.get("diplomacy", 0.0)) - 1.2), 2)
            note = "【政体危机】市场恐慌与弹劾风潮冲击国际信誉（外交 -1.2，政策效能 82%）！"
        if summary is not None:
            summary.append(note)

    diag, readings = _ml_diagnostics(era_id, meter, prediction, metrics, lda_scalar, cluster_match_count)
    regime["ml_diagnosis"] = diag
    regime["ml_readings"] = readings
    refresh_regime_view(regime)


def find_regime_action(era_id: str, action_id: str) -> dict[str, Any] | None:
    spec = REGIME_SPECS.get(era_id)
    if not spec:
        return None
    return next((a for a in spec["actions"] if a["id"] == action_id), None)
