"""模型推理网关：真实 sklearn bundle 优先，未训练时代提供可标记的降级模式。

真实路径（``models/<era_id>/bundle.joblib`` 或 ``bundle_v2.joblib`` 存在且通过契约
校验）下所有公开方法一律调用对应 sklearn 模型，禁止用启发式结果替代。降级路径仅在
bundle 缺失或损坏时启用，并在 :meth:`metadata` / 每个响应中明确标记 ``fallback_mode``
与 ``model_status``。

灰度切换（Stage 4 v2）：

* 默认 ``model_bundle = "v1"`` —— 与历史行为 100% 一致，加载 ``bundle.joblib``；
* 配置 ``model_bundle = "v2"`` 或环境变量 ``CHRONICLE_MODEL_BUNDLE=v2`` 时优先加载
  ``bundle_v2.joblib``（含 4 个玩法特征：stability / reputation / technology /
  manpower_ratio）；v2 缺失或损坏时**自动安全回退** v1，绝不抛错崩溃；
* ``metadata()`` 返回实际生效的 ``model_bundle`` 与 ``feature_schema_version``。

v3（M1 战力重训）：配置 ``model_bundle = "v3"`` 或 ``CHRONICLE_MODEL_BUNDLE=v3`` 时
优先加载 ``bundle_v3.joblib``。该 bundle 只替换 ``war_outcome_model``：era3 用
``rbf_svm_calibrated``（12 维省份聚合特征 + 兰彻斯特混合），其余时代无权威战争胜负
标签，方法为 ``lanchester_prior``；六维 NCP 权重由 ``metrics.json: ncp_weights`` 提供。
v3 缺失或损坏时沿 ``v3 → v2 → v1`` 安全回退。
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from .paths import get_resource_path

CABINET_KEYS = ("linear_minister", "tree_minister", "svm_minister", "neural_minister")
METRIC_KEYS = ("economy", "military", "society", "diplomacy")
CRISIS_TOKENS = ("危机", "崩溃", "大战", "war", "crisis", "崩")

#: v2 追加特征的中性缺省值（训练期中位数），调用方只传 v1 特征字典时自动补齐
V2_EXTRA_FEATURE_DEFAULTS = {
    "stability": 0.0,
    "reputation": 50.0,
    "technology": 50.0,
    "manpower_ratio": 0.5,
}
V2_EXTRA_FEATURES = tuple(V2_EXTRA_FEATURE_DEFAULTS)
MODEL_BUNDLE_ENV = "CHRONICLE_MODEL_BUNDLE"
BUNDLE_FAMILIES = ("v1", "v2", "v3")

REQUIRED_BUNDLE_KEYS = (
    "era_id",
    "feature_names",
    "scaler",
    "cabinet_models",
    "stacking_model",
    "macro_regressor",
    "war_risk_model",
    "war_outcome_model",
    "event_bayes_model",
    "cart_model",
    "lda_model",
    "kmeans_model",
    "cluster_labels",
    "gmm_model",
    "gmm_threshold",
    "knn_model",
    "knn_reference",
    "feature_importances",
)


def resolve_model_bundle_choice(config: dict[str, Any] | None = None) -> str:
    """解析灰度开关：环境变量优先于 era_config 的 ``model_bundle``，缺省 v1。"""
    env_value = str(os.environ.get(MODEL_BUNDLE_ENV, "") or "").strip().lower()
    configured = str((config or {}).get("model_bundle", "v1") or "v1").strip().lower()
    choice = env_value or configured
    if choice in ("v3", "3"):
        return "v3"
    if choice in ("v2", "2"):
        return "v2"
    return "v1"


def default_feature_value(name: str) -> float:
    """v2 追加特征的中性缺省值；其余特征延续历史 0.0 缺省。"""
    return float(V2_EXTRA_FEATURE_DEFAULTS.get(name, 0.0))
def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def risk_label(risk: float) -> str:
    if risk < 0.25:
        return "稳健"
    if risk < 0.45:
        return "警惕"
    if risk < 0.65:
        return "危机"
    return "战云密布"


def _is_pipeline(model: Any) -> bool:
    return hasattr(model, "named_steps")


def _tree_of(model: Any) -> Any:
    if hasattr(model, "tree_"):
        return model
    if _is_pipeline(model):
        for step in model.named_steps.values():
            if hasattr(step, "tree_"):
                return step
    return None


class ModelGateway:
    """按 ``era_config`` 生成特征，并把调用分发到真实 bundle 或降级实现。"""

    def __init__(
        self,
        era_id: str,
        era_config: dict[str, Any] | None = None,
        models_root: str | Path | None = None,
    ) -> None:
        self.era_id = era_id
        self.config: dict[str, Any] = era_config or {}
        self.models_root = (
            Path(models_root) if models_root is not None else get_resource_path("models")
        )
        self.feature_labels: dict[str, str] = {
            str(k): str(v) for k, v in (self.config.get("feature_labels") or {}).items()
        }
        self.slider_defs: dict[str, dict[str, Any]] = {
            str(sd["key"]): sd for sd in self.config.get("sliders", [])
        }
        self.feature_names: list[str] = [
            str(name) for name in self.config.get("feature_names", [])
        ]
        self.bundle: dict[str, Any] | None = None
        self.metrics: dict[str, Any] | None = None
        self.fallback_mode = True
        self.model_status = "untrained"
        self.load_error: str | None = None
        self.requested_bundle = resolve_model_bundle_choice(self.config)
        self.bundle_family = "v1"
        self.feature_schema_version = 1
        self.bundle_selection_note: str | None = None
        self.v1_bundle_path = self._resolve_artifact(era_id, "bundle.joblib")
        self.v2_bundle_path = self._resolve_artifact(era_id, "bundle_v2.joblib")
        self.v3_bundle_path = self._resolve_artifact(era_id, "bundle_v3.joblib")
        self.bundle_path = self._select_bundle_path()
        self.metrics_path = self._resolve_artifact(era_id, "metrics.json")
        self._fallback_reference_cache: list[dict[str, Any]] | None = None
        # 静态 kNN 参考切片的 LDA 投影在加载期预计算，避免每次 X-Ray 重建矩阵。
        self._xray_projection_cache: dict[str, list[list[float]]] | None = None
        self._load()

    def _select_bundle_path(self) -> Path:
        """按灰度开关选择实际加载路径；请求的家族缺失时安全回退 v1。"""
        if self.requested_bundle == "v3":
            if self.v3_bundle_path.exists():
                return self.v3_bundle_path
            self.bundle_selection_note = (
                "请求 v3，但 bundle_v3.joblib 缺失；已安全回退下一可用家族"
            )
            if self.v2_bundle_path.exists():
                return self.v2_bundle_path
            return self.v1_bundle_path
        if self.requested_bundle != "v2":
            return self.v1_bundle_path
        if self.v2_bundle_path.exists():
            return self.v2_bundle_path
        self.bundle_selection_note = (
            "请求 v2，但 bundle_v2.joblib 缺失；已安全回退 bundle.joblib（v1）"
        )
        return self.v1_bundle_path

    @property
    def model_bundle(self) -> str:
        """实际生效的 bundle 家族：``"v1"`` / ``"v2"`` / ``"v3"``。"""
        return self.bundle_family

    @property
    def v2_extra_feature_names(self) -> list[str]:
        """当前生效 bundle 中实际使用的 v2 追加特征（v1 为空列表）。"""
        return [name for name in V2_EXTRA_FEATURES if name in self.feature_names]

    def _resolve_artifact(self, era_id: str, filename: str) -> Path:
        short_dir = era_id.split("_", 1)[0]
        candidates = [
            self.models_root / short_dir / filename,
            self.models_root / era_id / filename,
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return candidates[0]

    # ------------------------------------------------------------------ loading
    def _fallback_chain(self) -> list[Path]:
        """按请求家族返回**单调**降级链：v3→(v3,v2,v1)、v2→(v2,v1)、v1→(v1,)。

        请求 v1/v2 时即使高层 bundle 存在也绝不向上升级；只有显式请求 v3 才允许
        ``bundle_v3.joblib``。路径按存在性过滤并去重，保持链序不变。
        """
        chains: dict[str, tuple[Path, ...]] = {
            "v3": (self.v3_bundle_path, self.v2_bundle_path, self.v1_bundle_path),
            "v2": (self.v2_bundle_path, self.v1_bundle_path),
            "v1": (self.v1_bundle_path,),
        }
        chain = chains.get(self.requested_bundle, chains["v1"])
        attempts: list[Path] = []
        for candidate in chain:
            if candidate.exists() and candidate not in attempts:
                attempts.append(candidate)
        return attempts

    def _load(self) -> None:
        """加载并校验 bundle；严格单调降级，保持应用可启动且不越级升级。"""
        attempts = self._fallback_chain()
        if not attempts:
            self.fallback_mode = True
            self.model_status = "untrained"
            return

        errors: list[str] = []
        for attempt in attempts:
            try:
                import joblib

                bundle = joblib.load(attempt)
                if not isinstance(bundle, dict):
                    raise TypeError("bundle 根对象必须是 dict")
                missing = [key for key in REQUIRED_BUNDLE_KEYS if key not in bundle]
                if missing:
                    raise KeyError(f"bundle 缺少契约键：{', '.join(missing)}")
                declared = str(bundle.get("model_bundle", "v1")).lower()
                family = declared if declared in BUNDLE_FAMILIES else "v1"
                schema = int(
                    bundle.get("feature_schema_version", 3 if family == "v3" else 2 if family == "v2" else 1)
                )
                self.bundle = bundle
                self.bundle_family = family
                self.feature_schema_version = schema
                self.bundle_path = attempt
                loaded_names = [str(name) for name in bundle.get("feature_names") or []]
                if loaded_names:
                    self.feature_names = loaded_names
                if self.metrics_path.exists():
                    self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
                self.fallback_mode = False
                self.model_status = "trained"
                self._xray_projection_cache = self._build_xray_projection_cache()
                if errors:
                    self.bundle_selection_note = "；".join(errors)
                self.load_error = None
                return
            except Exception as exc:  # 损坏 bundle：保留应用可启动，但状态必须诚实
                errors.append(f"{attempt.name}: {type(exc).__name__}: {exc}")

        self.bundle = None
        self.metrics = None
        self._xray_projection_cache = None
        self.bundle_family = "v1"
        self.feature_schema_version = 1
        self.bundle_path = self.v1_bundle_path
        self.fallback_mode = True
        self.model_status = "invalid_bundle"
        self.load_error = "；".join(errors)

    @property
    def gmm_cutoff(self) -> float:
        """真实 bundle 的 GMM 校准阈值；降级路径固定 -2.0。"""
        if self.bundle is not None and "gmm_threshold" in self.bundle:
            return float(self.bundle["gmm_threshold"])
        return -2.0

    @property
    def risk_semantics(self) -> str:
        """本时代的 ``war_risk`` 语义：``war_onset``（era3）或 ``crisis``。"""
        configured = str(self.config.get("risk_semantics") or "").strip()
        if configured in ("war_onset", "crisis"):
            return configured
        return "war_onset" if self.era_id == "era3_imperial" else "crisis"

    @property
    def war_outcome_trusted(self) -> bool:
        """战争胜负模型是否可信：权威标签 + 测试样本量 + 测试 ROC-AUC。

        bundle 显式给出 ``war_outcome_trusted`` 时以 bundle 为准；否则读取
        ``metrics.json``（权威标签在 ``war_outcome_model_v3.label_semantics``，
        样本量与 ROC-AUC 在 ``models.war_outcome_model.metrics.test``）。
        指标缺失或不是真实战争标签时一律 False（宁可退回先验）。
        """
        bundle = self.bundle or {}
        explicit = bundle.get("war_outcome_trusted")
        if explicit is not None:
            return bool(explicit)
        metrics = self.metrics or {}
        models = metrics.get("models") or {}
        node = models.get("war_outcome_model") or {}
        label_semantics = (
            (metrics.get("war_outcome_model_v3") or {}).get("label_semantics")
            or node.get("label_semantics")
            or {}
        )
        if not bool(label_semantics.get("authentic_war_label")):
            return False
        test = (node.get("metrics") or {}).get("test") or {}
        n = test.get("n")
        auc = test.get("roc_auc")
        if n is None or auc is None:
            return False
        return int(n) >= 30 and float(auc) >= 0.55

    @property
    def macro_reliability(self) -> dict[str, bool]:
        """逐指标宏回归可信度：测试集 R² > 0 才允许使用模型增量。

        无 ``metrics.json``（合成/自训练 bundle）时没有不可信证据，视为可用；
        有审计指标但缺失某指标 R² 时按不可信处理。
        """
        metrics = self.metrics or {}
        node = ((metrics.get("models") or {}).get("macro_regressor") or {}).get(
            "metrics"
        ) or {}
        if not metrics or not node:
            # 无 metrics.json（合成/自训练 bundle）时没有“不可信”证据，不能反向禁用模型；
            # 训练产物缺失审计指标时由调用方显式覆盖。
            return {metric: True for metric in METRIC_KEYS}
        test_node = node.get("test") if isinstance(node.get("test"), dict) else {}
        reliability: dict[str, bool] = {}
        for metric in METRIC_KEYS:
            entry = test_node.get(metric) if metric in test_node else node.get(metric)
            r2: Any = None
            if isinstance(entry, dict):
                split = entry.get("test")
                r2 = split.get("r2") if isinstance(split, dict) else entry.get("r2")
            if r2 is None:
                reliability[metric] = False
            else:
                try:
                    reliability[metric] = bool(float(r2) > 0.0)
                except (TypeError, ValueError):
                    reliability[metric] = False
        return reliability

    def metadata(self) -> dict[str, Any]:
        references = list((self.bundle or {}).get("knn_reference") or [])
        reference_years = [
            int(ref.get("year", 0))
            for ref in references
            if ref.get("year") is not None
        ]
        return {
            "era_id": self.era_id,
            "fallback_mode": self.fallback_mode,
            "model_status": self.model_status,
            "source": "sklearn_bundle" if not self.fallback_mode else "heuristic_fallback",
            "bundle_path": str(self.bundle_path),
            "bundle_exists": self.bundle_path.exists(),
            "model_bundle": self.bundle_family,
            "feature_schema_version": self.feature_schema_version,
            "requested_model_bundle": self.requested_bundle,
            "bundle_v2_available": self.v2_bundle_path.exists(),
            "bundle_v2_path": str(self.v2_bundle_path),
            "bundle_v3_available": self.v3_bundle_path.exists(),
            "bundle_v3_path": str(self.v3_bundle_path),
            "war_outcome_method": (self.bundle or {}).get("war_outcome_method"),
            "war_outcome_trusted": self.war_outcome_trusted,
            "macro_reliability": self.macro_reliability,
            "risk_semantics": self.risk_semantics,
            "war_risk_calibrated": (self.bundle or {}).get("war_risk_calibrator") is not None,
            "stacking_calibrated": (self.bundle or {}).get("stacking_calibrator") is not None,
            "calibration": {
                "war_risk": "war_risk_calibrator" if (self.bundle or {}).get("war_risk_calibrator") is not None else None,
                "stacking": "stacking_calibrator" if (self.bundle or {}).get("stacking_calibrator") is not None else None,
            },
            "ncp_weights": list((self.bundle or {}).get("ncp_weights") or []),
            "knn_reference_count": len(references),
            "knn_reference_year_range": (
                [min(reference_years), max(reference_years)]
                if reference_years
                else []
            ),
            "bundle_selection_note": self.bundle_selection_note,
            "v2_extra_features": self.v2_extra_feature_names,
            "gmm_calibration": (self.bundle or {}).get("gmm_calibration"),
            "metrics_available": self.metrics is not None,
            "feature_names": list(self.feature_names),
            "load_error": self.load_error,
        }

    # --------------------------------------------------------------- features
    def _feature_dict(
        self,
        state: dict[str, Any],
        sliders: dict[str, Any],
        neighbors: list[dict[str, Any]] | None = None,
        target: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        neighbors = neighbors or []
        features: dict[str, float] = {
            key: float(state.get(key, 0.0)) for key in METRIC_KEYS
        }
        for key, slider_def in self.slider_defs.items():
            features[key] = float(sliders.get(key, slider_def.get("default", 0.0)))

        relations = [float(n.get("relation", 0.0)) for n in neighbors] or [0.0]
        features["relation_avg"] = sum(relations) / len(relations)
        features["relation_min"] = min(relations)
        features["relation_target"] = (
            float(target.get("relation", 0.0)) if target else features["relation_avg"]
        )

        config = self.config
        player_cinc = float(config.get("player_cinc", 0.1))
        cincs = [float(n.get("cinc", 0.0)) for n in neighbors] or [0.1]
        mean_cinc = sum(cincs) / len(cincs)
        features["cinc_ratio"] = player_cinc / max(1e-6, player_cinc + mean_cinc)
        target_cinc = float(target.get("cinc", mean_cinc)) if target else mean_cinc
        features["cinc_diff"] = player_cinc - target_cinc
        features["military_ratio"] = float(state.get("military", 0.0)) / max(
            1.0, target_cinc * 1000
        )

        # v2 灰度：当生效 bundle 含 4 个玩法特征时，从传入字典读取并补齐中性缺省值。
        # v1 bundle 的 feature_names 不含这些键，此循环为空，行为与历史 100% 一致。
        bundle_defaults = (self.bundle or {}).get("v2_feature_defaults") or {}
        for name in self.v2_extra_feature_names:
            fallback = float(bundle_defaults.get(name, default_feature_value(name)))
            if name in state:
                value = state.get(name)
            elif name in sliders:
                value = sliders.get(name)
            else:
                value = fallback
            features[name] = float(value)
        return features

    def _vector(self, features: dict[str, float]) -> np.ndarray:
        """按生效 ``feature_names`` 组向量；v2 追加特征缺省时用中性值而非 0.0。"""
        return np.array(
            [
                [
                    float(features[name])
                    if name in features
                    else default_feature_value(name)
                    for name in self.feature_names
                ]
            ],
            dtype=float,
        )

    def _scaled(self, X: np.ndarray) -> np.ndarray:
        scaler = (self.bundle or {}).get("scaler")
        if scaler is None:
            return X
        return scaler.transform(X)

    def _model_input(self, model: Any, X: np.ndarray) -> np.ndarray:
        # Pipeline 自带预处理时喂原始特征，避免二次标准化。
        return X if _is_pipeline(model) else self._scaled(X)

    def _predict_proba(self, model: Any, X: np.ndarray) -> float:
        return float(self._predict_proba_many(model, X)[0])

    def _predict_proba_many(self, model: Any, X: np.ndarray) -> np.ndarray:
        """批量 probability：一次 ``predict_proba`` 处理多行，避免逐邻国重复校验。"""
        inp = self._model_input(model, X)
        proba = model.predict_proba(inp)
        classes = list(getattr(model, "classes_", [0, 1]))
        index = classes.index(1) if 1 in classes else len(classes) - 1
        return np.asarray(proba[:, index], dtype=float)

    def _apply_calibrator(self, key: str, probability: float) -> float:
        """可选后校准器（``war_risk_calibrator`` / ``stacking_calibrator``）。

        校准器是 sklearn 回归器，输入 2D 概率矩阵、输出 1D 概率；键缺失时原样返回，
        校准器异常时也安全退回原概率（绝不因可选产物阻断可玩性）。
        """
        calibrator = (self.bundle or {}).get(key)
        if calibrator is None:
            return float(probability)
        try:
            value = np.ravel(
                calibrator.predict(np.array([[float(probability)]], dtype=float))
            )
            return _clamp(float(value[0]))
        except Exception:  # pragma: no cover - 校准器异常时保持原始概率
            return float(probability)

    def risk_threshold(self, raw_threshold: float, channel: str = "war_risk") -> float:
        """把历史绝对阈值映射到校准后的概率空间（无校准器时原样返回）。

        ``channel="war_risk"`` 使用 ``war_risk_calibrator``；``"stacking"`` 使用
        ``stacking_calibrator``。校准器须单调，否则阈值排序语义会漂移。
        """
        key = (
            "stacking_calibrator"
            if str(channel).lower() in ("stacking", "crisis", "stacking_consensus")
            else "war_risk_calibrator"
        )
        raw = _clamp(float(raw_threshold))
        if (self.bundle or {}).get(key) is None:
            return raw
        return _clamp(self._apply_calibrator(key, raw))

    # ----------------------------------------------------------- cabinet & gmm
    def predict_cabinet_and_stacking(
        self,
        state: dict[str, Any],
        sliders: dict[str, Any],
        neighbors: list[dict[str, Any]] | None = None,
        *,
        features: dict[str, float] | None = None,
        X: np.ndarray | None = None,
    ) -> dict[str, Any]:
        neighbors = neighbors or []
        if features is None:
            features = self._feature_dict(state, sliders, neighbors)
        if X is None:
            X = self._vector(features)
        if self.fallback_mode:
            return self._fallback_cabinet(features, neighbors)

        cabinet: dict[str, dict[str, Any]] = {}
        for key in CABINET_KEYS:
            model = self.bundle["cabinet_models"][key]
            risk = self._predict_proba(model, X)
            cabinet[key] = {
                "war_risk": round(risk, 4),
                "label": risk_label(risk),
                "model": key,
            }
        stacking_risk = self._apply_calibrator(
            "stacking_calibrator", self._predict_proba(self.bundle["stacking_model"], X)
        )
        gmm_score, gmm_threshold, is_anomaly, bayes_prob = self._gmm_and_bayes(X)
        return {
            "cabinet_predictions": cabinet,
            "stacking_consensus": {
                "war_risk": round(stacking_risk, 4),
                "label": risk_label(stacking_risk),
                "weight_note": "StackingClassifier：四位内阁大臣的折外预测经 LogisticRegression 元学习器熔炼",
            },
            "gmm_anomaly_score": round(gmm_score, 4),
            "gmm_threshold": round(gmm_threshold, 4),
            "is_anomaly": is_anomaly,
            "bayes_crisis_prob": round(bayes_prob, 4),
        }

    def _gmm_and_bayes(
        self, X: np.ndarray, scaled: np.ndarray | None = None
    ) -> tuple[float, float, bool, float]:
        gmm = self.bundle["gmm_model"]
        if scaled is None:
            scaled = self._scaled(X)
        score = float(gmm.score_samples(scaled)[0])
        threshold = float(self.bundle["gmm_threshold"])
        bayes = self._predict_proba(self.bundle["event_bayes_model"], X)
        return score, threshold, score < threshold, bayes

    # ------------------------------------------------------------------ macro
    def predict_macro_step(
        self,
        state: dict[str, Any],
        sliders: dict[str, Any],
        neighbors: list[dict[str, Any]] | None = None,
    ) -> dict[str, float]:
        neighbors = neighbors or []
        features = self._feature_dict(state, sliders, neighbors)
        X = self._vector(features)
        if self.fallback_mode:
            return self._fallback_macro(features)

        deltas: dict[str, float] = {}
        reliability = self.macro_reliability
        for metric in METRIC_KEYS:
            # 测试集 R² 为负的指标：模型增量不可信，契约要求返回 0.0（仍保留四个键）。
            if not reliability.get(metric, False):
                deltas[metric] = 0.0
                continue
            model = self.bundle["macro_regressor"][metric]
            pred = float(np.ravel(model.predict(self._model_input(model, X)))[0])
            deltas[metric] = round(pred, 4)
        return deltas

    # --------------------------------------------------------------- war risk
    def predict_war_risk_pairs_batch(
        self,
        state: dict[str, Any],
        sliders: dict[str, Any],
        neighbors: list[dict[str, Any]] | None,
    ) -> list[tuple[float, float]]:
        """一次性返回每个邻国的 ``(双边, 全局)`` war_risk 概率。

        地图热路径原本对每个邻国调用一次 :meth:`predict_war_risk_pair`
        （era4 单回合 545 次单行推理）。这里把全部 ``2N`` 行拼成一个
        ``(2N, D)`` 矩阵，**只调用一次** ``predict_proba``，校准器也批量执行；
        返回顺序与 ``neighbors`` 一一对应，数值与逐邻国调用逐位一致
        （误差 < 1e-9）。
        """
        neighbors = neighbors or []
        if not neighbors:
            return []
        if self.fallback_mode:
            return [self.predict_war_risk_pair(state, sliders, neighbors, target) for target in neighbors]

        features_batch: list[dict[str, float]] = []
        for target in neighbors:
            features_batch.append(self._feature_dict(state, sliders, [target], target))
            features_batch.append(self._feature_dict(state, sliders, neighbors, target))
        X = np.vstack([self._vector(features) for features in features_batch])
        probabilities = self._predict_proba_many(self.bundle["war_risk_model"], X)
        calibrated = self._apply_calibrator_many("war_risk_calibrator", probabilities)
        return [
            (float(calibrated[2 * idx]), float(calibrated[2 * idx + 1]))
            for idx in range(len(neighbors))
        ]

    def _apply_calibrator_many(self, key: str, probabilities: np.ndarray) -> np.ndarray:
        """批量版 :meth:`_apply_calibrator`：一次 ``predict`` 处理多行概率。"""
        values = np.asarray(probabilities, dtype=float)
        calibrator = (self.bundle or {}).get(key)
        if calibrator is None:
            return values
        try:
            calibrated = np.ravel(
                calibrator.predict(values.reshape(-1, 1).astype(float))
            )
            if calibrated.shape[0] != values.shape[0]:  # pragma: no cover - 异常校准器
                return values
            return np.array([_clamp(float(item)) for item in calibrated], dtype=float)
        except Exception:  # pragma: no cover - 校准器异常时保持原始概率
            return values

    def predict_war_risk_pair(
        self,
        state: dict[str, Any],
        sliders: dict[str, Any],
        neighbors: list[dict[str, Any]] | None,
        target: dict[str, Any],
    ) -> tuple[float, float]:
        """一次前向返回 ``(双边, 全局)`` 两条 war_risk 概率。

        地图热路径按邻国调用；两次 ``predict_war_risk`` 会重复特征组装、标准化与
        ``predict_proba`` 校验。这里把两行拼成批量，且跳过可解释性归因。
        """
        neighbors = neighbors or []
        bilateral_features = self._feature_dict(state, sliders, [target], target)
        global_features = self._feature_dict(state, sliders, neighbors, target)
        if self.fallback_mode:
            return (
                float(self._fallback_war_risk(bilateral_features)["probability"]),
                float(self._fallback_war_risk(global_features)["probability"]),
            )
        model = self.bundle["war_risk_model"]
        X = np.vstack(
            [self._vector(bilateral_features), self._vector(global_features)]
        )
        probabilities = self._predict_proba_many(model, X)
        return (
            self._apply_calibrator("war_risk_calibrator", float(probabilities[0])),
            self._apply_calibrator("war_risk_calibrator", float(probabilities[1])),
        )

    def predict_war_risk(
        self,
        state: dict[str, Any],
        sliders: dict[str, Any],
        neighbors: list[dict[str, Any]] | None = None,
        target: dict[str, Any] | None = None,
        *,
        features: dict[str, float] | None = None,
        X: np.ndarray | None = None,
    ) -> dict[str, Any]:
        neighbors = neighbors or []
        if features is None:
            features = self._feature_dict(state, sliders, neighbors, target)
        if X is None:
            X = self._vector(features)
        if self.fallback_mode:
            return self._fallback_war_risk(features)

        model = self.bundle["war_risk_model"]
        raw_probability = self._predict_proba(model, X)
        probability = self._apply_calibrator(
            "war_risk_calibrator", raw_probability
        )
        attributions, coefs, intercept = self._linear_attributions(model, X)
        raw_logit = float(np.sum(list(attributions.values()))) + intercept
        # logit 必须与对外 probability 同源；校准器只改概率时由概率反算 logit，
        # 原始线性分数另外以 raw_logit 暴露，避免 UI 展示自相矛盾的两个数。
        calibrated = abs(probability - raw_probability) > 1e-9
        if calibrated:
            p = _clamp(probability, 1e-6, 1.0 - 1e-6)
            logit = math.log(p / (1.0 - p))
        else:
            logit = raw_logit
        return {
            "probability": round(probability, 4),
            "label": risk_label(probability),
            "logit": round(float(logit), 4),
            "raw_logit": round(raw_logit, 4),
            "calibrated": calibrated,
            "attributions": attributions,
            "coefficients": coefs,
            "intercept": round(intercept, 4),
            "method": "logistic_regression",
        }

    # --------------------------------------------------------- risk channels
    def predict_risk_channels(
        self,
        state: dict[str, Any],
        sliders: dict[str, Any],
        neighbors: list[dict[str, Any]] | None = None,
        target: dict[str, Any] | None = None,
        *,
        features: dict[str, float] | None = None,
        X: np.ndarray | None = None,
    ) -> dict[str, dict[str, Any]]:
        """把单一 ``war_risk`` 拆成语义正确的两条风险通道。

        * era3（``risk_semantics == "war_onset"``）：``war_onset`` 取真实
          LogisticRegression 开战概率，``crisis`` 取 Stacking 共识（均为模型输出）；
        * era1/2/4（``crisis``）：``crisis`` 取原 ``war_risk_model`` 概率，
          ``war_onset`` 用关系 / 相对国力 / 同盟停战规则打分（``source="rules"``）。
        """
        neighbors = neighbors or []
        if features is None:
            features = self._feature_dict(state, sliders, neighbors, target)
        if X is None:
            X = self._vector(features)
        rules_onset = self.rules_war_onset(target, neighbors)
        if self.fallback_mode:
            base = float(self._fallback_war_risk(features)["probability"])
            stacking = float(
                self._fallback_cabinet(features, neighbors)["stacking_consensus"][
                    "war_risk"
                ]
            )
            war_onset = base if self.risk_semantics == "war_onset" else rules_onset
            crisis = stacking if self.risk_semantics == "war_onset" else base
            onset_source = crisis_source = "rules"
        else:
            base = self._apply_calibrator(
                "war_risk_calibrator",
                self._predict_proba(self.bundle["war_risk_model"], X),
            )
            if self.risk_semantics == "war_onset":
                crisis = self._apply_calibrator(
                    "stacking_calibrator",
                    self._predict_proba(self.bundle["stacking_model"], X),
                )
                war_onset = base
                onset_source = crisis_source = "model"
            else:
                crisis = base
                war_onset = rules_onset
                onset_source = "rules"
                crisis_source = "model"

        def channel(probability: float, channel_source: str) -> dict[str, Any]:
            probability = round(_clamp(float(probability)), 4)
            return {
                "probability": probability,
                "label": risk_label(probability),
                "source": channel_source,
            }

        return {
            "war_onset": channel(war_onset, onset_source),
            "crisis": channel(crisis, crisis_source),
        }

    def rules_war_onset(
        self, target: dict[str, Any] | None, neighbors: list[dict[str, Any]]
    ) -> float:
        """era1/2/4 的确定性开战规则：邦交 + 相对国力 + 同盟/停战保护。"""
        player_cinc = float(self.config.get("player_cinc", 0.1))
        if target:
            relation = float(target.get("relation", 0.0))
            enemy_cinc = float(target.get("cinc", 0.05))
            status = str(target.get("status", "active"))
        elif neighbors:
            worst = min(neighbors, key=lambda item: float(item.get("relation", 0.0)))
            relation = float(worst.get("relation", 0.0))
            enemy_cinc = float(worst.get("cinc", 0.05))
            status = str(worst.get("status", "active"))
        else:
            relation, enemy_cinc, status = 0.0, player_cinc, "active"
        score = 0.5 + (-relation - 30.0) / 50.0 + 2.0 * (enemy_cinc - player_cinc)
        if status == "allied":
            score -= 0.2
        elif status == "truce":
            score -= 0.1
        return _clamp(score)

    def _linear_attributions(
        self, model: Any, X: np.ndarray
    ) -> tuple[dict[str, float], dict[str, float], float]:
        if _is_pipeline(model):
            steps = list(model.named_steps.values())
            transformed = X
            for step in steps[:-1]:
                if hasattr(step, "transform"):
                    transformed = step.transform(transformed)
            final = steps[-1]
        else:
            transformed = self._scaled(X)
            final = model
        coef = getattr(final, "coef_", None)
        if coef is None:
            return {}, {}, 0.0
        coef = np.ravel(coef)
        intercept_arr = np.ravel(getattr(final, "intercept_", [0.0]))
        intercept = float(intercept_arr[0]) if intercept_arr.size else 0.0
        row = np.ravel(transformed)[: len(coef)]
        attributions: dict[str, float] = {}
        coefficients: dict[str, float] = {}
        for index in range(min(len(coef), len(self.feature_names), row.shape[0])):
            name = self.feature_names[index]
            coefficients[name] = round(float(coef[index]), 4)
            attributions[name] = round(float(coef[index] * row[index]), 4)
        return attributions, coefficients, intercept

    # ------------------------------------------------------------ war outcome
    def predict_war_outcome(
        self, player_strength: float, enemy_strength: float
    ) -> dict[str, Any]:
        player_strength = max(1e-6, float(player_strength))
        enemy_strength = max(1e-6, float(enemy_strength))
        diff = player_strength - enemy_strength
        ratio = player_strength / (player_strength + enemy_strength)
        # 兰彻斯特物理单调先验：实力强弱决定基础胜率方向，杜绝小样本 RBF 核概率岛导致弱国反超强国
        lanchester_prior = _sigmoid(5.6 * (ratio - 0.5) + 4.5 * diff)
        if self.fallback_mode:
            win = lanchester_prior
            return {
                "attacker_win_rate": round(win, 4),
                "defender_win_rate": round(1.0 - win, 4),
                "method": "heuristic_fallback",
                "method_detail": "heuristic_fallback",
                "svm_used": False,
                "features": {"strength_diff": diff, "strength_ratio": ratio},
            }
        if not self.war_outcome_trusted:
            # era1/2/4 的胜负标签是宏观代理 / 极小测试集：禁止展示 RBF SVM 胜率。
            # 保留 method="rbf_svm" 只为兼容既有契约字段，method_detail 诚实标注先验。
            win = _clamp(lanchester_prior, 0.02, 0.98)
            # v3 的 era1/2/4 在 bundle 里明确标注 lanchester_prior；v1 保留
            # rbf_svm 只为兼容旧契约字段（method_detail 已诚实标注先验）。
            method = (
                str((self.bundle or {}).get("war_outcome_method") or "lanchester_prior")
                if self.bundle_family == "v3"
                else "rbf_svm"
            )
            return {
                "attacker_win_rate": round(win, 4),
                "defender_win_rate": round(1.0 - win, 4),
                "method": method,
                "method_detail": "untrusted_label_prior",
                "svm_used": False,
                "war_outcome_trusted": False,
                "features": {
                    "strength_diff": diff,
                    "strength_ratio": ratio,
                    "lanchester_prior": round(lanchester_prior, 4),
                },
            }
        if self.bundle_family == "v3":
            return self._predict_war_outcome_v3(player_strength, enemy_strength, diff, ratio)
        model = self.bundle["war_outcome_model"]
        classes = list(getattr(model, "classes_", [0, 1]))
        idx1 = classes.index(1) if 1 in classes else -1
        p_fwd = float(model.predict_proba(np.array([[diff, ratio]], dtype=float))[0][idx1])
        p_rev = float(model.predict_proba(np.array([[-diff, 1.0 - ratio]], dtype=float))[0][idx1])
        # 反对称化 RBF SVM 边际；仅在模型输出与物理实力方向一致时融合其非线性修正
        svm_sym = 0.5 + 0.5 * (p_fwd - p_rev)
        if (diff >= 0.0 and svm_sym >= 0.5) or (diff <= 0.0 and svm_sym <= 0.5):
            raw_win = 0.65 * lanchester_prior + 0.35 * svm_sym
            method_detail = "rbf_svm_fused"
            svm_used = True
        else:
            raw_win = lanchester_prior
            method_detail = "lanchester_prior"
            svm_used = False
        if diff < -1e-4:
            win = min(0.48, max(0.05, raw_win))
        elif diff > 1e-4:
            win = max(0.52, min(0.95, raw_win))
        else:
            win = 0.50
        return {
            "attacker_win_rate": round(win, 4),
            "defender_win_rate": round(1.0 - win, 4),
            "method": "rbf_svm",
            "method_detail": method_detail,
            "svm_used": svm_used,
            "war_outcome_trusted": True,
            "features": {
                "strength_diff": diff,
                "strength_ratio": ratio,
                "raw_svm_proba": round(p_fwd, 4),
            },
        }

    # --------------------------------------------------- war outcome (v3 M1)
    def _predict_war_outcome_v3(
        self,
        player_strength: float,
        enemy_strength: float,
        diff: float,
        ratio: float,
    ) -> dict[str, Any]:
        """v3 分支：12 维省份聚合特征 + 兰彻斯特混合（训练期同一特征入口）。

        特征由 :func:`ml_pipeline.combat_features.combat_feature_vector` 的
        「标量中性」模式生成，与训练期的中性行同分布；模型概率先反对称化再与
        兰彻斯特先验按 bundle 中的 ``lanchester_calibration`` 混合。era1/2/4 无
        权威战争胜负标签（bundle 内 ``war_outcome_model`` 为 ``None``），直接返回先验。
        """
        bundle = self.bundle or {}
        calibration = dict(bundle.get("lanchester_calibration") or {})
        model_weight = float(calibration.get("model_weight", 0.0))
        prior = _sigmoid(5.6 * (ratio - 0.5) + 4.5 * diff)
        model = bundle.get("war_outcome_model")
        payload: dict[str, Any] = {
            "strength_diff": round(diff, 6),
            "strength_ratio": round(ratio, 6),
            "cinc_self": round(player_strength, 6),
            "cinc_enemy": round(enemy_strength, 6),
            "lanchester_prior": round(prior, 4),
            "model_weight": round(model_weight, 4),
            "fusion": str(calibration.get("fusion", "prior_anchor_additive")),
        }
        if model is None or model_weight <= 0.0:
            raw_win = prior
            method_detail = "lanchester_prior"
        else:
            forward = self._combat_vector(player_strength, enemy_strength)
            backward = self._combat_vector(enemy_strength, player_strength)
            if forward is None or backward is None:
                raw_win = prior
                method_detail = "lanchester_prior"
            else:
                symmetric = self._symmetric_proba(model, forward, backward)
                # 与训练期一致：先验为锚点，分类器只做有界加性修正
                raw_win = _clamp(prior + model_weight * (symmetric - 0.5), 0.02, 0.98)
                payload["model_proba"] = round(symmetric, 4)
                method_detail = "rbf_svm_fused"
        # 与 v1 相同的最小单调守卫：实力占优一方不会被小样本核概率岛反超
        if diff < -1e-4:
            win = min(0.48, max(0.05, raw_win))
        elif diff > 1e-4:
            win = max(0.52, min(0.95, raw_win))
        else:
            win = 0.50
        payload["raw_win"] = round(raw_win, 4)
        return {
            "attacker_win_rate": round(win, 4),
            "defender_win_rate": round(1.0 - win, 4),
            # v3 的 era3 是“校准后的 SVM”，沿用 bundle 契约里的方法名；
            # 纯先验分支明确返回 lanchester_prior，避免把先验伪装成 SVM。
            "method": (
                "rbf_svm_calibrated"
                if method_detail == "rbf_svm_fused"
                else "lanchester_prior"
            ),
            "method_detail": method_detail,
            "svm_used": method_detail == "rbf_svm_fused",
            "war_outcome_trusted": True,
            "features": payload,
        }

    def _combat_vector(self, player_strength: float, enemy_strength: float) -> np.ndarray | None:
        """按 bundle 的标度/权重生成 v3 特征行（失败时返回 ``None``，不影响可玩性）。"""
        bundle = self.bundle or {}
        try:
            from ml_pipeline.combat_features import CombatScaling, combat_feature_vector

            scaling_payload = dict(bundle.get("combat_scaling") or {})
            scaling = CombatScaling(**scaling_payload)
            weights = tuple(float(value) for value in bundle.get("ncp_weights") or ())
            names = [str(name) for name in bundle.get("combat_feature_names") or ()]
            if not names or len(weights) != 6:
                return None
            features = combat_feature_vector(
                None,
                None,
                cinc_self=player_strength,
                cinc_enemy=enemy_strength,
                era_id=self.era_id,
                weights=weights,
                scaling=scaling,
            )
            return np.array([[float(features[name]) for name in names]], dtype=float)
        except Exception:  # 打包缺失或 bundle 字段异常：回退纯先验
            return None

    @staticmethod
    def _symmetric_proba(
        model: Any, forward: np.ndarray, backward: np.ndarray
    ) -> float:
        """反对称化：``0.5 + 0.5 * (p(自我,对手) - p(对手,自我))``，消除镜像行不对称。"""
        classes = list(getattr(model, "classes_", [0, 1]))
        index1 = classes.index(1) if 1 in classes else -1
        p_forward = float(model.predict_proba(forward)[0][index1])
        p_backward = float(model.predict_proba(backward)[0][index1])
        return _clamp(0.5 + 0.5 * (p_forward - p_backward))

    # ------------------------------------------------------------------ xray
    def predict_lda_scalar(
        self,
        state: dict[str, Any],
        sliders: dict[str, Any],
        neighbors: list[dict[str, Any]] | None = None,
    ) -> float | None:
        if self.fallback_mode or self.bundle is None:
            return None
        lda = self.bundle.get("lda_model")
        if lda is None:
            return None
        features = self._feature_dict(state, sliders, neighbors or [])
        scaled = self._scaled(self._vector(features))
        proj = np.ravel(lda.transform(scaled))
        return round(float(proj[0]), 4) if proj.size else 0.0

    def get_xray_payload(
        self,
        state: dict[str, Any],
        sliders: dict[str, Any],
        neighbors: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        neighbors = neighbors or []
        # 只组装一次特征与标准化矩阵：cabinet / war_risk / risk_channels / xray 全部复用。
        features = self._feature_dict(state, sliders, neighbors)
        X = self._vector(features)
        scaled = None if self.fallback_mode else self._scaled(X)
        cabinet = self.predict_cabinet_and_stacking(
            state, sliders, neighbors, features=features, X=X
        )
        risk = self.predict_war_risk(
            state, sliders, neighbors, features=features, X=X
        )
        if self.fallback_mode:
            xray = self._fallback_xray(features)
        else:
            xray = self._real_xray(X, features, scaled)
        return {
            **xray,
            "cabinet_predictions": cabinet["cabinet_predictions"],
            "stacking_consensus": cabinet["stacking_consensus"],
            "gmm_anomaly_score": cabinet["gmm_anomaly_score"],
            "gmm_threshold": cabinet["gmm_threshold"],
            "is_anomaly": cabinet["is_anomaly"],
            "bayes_crisis_prob": cabinet["bayes_crisis_prob"],
            "logistic_attributions": risk["attributions"],
            "war_risk": risk["probability"],
            "risk_channels": self.predict_risk_channels(
                state, sliders, neighbors, features=features, X=X
            ),
            "feature_ood": self._feature_ood(features),
            "macro_reliability": self.macro_reliability,
        }

    def _build_xray_projection_cache(self) -> dict[str, list[list[float]]] | None:
        """加载期预计算静态 kNN 参考切片的 LDA 投影（safe / crisis 两组）。

        参考切片与 ``lda_model`` 在运行期不变，故只需在 :meth:`_load` 成功时构建
        一次；每次 X-Ray 请求直接复用，避免重建 360×D 矩阵并重复 ``transform``。
        """
        bundle = self.bundle or {}
        lda = bundle.get("lda_model")
        references = list(bundle.get("knn_reference") or [])
        if lda is None or not references:
            return {"safe_points": [], "crisis_points": []}
        try:
            ref_matrix = np.array(
                [
                    [
                        float(
                            ref.get("features", {}).get(
                                name, default_feature_value(name)
                            )
                        )
                        for name in self.feature_names
                    ]
                    for ref in references
                ],
                dtype=float,
            )
            ref_proj = lda.transform(self._scaled(ref_matrix))
        except Exception:  # 缓存失败时按无缓存处理，绝不阻断启动
            return None
        threshold = float(bundle.get("lda_threshold", 0.0))
        safe_points: list[list[float]] = []
        crisis_points: list[list[float]] = []
        for ref, point in zip(references, ref_proj):
            coords = [
                round(float(point[0]), 4),
                round(float(point[1]) if point.size > 1 else 0.0, 4),
            ]
            label = str(ref.get("label", ""))
            if any(token in label for token in CRISIS_TOKENS):
                crisis_points.append(coords)
            elif any(token in label for token in ("安全", "和平", "稳")):
                safe_points.append(coords)
            else:
                (crisis_points if coords[0] >= threshold else safe_points).append(coords)
        return {"safe_points": safe_points, "crisis_points": crisis_points}

    def _feature_ood(self, features: dict[str, float]) -> dict[str, Any]:
        """按训练 scaler 计算当前特征的逐维 z 分数，标记分布外输入。"""
        scaler = (self.bundle or {}).get("scaler")
        names = list(self.feature_names)
        if scaler is None or not names:
            return {"max_abs_z": 0.0, "is_ood": False, "features": []}
        means = np.ravel(getattr(scaler, "mean_", []))
        scales = np.ravel(getattr(scaler, "scale_", []))
        if means.size < len(names) or scales.size < len(names):
            return {"max_abs_z": 0.0, "is_ood": False, "features": []}
        scores: list[dict[str, Any]] = []
        for index, name in enumerate(names):
            scale = float(scales[index])
            if not math.isfinite(scale) or scale == 0.0:
                continue
            raw = float(features.get(name, default_feature_value(name)))
            z = (raw - float(means[index])) / scale
            if not math.isfinite(z):
                continue
            scores.append({"feature": name, "z": round(float(z), 4)})
        top = sorted(scores, key=lambda item: abs(item["z"]), reverse=True)[:5]
        max_abs_z = max((abs(item["z"]) for item in scores), default=0.0)
        return {
            "max_abs_z": round(float(max_abs_z), 4),
            "is_ood": bool(max_abs_z > 3.0),
            "features": top,
        }

    def _real_xray(
        self,
        X: np.ndarray,
        features: dict[str, float],
        scaled: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if scaled is None:
            scaled = self._scaled(X)
        lda = self.bundle["lda_model"]
        projection = np.ravel(lda.transform(scaled))
        px = float(projection[0]) if projection.size else 0.0
        py = float(projection[1]) if projection.size > 1 else 0.0
        threshold = float(self.bundle.get("lda_threshold", 0.0))
        boundary_status = "crisis" if px >= threshold else "safe"

        references = list(self.bundle.get("knn_reference") or [])
        cache = self._xray_projection_cache
        if cache is None:
            cache = self._build_xray_projection_cache()
        safe_points = list((cache or {}).get("safe_points") or [])
        crisis_points = list((cache or {}).get("crisis_points") or [])

        cart_verdict, cart_path, leaf_class, cart_is_crisis = self._cart_verdict(
            scaled, features
        )
        cart_leaf_probability = self._cart_leaf_probability(X, leaf_class)
        knn_matches = self._real_knn(scaled, references)
        return {
            "lda_projection": {
                "x": round(px, 4),
                "y": round(py, 4),
                "boundary_status": boundary_status,
                "boundary_x": round(threshold, 4),
                "safe_points": safe_points,
                "crisis_points": crisis_points,
            },
            "cart_verdict": cart_verdict,
            "cart_path": cart_path,
            "cart_leaf_class": leaf_class,
            "cart_is_crisis": bool(cart_is_crisis),
            "cart_leaf_probability": cart_leaf_probability,
            "cart_leaf_probability_label": "模型判定概率（训练加权叶节点概率）",
            "knn_matches": knn_matches,
            "feature_importances": {
                str(k): round(float(v), 4)
                for k, v in (self.bundle.get("feature_importances") or {}).items()
            },
        }

    def _cart_verdict(
        self,
        X: np.ndarray,
        features: dict[str, float] | None = None,
    ) -> tuple[str, list[dict[str, Any]], str, bool]:
        model = _tree_of(self.bundle["cart_model"])
        if model is None:
            return "", [], "", False
        tree = model.tree_
        scaler = (self.bundle or {}).get("scaler")
        means = np.ravel(getattr(scaler, "mean_", []))
        scales = np.ravel(getattr(scaler, "scale_", []))
        can_inverse = means.size and scales.size
        node = 0
        path: list[dict[str, Any]] = []
        while tree.children_left[node] != tree.children_right[node]:
            feature_index = int(tree.feature[node])
            name = (
                self.feature_names[feature_index]
                if 0 <= feature_index < len(self.feature_names)
                else f"feature_{feature_index}"
            )
            threshold_scaled = float(tree.threshold[node])
            value_scaled = float(X[0][feature_index])
            go_left = value_scaled <= threshold_scaled
            # 展示层用原始量纲：滑条 0–100，z 分数对玩家不可读。
            if features is not None and name in features:
                value = float(features[name])
            elif can_inverse and feature_index < min(means.size, scales.size):
                value = float(means[feature_index] + value_scaled * scales[feature_index])
            else:
                value = value_scaled
            if can_inverse and feature_index < min(means.size, scales.size):
                display_threshold = float(
                    means[feature_index] + threshold_scaled * scales[feature_index]
                )
            else:
                display_threshold = threshold_scaled
            path.append(
                {
                    "feature": name,
                    "feature_cn": self.feature_labels.get(name, name),
                    "value": round(value, 3),
                    "threshold": round(display_threshold, 3),
                    "value_scaled": round(value_scaled, 4),
                    "threshold_scaled": round(threshold_scaled, 4),
                    "direction": "未及" if go_left else "超出",
                    "relation": "<=" if go_left else ">",
                }
            )
            node = int(tree.children_left[node] if go_left else tree.children_right[node])

        values = np.ravel(tree.value[node])
        class_index = int(np.argmax(values))
        classes = list(getattr(model, "classes_", [0, 1]))
        raw_class = classes[class_index] if class_index < len(classes) else class_index
        leaf_class = str(raw_class)
        crisis = any(token in leaf_class for token in CRISIS_TOKENS) or leaf_class in ("1", "True")
        verdict_parts = [
            f"史官循 CART 之枝：{step['feature_cn']}为 {step['value']}，"
            f"{step['direction']} {step['threshold']} 之界"
            for step in path
        ]
        conclusion = (
            "终至危机叶节点，社稷已临深渊。"
            if crisis
            else "终至安稳叶节点，帝国尚在正轨。"
        )
        verdict = "；".join(verdict_parts) + "。" + conclusion if verdict_parts else conclusion
        return verdict, path, leaf_class, bool(crisis)

    def _cart_leaf_probability(
        self, X: np.ndarray, leaf_class: str
    ) -> float | None:
        """CART 叶节点对应类别的模型概率（训练加权；非历史多数票）。"""
        model = (self.bundle or {}).get("cart_model")
        if model is None:
            return None
        try:
            positive = self._predict_proba(model, X)
        except Exception:
            return None
        classes = [str(item) for item in getattr(model, "classes_", [0, 1])]
        negative = classes[0] if classes else "0"
        probability = 1.0 - positive if leaf_class == negative else positive
        return round(float(_clamp(probability)), 4)

    def _real_knn(self, scaled: np.ndarray, references: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not references:
            return []
        knn = self.bundle["knn_model"]
        k = min(3, len(references))
        distances, indices = knn.kneighbors(scaled, n_neighbors=k)
        matches: list[dict[str, Any]] = []
        for distance, index in zip(np.ravel(distances), np.ravel(indices)):
            ref = references[int(index) % len(references)]
            matches.append(
                {
                    "country": str(ref.get("country", "")),
                    "year": int(ref.get("year", 0)),
                    "label": str(ref.get("label", "")),
                    "distance": round(float(distance), 4),
                    "features": dict(ref.get("features") or {}),
                }
            )
        return matches

    # ------------------------------------------------------------- clustering
    def get_cluster_assignments(
        self,
        state: dict[str, Any],
        sliders: dict[str, Any],
        neighbors: list[dict[str, Any]] | None = None,
    ) -> dict[str, dict[str, Any]]:
        neighbors = neighbors or []
        player_code = str(self.config.get("player_country", "PLAYER"))
        result: dict[str, dict[str, Any]] = {}
        targets: list[dict[str, Any] | None] = [None] + [dict(n) for n in neighbors]
        for target in targets:
            code = player_code if target is None else str(target.get("code"))
            features = self._feature_dict(state, sliders, neighbors, target)
            X = self._vector(features)
            if self.fallback_mode:
                cluster_id, cluster_label = self._fallback_cluster(features)
                gmm_score = self._fallback_gmm_score(features)
                is_anomaly = gmm_score < -2.0
                nearest = self._fallback_knn(features, k=1)
                knn_tag = (
                    f"{nearest[0]['year']}·{nearest[0]['label']}" if nearest else ""
                )
            else:
                scaled = self._scaled(X)
                cluster_id = int(self.bundle["kmeans_model"].predict(scaled)[0])
                labels = self.bundle.get("cluster_labels") or {}
                cluster_label = str(
                    labels.get(cluster_id, labels.get(str(cluster_id), f"流派 {cluster_id}"))
                )
                gmm_score = float(self.bundle["gmm_model"].score_samples(scaled)[0])
                is_anomaly = gmm_score < float(self.bundle["gmm_threshold"])
                nearest = self._real_knn(scaled, list(self.bundle.get("knn_reference") or []))[:1]
                knn_tag = (
                    f"{nearest[0]['year']}·{nearest[0]['label']}" if nearest else ""
                )
            player_strength = self._strength(state, self.config.get("player_cinc", 0.1))
            if target is not None:
                enemy_cinc = float(target.get("cinc", 0.05))
                # 敌军战力只由邻国自身军备决定；缺失时取中性基准 50，
                # 绝不复用玩家 state["military"]（否则所有邻国战力被玩家污染）。
                raw_military = target.get("military", 50.0)
                enemy_military = (
                    float(raw_military)
                    if isinstance(raw_military, (int, float))
                    and not isinstance(raw_military, bool)
                    else 50.0
                )
                enemy_strength = self._strength_of(enemy_cinc, enemy_military)
            else:
                enemy_cinc = float(self.config.get("player_cinc", 0.1))
                enemy_strength = self._strength(state, enemy_cinc)
            outcome = self.predict_war_outcome(player_strength, enemy_strength)
            result[code] = {
                "cluster_id": cluster_id,
                "cluster_label": cluster_label,
                "gmm_score": round(gmm_score, 4),
                "is_anomaly": bool(is_anomaly),
                "knn_tag": knn_tag,
                "svm_win_rate": outcome["attacker_win_rate"],
            }
        return result

    @staticmethod
    def _strength(state: dict[str, Any], cinc: float) -> float:
        return ModelGateway._strength_of(cinc, float(state.get("military", 50.0)))

    @staticmethod
    def _strength_of(cinc: float, military: float) -> float:
        """国力 × 军备系数；军备取显式入参而非玩家状态。"""
        return float(cinc) * (0.5 + float(military) / 100.0)

    # ---------------------------------------------------------------- aliases
    def predict_preview(
        self,
        state: dict[str, Any],
        sliders: dict[str, Any],
        neighbors: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """开局/回合一瞥预览：与内阁 + Stacking + GMM 预测同源（v1/v2 通用）。"""
        return self.predict_cabinet_and_stacking(state, sliders, neighbors)

    def predict_macro(
        self,
        state: dict[str, Any],
        sliders: dict[str, Any],
        neighbors: list[dict[str, Any]] | None = None,
    ) -> dict[str, float]:
        """四维宏观变化量（``predict_macro_step`` 的语义别名）。"""
        return self.predict_macro_step(state, sliders, neighbors)

    def predict_xray(
        self,
        state: dict[str, Any],
        sliders: dict[str, Any],
        neighbors: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """模型 X 光片（``get_xray_payload`` 的语义别名）。"""
        return self.get_xray_payload(state, sliders, neighbors)

    # --------------------------------------------------------------- fallback
    def _fallback_cabinet(
        self, features: dict[str, float], neighbors: list[dict[str, Any]]
    ) -> dict[str, Any]:
        risk = self._fallback_war_risk(features)["probability"]
        biases = {
            "linear_minister": -0.18,
            "tree_minister": 0.06,
            "svm_minister": 0.2,
            "neural_minister": -0.05,
        }
        cabinet: dict[str, dict[str, Any]] = {}
        for key, bias in biases.items():
            probability = _clamp(_sigmoid(math.log(risk / max(1e-6, 1 - risk)) + bias))
            cabinet[key] = {
                "war_risk": round(probability, 4),
                "label": risk_label(probability),
                "model": f"{key}__heuristic_fallback",
            }
        consensus = float(np.mean([item["war_risk"] for item in cabinet.values()]))
        score = self._fallback_gmm_score(features)
        threshold = -2.0
        return {
            "cabinet_predictions": cabinet,
            "stacking_consensus": {
                "war_risk": round(consensus, 4),
                "label": risk_label(consensus),
                "weight_note": "fallback：四顾问风险均值（尚未训练 StackingClassifier）",
            },
            "gmm_anomaly_score": round(score, 4),
            "gmm_threshold": threshold,
            "is_anomaly": score < threshold,
            "bayes_crisis_prob": round(_clamp(0.55 * risk + 0.35 * max(0.0, -score / 4)), 4),
        }

    def _fallback_macro(self, features: dict[str, float]) -> dict[str, float]:
        fallback = (self.config.get("ml_mapping") or {}).get("fallback") or {}
        baseline = fallback.get("macro_baseline") or {}
        deltas = {metric: float(baseline.get(metric, 0.0)) for metric in METRIC_KEYS}
        for key, slider_def in self.slider_defs.items():
            value = features.get(key, slider_def.get("default", 0.0))
            effects = slider_def.get("macro_effects") or {}
            for metric in METRIC_KEYS:
                deltas[metric] += float(effects.get(metric, 0.0)) * (value - 50.0)
        return {metric: round(value, 3) for metric, value in deltas.items()}

    def _fallback_war_risk(self, features: dict[str, float]) -> dict[str, Any]:
        fallback = (self.config.get("ml_mapping") or {}).get("fallback") or {}
        weights = fallback.get("war_risk_weights") or {}
        intercept = float(fallback.get("war_risk_intercept", -1.6))
        centers = {
            "military": 60.0,
            "cinc_ratio": 0.5,
            "relation_target": 0.0,
        }
        centers.update(
            {
                key: float(definition.get("default", 0.0))
                for key, definition in self.slider_defs.items()
            }
        )
        z = intercept
        attributions: dict[str, float] = {}
        coefficients: dict[str, float] = {}
        for name, weight in weights.items():
            weight = float(weight)
            value = float(features.get(name, 0.0)) - centers.get(name, 0.0)
            contrib = weight * value
            z += contrib
            display = "relation_min" if name == "relation_target" and "relation_target" not in features else name
            attributions[display] = round(contrib, 4)
            coefficients[display] = weight
        probability = _sigmoid(z)
        return {
            "probability": round(probability, 4),
            "label": risk_label(probability),
            "logit": round(z, 4),
            "attributions": attributions,
            "coefficients": coefficients,
            "intercept": intercept,
            "method": "heuristic_fallback",
        }

    def _fallback_gmm_score(self, features: dict[str, float]) -> float:
        centers = {
            key: float(definition.get("default", 0.0))
            for key, definition in self.slider_defs.items()
        }
        centers["society"] = 60.0
        spread = {key: 30.0 for key in centers}
        spread["society"] = 25.0
        dev = sum(
            ((float(features.get(key, center)) - center) / spread[key]) ** 2
            for key, center in centers.items()
        )
        return round(-0.5 * dev, 4)

    def _fallback_cluster(self, features: dict[str, float]) -> tuple[int, str]:
        if features.get("military", 0) > 75 and features.get("mobilization", 0) > 60:
            return 2, "军国扩张型"
        if features.get("industry", 0) > 65 and features.get("rd_arms", 0) > 50:
            return 0, "工业科技型"
        if features.get("tax", 0) > 60:
            return 3, "民生福利型"
        return 1, "均势守成型"

    def _fallback_xray(self, features: dict[str, float]) -> dict[str, Any]:
        threshold = 0.25
        px = (
            0.6 * (features.get("military", 50) - 50) / 50
            + 0.4 * (features.get("relation_min", 0) + 50) / 100
            + 0.2 * (features.get("society", 50) - 50) / 50
        )
        py = (features.get("economy", 50) - 50) / 50 + (features.get("industry", 50) - 50) / 100
        boundary_status = "crisis" if px >= threshold else "safe"

        safe_points: list[list[float]] = []
        crisis_points: list[list[float]] = []
        for ref in self._fallback_reference():
            rx = (
                0.6 * (ref["features"].get("military", 50) - 50) / 50
                + 0.4 * (ref["features"].get("relation_min", 0) + 50) / 100
                + 0.2 * (ref["features"].get("society", 50) - 50) / 50
            )
            ry = (ref["features"].get("economy", 50) - 50) / 50 + (
                ref["features"].get("industry", 50) - 50
            ) / 100
            point = [round(rx, 4), round(ry, 4)]
            if any(token in ref["label"] for token in CRISIS_TOKENS):
                crisis_points.append(point)
            else:
                safe_points.append(point)

        verdict, path, leaf_class = self._fallback_cart(features)
        cart_is_crisis = bool(
            any(token in str(leaf_class) for token in CRISIS_TOKENS)
            or str(leaf_class) in ("1", "True")
        )
        return {
            "lda_projection": {
                "x": round(px, 4),
                "y": round(py, 4),
                "boundary_status": boundary_status,
                "boundary_x": threshold,
                "safe_points": safe_points,
                "crisis_points": crisis_points,
            },
            "cart_verdict": verdict,
            "cart_path": path,
            "cart_leaf_class": leaf_class,
            "cart_is_crisis": cart_is_crisis,
            "cart_leaf_probability": None,
            "cart_leaf_probability_label": "模型判定概率（训练加权叶节点概率）",
            "knn_matches": self._fallback_knn(features, k=3),
            "feature_importances": {
                str(k): round(float(v), 4)
                for k, v in (
                    ((self.config.get("ml_mapping") or {}).get("fallback") or {}).get(
                        "feature_importances"
                    )
                    or {}
                ).items()
            },
        }

    def _fallback_cart(
        self, features: dict[str, float]
    ) -> tuple[str, list[dict[str, Any]], str]:
        rules = [
            ("society", 30.0, "<=", "危机"),
            ("relation_min", -60.0, "<=", "危机"),
            ("economy", 30.0, "<=", "危机"),
        ]
        path: list[dict[str, Any]] = []
        leaf = "安全"
        for name, threshold, direction, result in rules:
            value = float(features.get(name, 0.0))
            if direction == "<=":
                hit = value <= threshold
                path.append(
                    {
                        "feature": name,
                        "feature_cn": self.feature_labels.get(name, name),
                        "value": round(value, 3),
                        "threshold": threshold,
                        "direction": "未及" if hit else "超出",
                        "relation": "<=",
                    }
                )
            if hit:
                leaf = result
                break
        verdict_parts = [
            f"{step['feature_cn']}为 {step['value']}，{step['direction']} {abs(step['threshold'])} 之界"
            for step in path
        ]
        conclusion = "史官判曰：社稷危殆，宜止兵息民。" if leaf == "危机" else "史官判曰：根基尚稳，可徐图之。"
        verdict = "；".join(verdict_parts) + "。" + conclusion if verdict_parts else conclusion
        return verdict, path, leaf

    def _fallback_knn(
        self, features: dict[str, float], k: int = 3
    ) -> list[dict[str, Any]]:
        refs = self._fallback_reference()
        scored: list[tuple[float, dict[str, Any]]] = []
        for ref in refs:
            squared = 0.0
            for name, value in features.items():
                other = float(ref["features"].get(name, 0.0))
                squared += ((float(value) - other) / 100.0) ** 2
            scored.append((math.sqrt(squared / max(1, len(features))), ref))
        scored.sort(key=lambda item: item[0])
        return [
            {
                "country": ref["country"],
                "year": ref["year"],
                "label": ref["label"],
                "distance": round(distance, 4),
                "features": dict(ref["features"]),
            }
            for distance, ref in scored[:k]
        ]

    def _fallback_reference(self) -> list[dict[str, Any]]:
        if self._fallback_reference_cache is not None:
            return self._fallback_reference_cache
        baseline = list(self.config.get("historical_baseline") or [])
        neighbors_cfg = list(self.config.get("neighbors") or [])
        player_name = str(self.config.get("player_country_name", self.era_id))
        defaults = {
            key: float(sd.get("default", 0.0)) for key, sd in self.slider_defs.items()
        }
        refs: list[dict[str, Any]] = []
        for point in baseline:
            year = int(point.get("year", 0))
            neighbor_views: list[dict[str, Any]] = []
            for neighbor in neighbors_cfg:
                relation = self._interpolate(
                    neighbor.get("historical_relations") or [], year, "relation",
                    float(neighbor.get("initial_relation", 0.0)),
                )
                neighbor_views.append(
                    {"code": neighbor.get("code"), "relation": relation, "cinc": neighbor.get("cinc", 0.0)}
                )
            metrics = {key: float(point.get(key, 0.0)) for key in METRIC_KEYS}
            features = self._feature_dict(metrics, defaults, neighbor_views)
            label = str(
                point.get("label")
                or (
                    "大战危机"
                    if year >= int(self.config.get("era_meta", {}).get("end_year", 0)) - 4
                    else "和平演进"
                )
            )
            refs.append(
                {"country": player_name, "year": year, "label": label, "features": features}
            )
        self._fallback_reference_cache = refs
        return refs

    @staticmethod
    def _interpolate(
        series: list[dict[str, Any]], year: int, key: str, default: float
    ) -> float:
        if not series:
            return default
        ordered = sorted(series, key=lambda item: int(item.get("year", 0)))
        if year <= int(ordered[0].get("year", 0)):
            return float(ordered[0].get(key, default))
        if year >= int(ordered[-1].get("year", 0)):
            return float(ordered[-1].get(key, default))
        for left, right in zip(ordered, ordered[1:]):
            y0, y1 = int(left.get("year", 0)), int(right.get("year", 0))
            if y0 <= year <= y1 and y1 > y0:
                ratio = (year - y0) / (y1 - y0)
                v0, v1 = float(left.get(key, default)), float(right.get(key, default))
                return v0 + (v1 - v0) * ratio
        return float(ordered[-1].get(key, default))
