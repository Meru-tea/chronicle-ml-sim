import json, numpy as np, pandas as pd
from ml_pipeline.combat_features import *

d = json.load(open('data/maps/era3/provinces.index.json', encoding='utf-8'))
panel = pd.read_csv('data/processed/era3.csv')

def country_aggs(era_provs, national_mp):
    """province views with national manpower distributed by province manpower shares."""
    out = {}
    for code, mp_total in national_mp.items():
        provs = {k: dict(v) for k, v in era_provs.items() if v['owner_id'] == code}
        if not provs:
            continue
        share = sum(p['manpower'] for p in provs.values()) or 1.0
        for p in provs.values():
            p['manpower'] = float(mp_total) * p['manpower'] / share
        out[code] = provs
    return out

war = panel[panel.war_win.notna() & ((panel.mid_participation > 0) | (panel.war_onset_next == 1))]
rows = []
for _, r in war.iterrows():
    year, code = int(r.year), r.country_code
    peers = panel[(panel.year == year) & (panel.country_code != code)]
    if peers.empty:
        continue
    mp = {c: max(1.0, float(v)) for c, v in zip(panel[(panel.year==year)].country_code, panel[(panel.year==year)].milper)}
    views = country_aggs({k:v for k,v in d.items() if v['owner_id'] in mp}, mp)
    if code not in views:
        continue
    agg_self = province_aggregates(views[code], code)
    peer_aggs = [province_aggregates(views[c], c) for c in peers.country_code.unique() if c in views]
    if not peer_aggs:
        continue
    mean_agg = {k: float(np.mean([a[k] for a in peer_aggs])) for k in peer_aggs[0]}
    cinc_self = float(r.cinc)
    cinc_rival = float(peers.cinc.mean())
    f = combat_feature_vector(agg_self, mean_agg, 0.0, 0.0, cinc_self=cinc_self, cinc_enemy=cinc_rival)
    lab = int(float(r.war_win) >= 0.5)
    g = combat_feature_vector(mean_agg, agg_self, 0.0, 0.0, cinc_self=cinc_rival, cinc_enemy=cinc_self)
    rows.append(dict(year=year, y=lab, **f))
    rows.append(dict(year=year, y=1-lab, **g))
df = pd.DataFrame(rows)
print(df.groupby('year').size().to_dict())
years = np.sort(panel.year.unique()); tr=int(len(years)*.7); va=int(len(years)*.85)
tr_y, va_y, te_y = years[:tr], years[tr:va], years[va:]
def mask(ys): return df.year.isin(ys)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss
names = list(COMBAT_V3_FEATURE_NAMES)
X = df[names].to_numpy(float); y = df.y.to_numpy(int)
m_tr, m_va, m_te = mask(tr_y), mask(va_y), mask(te_y)
print('rows', m_tr.sum(), m_va.sum(), m_te.sum(), 'test classes', np.bincount(y[m_te]))
def build():
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
        ("clf", CalibratedClassifierCV(SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced", random_state=42), cv=3, ensemble=False))])
m = build().fit(X[m_tr], y[m_tr])
for nm,mm in (('val',m_va),('test',m_te)):
    p = m.predict_proba(X[mm])[:,1]
    print(nm,'proba range',float(p.min()),float(p.max()),'auc', roc_auc_score(y[mm],p) if len(set(y[mm]))>1 else None, 'brier', brier_score_loss(y[mm],p))
print(df[names].describe().T[['mean','std','min','max']])
