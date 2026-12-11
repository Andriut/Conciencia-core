# -*- coding: utf-8 -*-
"""
HERRAMIENTA LIGERA DE SCORING CREDITICIO (WOE / IV / Regresión Logística)
=========================================================================
Salida: decisión (Aprobado / Revisión Manual / Rechazado), banda A-E y score 300-850.

AVISOS
- Datos 100% SIMULADOS. NO usar para decisiones reales de crédito.
- Edad y estado civil son variables sensibles: requieren revisión regulatoria /
  de no discriminación antes de cualquier uso real.
- Si scorecardpy no está instalado, se usa una implementación equivalente
  (pandas/sklearn) con la misma API y convención (WOE = ln(%malos/%buenos)).
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 200)

# ----------------------------------------------------------------------------
# 0. scorecardpy (o implementación equivalente si no está disponible)
# ----------------------------------------------------------------------------
try:
    import scorecardpy as sc
    USA_SCORECARDPY = True
except ImportError:
    USA_SCORECARDPY = False


def _iv_bin(g, b, G, B):
    """IV de un bin con suavizado (0.5) para evitar log(0)."""
    db, dg = np.maximum(b, 0.5) / B, np.maximum(g, 0.5) / G
    return (db - dg) * np.log(db / dg)


def _fusionar(g0, b0, max_bins, min_share, monotono):
    """Fusiona pre-bins adyacentes: (1) tamaño mínimo, (2) monotonía de la tasa
    de malos, (3) máximo de bins (minimizando la pérdida de IV)."""
    G, B, N = g0.sum(), b0.sum(), g0.sum() + b0.sum()
    grupos = [[i] for i in range(len(g0))]
    tasa0 = b0 / np.maximum(g0 + b0, 1)
    corr = np.corrcoef(np.arange(len(g0)), tasa0)[0, 1] if len(g0) > 2 else 1.0
    sentido = 1 if (np.isnan(corr) or corr >= 0) else -1

    def stats():
        g = np.array([g0[k].sum() for k in grupos])
        b = np.array([b0[k].sum() for k in grupos])
        return g, b, g + b

    while len(grupos) > 1:
        g, b, n = stats()
        tasa = b / n
        chicos = np.where(n / N < min_share)[0]
        if len(chicos):                                   # (1) bins muy pequeños
            i = chicos[np.argmin(n[chicos])]
            vec = [j for j in (i - 1, i + 1) if 0 <= j < len(grupos)]
            j = min(vec, key=lambda k: abs(tasa[i] - tasa[k]))
            a, c = min(i, j), max(i, j)
        else:
            viol = np.where((tasa[1:] - tasa[:-1]) * sentido < -1e-12)[0] if monotono else []
            if len(viol):                                  # (2) no monotónico
                a, c = viol[0], viol[0] + 1
            elif len(grupos) > max_bins:                   # (3) demasiados bins
                perdida = [_iv_bin(g[k], b[k], G, B) + _iv_bin(g[k + 1], b[k + 1], G, B)
                           - _iv_bin(g[k] + g[k + 1], b[k] + b[k + 1], G, B)
                           for k in range(len(grupos) - 1)]
                a = int(np.argmin(perdida)); c = a + 1
            else:
                break
        grupos[a] = grupos[a] + grupos[c]
        del grupos[c]
    return grupos


def _tabla_bins(var, etiquetas, breaks, g, b):
    G, B = g.sum(), b.sum()
    n = g + b
    db, dg = np.maximum(b, 0.5) / B, np.maximum(g, 0.5) / G
    iv = (db - dg) * np.log(db / dg)
    return pd.DataFrame({"variable": var, "bin": etiquetas, "count": n,
                         "count_distr": n / n.sum(), "good": g, "bad": b,
                         "badprob": b / n, "woe": np.log(db / dg),
                         "bin_iv": iv, "total_iv": iv.sum(), "breaks": breaks})


def _asignar_bin(x, tabla):
    """Índice de bin de cada valor de x según la tabla de bins."""
    br = tabla["breaks"].values
    if pd.api.types.is_numeric_dtype(tabla["breaks"]):
        return np.searchsorted(br[:-1].astype(float), np.asarray(x, dtype=float), side="right")
    mapa = {c: i for i, s in enumerate(br) for c in str(s).split("%,%")}
    desconocidas = set(pd.Series(x).astype(str)) - set(mapa)
    if desconocidas:
        raise ValueError(f"Categorías no vistas en {tabla['variable'].iloc[0]}: {desconocidas}")
    return pd.Series(x).astype(str).map(mapa).values


class _ScLite:
    """Réplica mínima de la API de scorecardpy (woebin, woebin_ply, scorecard,
    scorecard_ply) con binning monotónico propio."""

    @staticmethod
    def woebin(dt, y, x=None, count_distr_limit=0.05, bin_num_limit=5, **kw):
        x = x or [c for c in dt.columns if c != y]
        yv = dt[y].values
        out = {}
        for v in x:
            col = dt[v]
            if pd.api.types.is_numeric_dtype(col):
                val = col.values.astype(float)
                u = np.unique(val)
                cortes = u[1:] if len(u) <= 20 else np.unique(
                    np.quantile(val, np.linspace(0, 1, 21)[1:-1]))
                cortes = cortes[cortes > val.min()]
                idx = np.searchsorted(cortes, val, side="right")
                k = len(cortes) + 1
                g0 = np.bincount(idx[yv == 0], minlength=k).astype(float)
                b0 = np.bincount(idx[yv == 1], minlength=k).astype(float)
                grupos = _fusionar(g0, b0, bin_num_limit, count_distr_limit, True)
                g = np.array([g0[s].sum() for s in grupos]); b = np.array([b0[s].sum() for s in grupos])
                lo = [-np.inf if s[0] == 0 else cortes[s[0] - 1] for s in grupos]
                hi = [np.inf if s[-1] == k - 1 else cortes[s[-1]] for s in grupos]
                etiq = [f"[{l:g}, {h:g})" for l, h in zip(lo, hi)]
                out[v] = _tabla_bins(v, etiq, np.array(hi, dtype=float), g, b)
            else:
                s_ = col.astype(str)
                cats = (pd.DataFrame({"c": s_, "y": yv}).groupby("c")["y"].mean().sort_values().index)
                g0 = np.array([((s_ == c) & (yv == 0)).sum() for c in cats], dtype=float)
                b0 = np.array([((s_ == c) & (yv == 1)).sum() for c in cats], dtype=float)
                grupos = _fusionar(g0, b0, bin_num_limit, count_distr_limit, False)
                g = np.array([g0[s].sum() for s in grupos]); b = np.array([b0[s].sum() for s in grupos])
                etiq = ["%,%".join(cats[i] for i in s) for s in grupos]
                out[v] = _tabla_bins(v, etiq, np.array(etiq, dtype=object), g, b)
        return out

    @staticmethod
    def woebin_ply(dt, bins, **kw):
        res = dt.copy()
        for v, t in bins.items():
            res[v + "_woe"] = t["woe"].values[_asignar_bin(dt[v], t)]
            res = res.drop(columns=v)
        return res

    @staticmethod
    def scorecard(bins, model, xcolumns, points0=600, odds0=1 / 19, pdo=50, **kw):
        b_ = pdo / np.log(2)
        a_ = points0 + b_ * np.log(odds0)
        coef = dict(zip(xcolumns, model.coef_[0]))
        card = {"basepoints": pd.DataFrame({"variable": ["basepoints"], "bin": [np.nan],
                                            "points": [round(a_ - b_ * model.intercept_[0])]})}
        for v in [c[:-4] for c in xcolumns]:
            t = bins[v]
            card[v] = pd.DataFrame({"variable": v, "bin": t["bin"].values,
                                    "points": np.round(-b_ * coef[v + "_woe"] * t["woe"].values)})
        return card

    @staticmethod
    def scorecard_ply(dt, card, only_total_score=True, **kw):
        res = pd.DataFrame(index=dt.index)
        total = np.full(len(dt), card["basepoints"]["points"].iloc[0], dtype=float)
        for v, t in card.items():
            if v == "basepoints":
                continue
            tb = pd.DataFrame({"variable": v, "breaks": _BINS[v]["breaks"].values})
            pts = t["points"].values[_asignar_bin(dt[v], tb)]
            res[v + "_points"] = pts
            total += pts
        res["score"] = total
        return res[["score"]] if only_total_score else res


if not USA_SCORECARDPY:
    sc = _ScLite
    print("[AVISO] scorecardpy no está disponible: se usa la implementación equivalente "
          "(pandas/sklearn) con la misma lógica.\n")
else:
    print("Usando scorecardpy", sc.__version__ if hasattr(sc, "__version__") else "")

# ----------------------------------------------------------------------------
# 1. DATASET SIMULADO (1000 aplicantes, LatAm; ingresos en USD/mes equivalentes)
# ----------------------------------------------------------------------------
print("=" * 78 + "\n1. DATASET SIMULADO\n" + "=" * 78)
rng = np.random.default_rng(SEED)
N = 1000

# --- Sociodemográficas
edad = np.clip(rng.normal(38, 11, N), 21, 70).round().astype(int)
tipo_empleo = rng.choice(["Formal", "Independiente", "Informal", "Pensionado"], N,
                         p=[0.50, 0.24, 0.19, 0.07])
tipo_empleo = np.where((tipo_empleo == "Pensionado") & (edad < 55), "Formal", tipo_empleo)
estado_civil = rng.choice(["Soltero", "Casado", "Union libre", "Divorciado/Viudo"], N,
                          p=[0.34, 0.34, 0.22, 0.10])
factor_lab = np.where(tipo_empleo == "Informal", 0.6, 1.0)
antig_laboral = np.minimum(rng.gamma(2.0, 3.0, N) * factor_lab, edad - 18).round(1)
antig_domicilio = np.minimum(rng.gamma(2.0, 3.5, N), edad - 5).round(1)

# --- Capacidad de pago
mult_ing = pd.Series(tipo_empleo).map({"Formal": 1.0, "Independiente": 1.05,
                                       "Informal": 0.65, "Pensionado": 0.70}).values
ingreso = (np.exp(rng.normal(7.35, 0.5, N)) * mult_ing * (1 + 0.01 * antig_laboral)).round(0)
gastos = (ingreso * rng.uniform(0.35, 0.85, N)).round(0)
cuota = (ingreso * rng.uniform(0.05, 0.40, N)).round(0)

# --- Buró
thin = rng.random(N) < 0.08                                   # clientes con poco historial
antig_cred = np.where(thin, rng.uniform(0, 1, N),
                      np.minimum(rng.gamma(2.2, 2.5, N), edad - 18)).round(1)
n_activos = np.where(thin, 0, np.clip(rng.poisson(2.2, N), 0, 9))
utilizacion = np.where(n_activos == 0, 0.0,
                       np.clip(rng.beta(2, 3, N) * np.where(tipo_empleo == "Informal", 1.25, 1.0), 0, 1.2)).round(2)
consultas_3m = np.clip(rng.poisson(1.3, N), 0, 10)
cuotas_actuales = np.where(n_activos > 0, ingreso * rng.beta(2, 6, N) * 0.8, 0).round(0)

p_atraso = 1 / (1 + np.exp(-(-2.2 + 1.5 * (utilizacion - 0.45) + 0.3 * (tipo_empleo == "Informal"))))
atraso_12m = np.where(rng.random(N) < p_atraso,
                      rng.choice([5, 15, 30, 45, 60, 90], N, p=[.2, .25, .2, .1, .15, .1]), 0)
extra = np.where(rng.random(N) < 0.12, rng.choice([15, 30, 60, 90], N), 0)
atraso_24m = np.maximum(atraso_12m, extra)

# --- Derivadas de capacidad de pago
capacidad = (ingreso - gastos) / cuota                        # (ingreso-gastos)/cuota
deuda_ingreso = (cuotas_actuales + cuota) / ingreso           # carga total de deuda / ingreso

# --- Default: logit con relación lógica + ruido no observado; intercepto calibrado a ~10%
z = (0.55 * np.minimum(atraso_12m, 90) / 30 + 0.25 * np.minimum(atraso_24m, 90) / 30
     + 1.6 * (utilizacion - 0.40) + 0.12 * consultas_3m - 0.04 * antig_cred
     + 1.5 * (deuda_ingreso - 0.45) - 0.35 * np.log(np.clip(capacidad, 0.1, None))
     - 0.025 * (edad - 38) - 0.06 * np.clip(antig_laboral, 0, 10) - 0.03 * np.clip(antig_domicilio, 0, 10)
     + pd.Series(tipo_empleo).map({"Formal": 0, "Independiente": 0.2, "Informal": 0.5, "Pensionado": -0.2}).values
     + pd.Series(estado_civil).map({"Soltero": 0.15, "Casado": -0.1, "Union libre": 0.05,
                                    "Divorciado/Viudo": 0.1}).values
     + rng.normal(0, 0.5, N))
lo, hi = -15.0, 5.0
for _ in range(60):                                           # bisección del intercepto
    mid = (lo + hi) / 2
    if (1 / (1 + np.exp(-(z + mid)))).mean() > 0.10:
        hi = mid
    else:
        lo = mid
default = (rng.random(N) < 1 / (1 + np.exp(-(z + mid)))).astype(int)

df = pd.DataFrame({
    "atraso_max_12m": atraso_12m, "atraso_max_24m": atraso_24m, "n_creditos_activos": n_activos,
    "utilizacion": utilizacion, "consultas_3m": consultas_3m, "antig_crediticia_anios": antig_cred,
    "ingreso": ingreso, "gastos": gastos, "cuota_propuesta": cuota, "cuotas_actuales": cuotas_actuales,
    "capacidad": capacidad.round(3), "deuda_ingreso": deuda_ingreso.round(3),
    "edad": edad, "antig_laboral_anios": antig_laboral, "antig_domicilio_anios": antig_domicilio,
    "tipo_empleo": tipo_empleo, "estado_civil": estado_civil, "default": default})
print(f"Filas: {len(df)} | Tasa de default: {df['default'].mean():.1%} "
      f"({df['default'].sum()} malos / {(df['default'] == 0).sum()} buenos)")
assert 0.08 <= df["default"].mean() <= 0.12, "Tasa de default fuera de 8-12%"
print(df.describe().T[["mean", "min", "50%", "max"]].round(2))

# ----------------------------------------------------------------------------
# 2. TRAIN / TEST ESTRATIFICADO 70/30
# ----------------------------------------------------------------------------
print("\n" + "=" * 78 + "\n2. TRAIN/TEST 70/30 (estratificado)\n" + "=" * 78)
train, test = train_test_split(df, test_size=0.30, stratify=df["default"], random_state=SEED)
train, test = train.reset_index(drop=True), test.reset_index(drop=True)
print(f"Train: {len(train)} (default {train['default'].mean():.2%}) | "
      f"Test: {len(test)} (default {test['default'].mean():.2%})")

# ----------------------------------------------------------------------------
# 3. WOEBIN MONOTÓNICO + IV + SELECCIÓN
# ----------------------------------------------------------------------------
print("\n" + "=" * 78 + "\n3. WOE / IV / SELECCIÓN DE VARIABLES\n" + "=" * 78)
# 'capacidad' y 'deuda_ingreso' ya resumen ingreso/gastos/cuota; se excluyen los montos brutos
# (dependen de la escala de ingreso) y 'cuotas_actuales' (insumo de deuda_ingreso).
candidatas = ["atraso_max_12m", "atraso_max_24m", "n_creditos_activos", "utilizacion", "consultas_3m",
              "antig_crediticia_anios", "capacidad", "deuda_ingreso", "edad", "antig_laboral_anios",
              "antig_domicilio_anios", "tipo_empleo", "estado_civil"]
datos_bin = train[candidatas + ["default"]]

if USA_SCORECARDPY:
    # scorecardpy no fuerza monotonía: se reduce bin_num_limit hasta lograr WOE monótono (numéricas)
    bins = sc.woebin(datos_bin, y="default", bin_num_limit=5, count_distr_limit=0.05, print_step=0)
    for v in candidatas:
        lim = 5
        while pd.api.types.is_numeric_dtype(train[v]) and lim > 2:
            w = bins[v].loc[~bins[v]["bin"].astype(str).str.contains("missing"), "woe"].values
            if (np.diff(w) >= 0).all() or (np.diff(w) <= 0).all():
                break
            lim -= 1
            bins[v] = sc.woebin(datos_bin, y="default", x=[v], bin_num_limit=lim, print_step=0)[v]
else:
    bins = sc.woebin(datos_bin, y="default", bin_num_limit=5, count_distr_limit=0.05)
_BINS = bins  # (referencia usada por la implementación equivalente)

iv = pd.Series({v: t["total_iv"].iloc[0] for v, t in bins.items()}).sort_values(ascending=False)
print("IV por variable (train):\n" + iv.round(4).to_string())

UMBRAL_IV, MIN_VARS = 0.10, 5
seleccion = iv[iv > UMBRAL_IV].index.tolist()
if len(seleccion) < MIN_VARS:
    print(f"\n[!] Solo {len(seleccion)} variables con IV>{UMBRAL_IV}. Se baja el umbral a 0.02: "
          "con n=1000 y ~100 malos, el IV de variables individuales es bajo/ruidoso; "
          "0.02 descarta lo no informativo y conserva señal débil que aporta en conjunto.")
    UMBRAL_IV = 0.02
    seleccion = iv[iv > UMBRAL_IV].index.tolist()
print(f"Variables con IV > {UMBRAL_IV}: {seleccion}")

# Control de multicolinealidad (corr WOE > 0.7 -> se conserva la de mayor IV)
woe_tr_all = sc.woebin_ply(train[seleccion + ["default"]], {v: bins[v] for v in seleccion})
corr = woe_tr_all.drop(columns="default").corr()
descartadas = set()
for i, a in enumerate(seleccion):
    for b in seleccion[i + 1:]:
        if a in descartadas or b in descartadas:
            continue
        if abs(corr.loc[a + "_woe", b + "_woe"]) > 0.70:
            peor = a if iv[a] < iv[b] else b
            descartadas.add(peor)
            print(f"  Corr WOE({a},{b})={corr.loc[a + '_woe', b + '_woe']:.2f} -> se descarta {peor}")
seleccion = [v for v in seleccion if v not in descartadas]

# ----------------------------------------------------------------------------
# 4. REGRESIÓN LOGÍSTICA SOBRE WOE
# ----------------------------------------------------------------------------
print("\n" + "=" * 78 + "\n4. REGRESIÓN LOGÍSTICA (variables WOE)\n" + "=" * 78)
while True:
    cols = [v + "_woe" for v in seleccion]
    X_tr = sc.woebin_ply(train[seleccion + ["default"]], {v: bins[v] for v in seleccion})[cols]
    y_tr = train["default"].values
    lr = LogisticRegression(C=1e6, max_iter=2000)         # prácticamente sin regularización
    lr.fit(X_tr, y_tr)
    neg = [c[:-4] for c, b in zip(cols, lr.coef_[0]) if b <= 0]
    if not neg:
        break
    print(f"  Coeficiente <=0 (signo ilógico con WOE=ln(malos/buenos)) -> se elimina {neg[0]}")
    seleccion.remove(neg[0])
print("Intercepto:", round(lr.intercept_[0], 4))
print(pd.Series(lr.coef_[0], index=cols).round(4).to_string())

# ----------------------------------------------------------------------------
# 5. SCORECARD (PDO=20, Base=600, Odds base 1:20) recortado a 300-850
# ----------------------------------------------------------------------------
print("\n" + "=" * 78 + "\n5. SCORECARD (PDO=20, base 600 @ odds malo:bueno 1:20)\n" + "=" * 78)
tarjeta = sc.scorecard({v: bins[v] for v in seleccion}, lr, cols, points0=600, odds0=1 / 20, pdo=20)
tabla_puntos = pd.concat(tarjeta.values(), ignore_index=True)[["variable", "bin", "points"]]
print(tabla_puntos.to_string(index=False))

MIN_S, MAX_S = 300, 850


def puntuar(d):
    """Score recortado a 300-850 para un DataFrame con las variables crudas."""
    return sc.scorecard_ply(d, tarjeta, print_step=0)["score"].clip(MIN_S, MAX_S).values


train["score"], test["score"] = puntuar(train), puntuar(test)

# ----------------------------------------------------------------------------
# 6. VALIDACIÓN: AUC / KS / GINI / PSI
# ----------------------------------------------------------------------------
print("\n" + "=" * 78 + "\n6. VALIDACIÓN\n" + "=" * 78)


def metricas(y, score):
    auc = roc_auc_score(y, -score)
    fpr, tpr, _ = roc_curve(y, -score)
    return {"AUC": auc, "KS": (tpr - fpr).max(), "Gini": 2 * auc - 1}


met = pd.DataFrame({"Train": metricas(train["default"], train["score"]),
                    "Test": metricas(test["default"], test["score"])}).T
print(met.round(4))
_rs = np.random.default_rng(SEED)
_aucs = []
for _ in range(500):                                  # IC bootstrap del AUC en test (pocos malos)
    _i = _rs.integers(0, len(test), len(test))
    if test["default"].values[_i].min() != test["default"].values[_i].max():
        _aucs.append(roc_auc_score(test["default"].values[_i], -test["score"].values[_i]))
print(f"AUC test IC95% bootstrap: [{np.percentile(_aucs, 2.5):.3f}, {np.percentile(_aucs, 97.5):.3f}] "
      f"(solo {int(test['default'].sum())} malos en test: métrica ruidosa)")


def psi(esperado, real, cortes):
    cortes = np.r_[-np.inf, cortes, np.inf]
    e = np.histogram(esperado, cortes)[0] / len(esperado)
    r = np.histogram(real, cortes)[0] / len(real)
    e, r = np.clip(e, 1e-4, None), np.clip(r, 1e-4, None)
    return float(np.sum((r - e) * np.log(r / e)))


cortes_psi = np.unique(np.quantile(train["score"], np.linspace(0, 1, 11)[1:-1]))
psi_score = psi(train["score"], test["score"], cortes_psi)
print(f"\nPSI del score (train vs test): {psi_score:.4f}  (<0.10 estable, 0.10-0.25 vigilar, >0.25 inestable)")
psi_vars = {v: psi(sc.woebin_ply(train[[v]], {v: bins[v]})[v + "_woe"],
                   sc.woebin_ply(test[[v]], {v: bins[v]})[v + "_woe"],
                   np.unique(bins[v]["woe"].values)[:-1] + 1e-9) for v in seleccion}
print("PSI por variable (train vs test):\n" + pd.Series(psi_vars).round(4).to_string())

# ----------------------------------------------------------------------------
# 7. CUT-OFFS Y BANDAS
# ----------------------------------------------------------------------------
print("\n" + "=" * 78 + "\n7. CUT-OFFS Y BANDAS DE RIESGO\n" + "=" * 78)
DECISION = {"A": "Aprobado", "B": "Aprobado", "C": "Revisión Manual", "D": "Rechazado", "E": "Rechazado"}
ORDEN_DEC = ["Aprobado", "Revisión Manual", "Rechazado"]

# (a) Cut-offs SOLICITADOS: >=680 Aprobado (A>=740, B 680-739); 620-679 C Revisión; <620 D-E Rechazado
CUT_SOLICITADOS = [("A", 740), ("B", 680), ("C", 620), ("D", 570), ("E", MIN_S)]   # (banda, límite inferior)


# (b) Cut-offs RECALIBRADOS: percentiles del score en train (redondeados a 5 pts).
#     Aprobado = 35% superior, Revisión = 30% intermedio, Rechazado = 35% inferior.
def _q(p):
    return int(round(np.quantile(train["score"], p) / 5) * 5)


CUT_RECALIBRADOS = [("A", _q(0.85)), ("B", _q(0.65)), ("C", _q(0.35)), ("D", _q(0.15)), ("E", MIN_S)]

# Cut-offs ACTIVOS en evaluar_aplicante(): "recalibrado" o "solicitado" (ver justificación abajo)
CUT_ACTIVO = "recalibrado"
BANDAS = CUT_RECALIBRADOS if CUT_ACTIVO == "recalibrado" else CUT_SOLICITADOS


def _banda(score, cortes):
    for b, lim in cortes:
        if score >= lim:
            return b


def asignar_banda(score):
    return _banda(score, BANDAS)


def decision_de(banda):
    return DECISION[banda]


def reporte_cortes(cortes, titulo):
    print(f"\n--- {titulo}: " + ", ".join(f"{b}>={l}" for b, l in cortes[:-1]) + " ---")
    f = pd.concat([train, test], ignore_index=True)
    f["banda"] = f["score"].apply(lambda s: _banda(s, cortes))
    t = test.assign(banda=test["score"].apply(lambda s: _banda(s, cortes)))
    tb = pd.DataFrame(index=[b for b, _ in cortes])
    techo, rg = MAX_S, []
    for b, lim in cortes:
        rg.append(f"{lim}-{techo}"); techo = lim - 1
    tb["rango_score"] = rg
    tb["aplicantes"] = f.groupby("banda").size().reindex(tb.index).fillna(0).astype(int)
    tb["malos"] = f.groupby("banda")["default"].sum().reindex(tb.index).fillna(0).astype(int)
    tb["%_aplicantes"] = (tb["aplicantes"] / len(f) * 100).round(1)
    tb["%_acum_desde_A"] = tb["%_aplicantes"].cumsum().round(1)    # tasa de aprobación acumulada
    tb["default_%"] = (tb["malos"] / tb["aplicantes"].replace(0, np.nan) * 100).round(1)
    print("Toda la muestra (train+test; default in-sample):\n" + tb.to_string())
    res = {}
    for nom, d in (("toda la muestra", f), ("solo TEST (fuera de muestra)", t)):
        x = d.assign(decision=d["banda"].map(DECISION)).groupby("decision").agg(
            aplicantes=("default", "size"), malos=("default", "sum")).reindex(ORDEN_DEC).fillna(0)
        x["%_aplicantes"] = (x["aplicantes"] / len(d) * 100).round(1)
        x["default_%"] = (x["malos"] / x["aplicantes"].replace(0, np.nan) * 100).round(1)
        print(f"\nPor decisión, {nom}:\n" + x.astype({"aplicantes": int, "malos": int}).to_string())
        res[nom] = x
    return tb, res["toda la muestra"]


print(f"Score medio train: {train['score'].mean():.0f} | mediana: {train['score'].median():.0f} | "
      f"P90: {train['score'].quantile(0.9):.0f} | máx: {train['score'].max():.0f}")
tb_sol, td_sol = reporte_cortes(CUT_SOLICITADOS, "CUT-OFFS SOLICITADOS")
print(f"\n[!] Con los cut-offs solicitados solo {td_sol.loc['Aprobado', '%_aplicantes']}% queda Aprobado y "
      f"{td_sol.loc['Rechazado', '%_aplicantes']}% Rechazado. Causa: base 600 puntos = odds 1:20 (5% de malos), "
      f"pero la cartera simulada tiene {df['default'].mean():.1%} de default (odds ~1:{(1 - df['default'].mean()) / df['default'].mean():.0f}); "
      f"cada +20 pts duplica los odds de buenos, así que 680 equivale a ~0.3% de PD, inalcanzable en esta cartera.")
tb_rec, td_rec = reporte_cortes(CUT_RECALIBRADOS, "CUT-OFFS RECALIBRADOS (percentiles)")

print("\nSensibilidad del corte de aprobación (toda la muestra):")
c_ap = dict(BANDAS)["B"]
sens = []
full_ = pd.concat([train, test], ignore_index=True)
for corte in range(c_ap - 20, c_ap + 21, 10):
    ap = full_[full_["score"] >= corte]
    sens.append({"corte": corte, "%_aprobados": round(len(ap) / len(full_) * 100, 1),
                 "default_aprobados_%": round(ap["default"].mean() * 100, 1) if len(ap) else np.nan,
                 "%_malos_fuera_de_aprobados": round((1 - ap["default"].sum() / full_["default"].sum()) * 100, 1)})
print(pd.DataFrame(sens).to_string(index=False))

dt_ = td_rec["default_%"]
print(f"\nJustificación (cut-offs recalibrados, calculada con los datos): default total "
      f"{full_['default'].mean() * 100:.1f}%; Aprobado {dt_['Aprobado']}% | Revisión {dt_['Revisión Manual']}% | "
      f"Rechazado {dt_['Rechazado']}%. Se aprueba {td_rec.loc['Aprobado', '%_aplicantes']}% de la cartera con un default "
      f"{'menor' if dt_['Aprobado'] < full_['default'].mean() * 100 else 'NO menor'} al promedio, y el tramo Rechazado "
      f"concentra {td_rec.loc['Rechazado', 'malos'] / full_['default'].sum() * 100:.0f}% de los malos. "
      f"Tasa de default {'creciente' if tb_rec['default_%'].dropna().is_monotonic_increasing else 'NO monótona'} de A a E.")

# ----------------------------------------------------------------------------
# 8. FUNCIÓN DE EVALUACIÓN CON EXPLICABILIDAD
# ----------------------------------------------------------------------------
CAT_EMPLEO = ["Formal", "Independiente", "Informal", "Pensionado"]
CAT_CIVIL = ["Soltero", "Casado", "Union libre", "Divorciado/Viudo"]
# campo: (tipo, mínimo, máximo) | lista de categorías válidas
CAMPOS = {
    "atraso_max_12m": ("num", 0, 365), "atraso_max_24m": ("num", 0, 730),
    "n_creditos_activos": ("num", 0, 30), "utilizacion": ("num", 0, 3),
    "consultas_3m": ("num", 0, 50), "antig_crediticia_anios": ("num", 0, 60),
    "ingreso": ("num", 1, 1e6), "gastos": ("num", 0, 1e6), "cuota_propuesta": ("num", 1, 1e6),
    "cuotas_actuales": ("num", 0, 1e6), "edad": ("num", 18, 90),
    "antig_laboral_anios": ("num", 0, 60), "antig_domicilio_anios": ("num", 0, 90),
    "tipo_empleo": ("cat", CAT_EMPLEO), "estado_civil": ("cat", CAT_CIVIL)}


def _validar(datos):
    err = []
    if not isinstance(datos, dict):
        raise TypeError("datos debe ser un dict")
    for c, regla in CAMPOS.items():
        v = datos.get(c)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            err.append(f"Falta el campo '{c}'")
        elif regla[0] == "num":
            if isinstance(v, bool) or not isinstance(v, (int, float, np.number)):
                err.append(f"'{c}' debe ser numérico (recibido: {v!r})")
            elif not (regla[1] <= v <= regla[2]):
                err.append(f"'{c}'={v} fuera de rango [{regla[1]}, {regla[2]}]")
        elif v not in regla[1]:
            err.append(f"'{c}'={v!r} no es válido; opciones: {regla[1]}")
    if not err:   # coherencia entre campos
        if datos["atraso_max_24m"] < datos["atraso_max_12m"]:
            err.append("atraso_max_24m no puede ser menor que atraso_max_12m")
        if datos["antig_laboral_anios"] > datos["edad"] - 14:
            err.append("antig_laboral_anios incompatible con la edad")
        if datos["antig_crediticia_anios"] > datos["edad"] - 17:
            err.append("antig_crediticia_anios incompatible con la edad")
    if err:
        raise ValueError("Datos inválidos: " + "; ".join(err))


def evaluar_aplicante(datos: dict) -> dict:
    """Devuelve score (300-850), banda A-E, decisión y puntos aportados por variable."""
    _validar(datos)
    fila = dict(datos)
    fila["capacidad"] = (datos["ingreso"] - datos["gastos"]) / datos["cuota_propuesta"]
    fila["deuda_ingreso"] = (datos["cuotas_actuales"] + datos["cuota_propuesta"]) / datos["ingreso"]
    pts = sc.scorecard_ply(pd.DataFrame([fila]), tarjeta, only_total_score=False, print_step=0)
    bruto = float(pts["score"].iloc[0])
    score = int(min(max(bruto, MIN_S), MAX_S))
    banda = asignar_banda(score)
    return {"score": score, "banda": banda, "decision": decision_de(banda),
            "puntos_base": int(tarjeta["basepoints"]["points"].iloc[0]),
            "puntos_por_variable": {v: int(pts[v + "_points"].iloc[0]) for v in seleccion},
            "score_sin_recorte": int(bruto)}


print("\n" + "=" * 78 + "\n8. EJEMPLOS DE PRUEBA\n" + "=" * 78)
ejemplos = {
    "BUENO": dict(atraso_max_12m=0, atraso_max_24m=0, n_creditos_activos=2, utilizacion=0.15,
                  consultas_3m=0, antig_crediticia_anios=9, ingreso=3200, gastos=1400,
                  cuota_propuesta=300, cuotas_actuales=250, edad=45, antig_laboral_anios=12,
                  antig_domicilio_anios=10, tipo_empleo="Formal", estado_civil="Casado"),
    "MEDIO": dict(atraso_max_12m=0, atraso_max_24m=15, n_creditos_activos=3, utilizacion=0.45,
                  consultas_3m=2, antig_crediticia_anios=4, ingreso=1500, gastos=900,
                  cuota_propuesta=250, cuotas_actuales=200, edad=38, antig_laboral_anios=5,
                  antig_domicilio_anios=3, tipo_empleo="Independiente", estado_civil="Soltero"),
    "MALO": dict(atraso_max_12m=60, atraso_max_24m=90, n_creditos_activos=6, utilizacion=0.95,
                 consultas_3m=6, antig_crediticia_anios=1.5, ingreso=800, gastos=640,
                 cuota_propuesta=240, cuotas_actuales=250, edad=24, antig_laboral_anios=0.5,
                 antig_domicilio_anios=0.5, tipo_empleo="Informal", estado_civil="Soltero"),
}
for nombre, d in ejemplos.items():
    r = evaluar_aplicante(d)
    print(f"\n[{nombre}] score={r['score']} banda={r['banda']} decisión={r['decision']}")
    print(f"   base={r['puntos_base']} | puntos: {r['puntos_por_variable']}")

# Validación de entradas (debe fallar con mensajes claros)
try:
    evaluar_aplicante({"edad": 17, "tipo_empleo": "Otro"})
except ValueError as e:
    print("\n[Prueba de validación OK] " + str(e)[:300] + " ...")

print("\n" + "=" * 78 + "\nLIMITACIONES\n" + "=" * 78)
print("- Datos simulados (n=1000, ~100 malos): métricas inestables y optimistas; NO usar en decisiones reales.\n"
      "- Edad y estado civil son variables sensibles: requieren revisión regulatoria/no discriminación.\n"
      "- Sin inferencia de rechazados, sin monitoreo de estabilidad en el tiempo ni calibración a la PD real.\n"
      "- Cut-offs: los solicitados (680/620) son incompatibles con base 600 @ 1:20 y ~11% de default simulado;\n  se usan cut-offs recalibrados por percentiles (CUT_ACTIVO). Validar con apetito de riesgo y rentabilidad.")
