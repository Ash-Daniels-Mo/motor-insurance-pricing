"""GLM and gradient-boosting frequency / severity models."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor, GammaRegressor, TweedieRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, OneHotEncoder, StandardScaler

SEED = 42
GLM_ALPHA = 1e-4
BOOST_FEATURES = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "VehBrand", "VehGas", "Area", "Density", "Region"]


def glm_preprocessor(train):
    """Bin edges / caps are learned from the training data only (fit happens on train)."""
    bm_cap = float(train["BonusMalus"].quantile(0.995))
    ohe = lambda: OneHotEncoder(handle_unknown="ignore", drop="first")
    return ColumnTransformer([
        ("drivage", KBinsDiscretizer(n_bins=10, encode="onehot-dense", strategy="quantile", quantile_method="averaged_inverted_cdf"), ["DrivAge"]),
        ("vehage", KBinsDiscretizer(n_bins=6, encode="onehot-dense", strategy="quantile", quantile_method="averaged_inverted_cdf"), ["VehAge"]),
        ("logdens", make_pipeline(FunctionTransformer(np.log, feature_names_out="one-to-one"), StandardScaler()), ["Density"]),
        ("bonus", make_pipeline(FunctionTransformer(lambda x, c=bm_cap: np.minimum(x, c), feature_names_out="one-to-one"), StandardScaler()), ["BonusMalus"]),
        ("power", make_pipeline(FunctionTransformer(lambda x: np.minimum(x, 9), feature_names_out="one-to-one"), ohe()), ["VehPower"]),
        ("cats", ohe(), ["Area", "Region", "VehBrand", "VehGas"]),
    ])


def freq_target(d):
    return d["ClaimNb"].to_numpy() / d["Exposure"].to_numpy(), d["Exposure"].to_numpy()


def sev_subset(d):
    s = d[(d.ClaimAmount > 0) & (d.ClaimNb > 0)]
    return s, (s["ClaimAmount"] / s["ClaimNb"]).to_numpy(), s["ClaimNb"].to_numpy()


def fit_glm_freq(train, alpha=GLM_ALPHA):
    y, w = freq_target(train)
    m = make_pipeline(glm_preprocessor(train), PoissonRegressor(alpha=alpha, solver="newton-cholesky", max_iter=300))
    return m.fit(train, y, poissonregressor__sample_weight=w)


def fit_glm_sev(train, alpha=GLM_ALPHA, cap=None):
    s, y, w = sev_subset(train)
    if cap is not None:
        y = np.minimum(y, cap)
    m = make_pipeline(glm_preprocessor(train), GammaRegressor(alpha=alpha, solver="newton-cholesky", max_iter=300))
    return m.fit(s, y, gammaregressor__sample_weight=w)


def _hgb(loss, seed=SEED):
    return HistGradientBoostingRegressor(loss=loss, categorical_features="from_dtype", learning_rate=0.05,
        max_iter=1000, max_leaf_nodes=16, min_samples_leaf=200, l2_regularization=1.0,
        early_stopping=True, n_iter_no_change=20, validation_fraction=0.15, random_state=seed)


def fit_hgb_freq(train, seed=SEED):
    y, w = freq_target(train)
    return _hgb("poisson", seed).fit(train[BOOST_FEATURES], y, sample_weight=w)


def fit_hgb_sev(train, seed=SEED, cap=None):
    s, y, w = sev_subset(train)
    if cap is not None:
        y = np.minimum(y, cap)
    return _hgb("gamma", seed).fit(s[BOOST_FEATURES], y, sample_weight=w)


def fit_tweedie_glm(train, power=1.9, alpha=GLM_ALPHA):
    y = train["ClaimAmount"].to_numpy() / train["Exposure"].to_numpy()
    m = make_pipeline(glm_preprocessor(train), TweedieRegressor(power=power, alpha=alpha, link="log", solver="newton-cholesky", max_iter=300))
    return m.fit(train, y, tweedieregressor__sample_weight=train["Exposure"].to_numpy())


def predict(model, d, boost=False):
    return model.predict(d[BOOST_FEATURES] if boost else d)
