"""
Veri bilimi pipeline modülü: üniversite bölümleri, yapay zeka maruziyeti ve başlangıç maaşı.

Tüm fonksiyonlar saf (pure) fonksiyonlardır: girdiyi değiştirmez, ekrana yazmaz,
grafik çizmez ve sabit rastgele tohum (RANDOM_SEED) ile deterministiktir.
Ham CSV'den metriklere kadar tüm akış ``run_pipeline`` ile çalıştırılabilir.
"""

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import (
    RepeatedKFold,
    RepeatedStratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42
TEST_SIZE = 0.2
MIN_ROWS = 20
CV_SPLITS = 5
CV_REPEATS = 10

TARGET_REGRESSION = "median_starting_salary"
TARGET_CLASSIFICATION = "salary_category"
FEATURE_COLS = [
    "ai_exposure",
    "ai_exposure_language",
    "ai_exposure_image",
    "n_occupations",
]
CLUSTER_COLS = ["ai_exposure_percentile", TARGET_REGRESSION]
REQUIRED_COLS = [
    "field_of_study",
    "broad_field_short",
    TARGET_REGRESSION,
    "ai_exposure",
    "ai_exposure_percentile",
    "ai_exposure_language",
    "ai_exposure_image",
    "n_occupations",
]


# --------------------------------------------------------------------------
# Veri yükleme, özet, temizleme, özellik mühendisliği
# --------------------------------------------------------------------------
def load_data(filepath: str) -> pd.DataFrame:
    """CSV dosyasını okuyup DataFrame döndürür; dosya yoksa FileNotFoundError."""
    return pd.read_csv(filepath, dtype={"cip4": str, "soc": str})


def initial_summary(df: pd.DataFrame) -> dict:
    """Veri setinin boyut, tür, eksik değer ve tekrar sayısını özetler."""
    n_rows = len(df)
    missing = df.isnull().sum()
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": missing.to_dict(),
        "missing_share": (missing / n_rows if n_rows else missing).round(4).to_dict(),
        "n_duplicates": int(df.duplicated().sum()),
        "numeric_summary": df.describe().round(2).to_dict(),
    }


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Veriyi temizler (girdiyi değiştirmez).

    1. Tamamen aynı satırları kaldırır.
    2. Hedef değişkeni (maaş) ya da ``ai_exposure`` eksik olan satırları düşürür.
    3. Yalnızca modelde kullanılan sayısal özelliklerdeki eksikleri medyanla doldurur.
       ``median_salary_4yr`` modelde kullanılmadığı için UYDURULMAZ, eksik kalır.
    """
    out = df.drop_duplicates().copy()
    out = out.dropna(subset=[TARGET_REGRESSION, "ai_exposure"])
    for col in FEATURE_COLS + ["ai_exposure_percentile"]:
        if col in out.columns and out[col].isnull().any():
            out[col] = out[col].fillna(out[col].median())
    return out.reset_index(drop=True)


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Yeni özellikler türetir (hedef değişkenden TÜRETİLEN özellik eklenmez).

    - salary_category: maaş >= veri medyanı ise 1, değilse 0 (sınıflandırma hedefi)
    - high_exposure: ai_exposure_percentile >= 50 ise 1
    - exposure_gap: dil maruziyeti - görsel maruziyet (iki alt boyutun farkı)
    - small_sample: maaş medyanı 100'den az mezuna dayanıyorsa 1 (gürültülü)
    """
    out = df.copy()
    threshold = out[TARGET_REGRESSION].median()
    out[TARGET_CLASSIFICATION] = (out[TARGET_REGRESSION] >= threshold).astype(int)
    out["high_exposure"] = (out["ai_exposure_percentile"] >= 50).astype(int)
    out["exposure_gap"] = out["ai_exposure_language"] - out["ai_exposure_image"]
    if "n_graduates" in out.columns:
        out["small_sample"] = (out["n_graduates"] < 100).astype(int)
    return out


# --------------------------------------------------------------------------
# Yardımcı (açıklayıcı) fonksiyonlar
# --------------------------------------------------------------------------
def correlation_table(df: pd.DataFrame, cols: list, target: str) -> pd.DataFrame:
    """Her sütunun hedefle Pearson ve Spearman korelasyonunu döndürür."""
    rows = []
    for col in cols:
        rows.append(
            {
                "feature": col,
                "pearson": df[col].corr(df[target]),
                "spearman": df[col].corr(df[target], method="spearman"),
            }
        )
    return pd.DataFrame(rows).round(3)


def field_dummies(df: pd.DataFrame) -> pd.DataFrame:
    """Geniş alanları (broad_field_short) 0/1 sütunlara çevirir; ``field_`` önekiyle."""
    return pd.get_dummies(df["broad_field_short"], prefix="field", dtype=float)


def variance_inflation(df: pd.DataFrame, cols: list) -> dict:
    """Çoklu doğrusallık için VIF değerlerini (korelasyon matrisi tersi) döndürür."""
    corr = np.corrcoef(df[cols].to_numpy(dtype=float), rowvar=False)
    return dict(zip(cols, np.diag(np.linalg.inv(corr)).round(2).tolist()))


def _validate(df: pd.DataFrame, cols: list) -> None:
    """Modelleme için gerekli sütunları, satır sayısını ve eksik değerleri denetler."""
    missing_cols = [c for c in cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Eksik sütun(lar): {missing_cols}")
    if len(df) < MIN_ROWS:
        raise ValueError(f"En az {MIN_ROWS} satır gerekli, {len(df)} verildi.")
    if df[cols].isnull().any().any():
        raise ValueError("Model sütunlarında eksik değer var; önce clean_data çağırın.")


def _cv_summary(scores: dict, names: dict) -> dict:
    """cross_validate çıktısından ortalama ve std değerlerini çıkarır."""
    summary = {}
    for out_name, key in names.items():
        values = np.abs(scores[key]) if key.endswith("rmse") else scores[key]
        summary[f"cv_{out_name}_mean"] = float(np.mean(values))
        summary[f"cv_{out_name}_std"] = float(np.std(values))
    return summary


# --------------------------------------------------------------------------
# Regresyon
# --------------------------------------------------------------------------
def run_regression(df: pd.DataFrame, features: list = None) -> dict:  # pylint: disable=too-many-locals
    """
    Doğrusal regresyon ile ``median_starting_salary`` tahmini.

    Hold-out (%80/%20, sabit tohum) metriklerine ek olarak tekrarlı 5-katlı
    çapraz doğrulama ve "hep ortalamayı tahmin et" baseline'ı hesaplanır.
    Katsayılar standartlaştırılmış özelliklere aittir (1 std. sapma başına USD).
    """
    features = list(features or FEATURE_COLS)
    _validate(df, features + [TARGET_REGRESSION])
    x_data, y_data = df[features], df[TARGET_REGRESSION]

    x_train, x_test, y_train, y_test = train_test_split(
        x_data, y_data, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )
    model = make_pipeline(StandardScaler(), LinearRegression())
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    folds = RepeatedKFold(
        n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=RANDOM_SEED
    )
    scoring = {"r2": "r2", "rmse": "neg_root_mean_squared_error"}
    cv_model = cross_validate(model, x_data, y_data, cv=folds, scoring=scoring)
    cv_base = cross_validate(DummyRegressor(), x_data, y_data, cv=folds, scoring=scoring)
    linear = model.named_steps["linearregression"]

    result = {
        "features": features,
        "n_train": len(x_train),
        "n_test": len(x_test),
        "r2": float(metrics.r2_score(y_test, y_pred)),
        "rmse": float(np.sqrt(metrics.mean_squared_error(y_test, y_pred))),
        "mae": float(metrics.mean_absolute_error(y_test, y_pred)),
        "coefficients": dict(zip(features, linear.coef_.astype(float))),
        "intercept": float(linear.intercept_),
        "y_test": y_test.tolist(),
        "y_pred": y_pred.tolist(),
        "test_index": y_test.index.tolist(),
        "baseline_cv_r2_mean": float(np.mean(cv_base["test_r2"])),
        "baseline_rmse": float(np.abs(cv_base["test_rmse"]).mean()),
    }
    result.update(
        _cv_summary(cv_model, {"r2": "test_r2", "rmse": "test_rmse"})
    )
    return result


def split_r2_distribution(df: pd.DataFrame, features: list = None, n_splits: int = 200) -> list:
    """Tek bir hold-out bölmesinin ne kadar şansa bağlı olduğunu göstermek için
    farklı tohumlarla %80/%20 bölmelerde test R² değerlerini döndürür."""
    features = list(features or FEATURE_COLS)
    _validate(df, features + [TARGET_REGRESSION])
    scores = []
    for seed in range(n_splits):
        x_tr, x_te, y_tr, y_te = train_test_split(
            df[features], df[TARGET_REGRESSION], test_size=TEST_SIZE, random_state=seed
        )
        scores.append(float(LinearRegression().fit(x_tr, y_tr).score(x_te, y_te)))
    return scores


# --------------------------------------------------------------------------
# Sınıflandırma
# --------------------------------------------------------------------------
def _make_classifier(model_name: str):
    """İstenen sınıflandırıcıyı sabit tohumla oluşturur."""
    if model_name == "random_forest":
        return RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED)
    if model_name == "logistic":
        return make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
        )
    raise ValueError(f"Bilinmeyen model: {model_name}")


def run_classification(  # pylint: disable=too-many-locals
    df: pd.DataFrame, features: list = None, model_name: str = "random_forest"
) -> dict:
    """
    ``salary_category`` (medyan üstü/altı) sınıflandırması.

    Hold-out bölme sınıf oranını korur (stratify). Accuracy, F1, precision, recall,
    ROC-AUC; tekrarlı stratified CV ve çoğunluk sınıfı baseline'ı döndürülür.
    """
    features = list(features or FEATURE_COLS)
    _validate(df, features + [TARGET_CLASSIFICATION])
    x_data, y_data = df[features], df[TARGET_CLASSIFICATION]
    minority = int(y_data.value_counts().min())
    if y_data.nunique() < 2 or minority < 2:
        raise ValueError("Her sınıftan en az 2 örnek gerekli.")

    x_train, x_test, y_train, y_test = train_test_split(
        x_data, y_data, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_data
    )
    model = _make_classifier(model_name).fit(x_train, y_train)
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]

    folds = RepeatedStratifiedKFold(
        n_splits=min(CV_SPLITS, minority), n_repeats=CV_REPEATS, random_state=RANDOM_SEED
    )
    scoring = ["accuracy", "f1", "roc_auc"]
    cv_model = cross_validate(
        _make_classifier(model_name), x_data, y_data, cv=folds, scoring=scoring
    )
    cv_base = cross_validate(
        DummyClassifier(strategy="most_frequent"), x_data, y_data, cv=folds, scoring=["accuracy"]
    )

    result = {
        "model_name": model_name,
        "features": features,
        "n_test": len(x_test),
        "accuracy": float(metrics.accuracy_score(y_test, y_pred)),
        "f1": float(metrics.f1_score(y_test, y_pred, zero_division=0)),
        "precision": float(metrics.precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(metrics.recall_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(metrics.roc_auc_score(y_test, y_proba)),
        "confusion_matrix": metrics.confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
        "y_test": y_test.tolist(),
        "y_pred": y_pred.tolist(),
        "y_proba": y_proba.tolist(),
        "baseline_accuracy": float(np.mean(cv_base["test_accuracy"])),
    }
    if hasattr(model, "feature_importances_"):
        result["feature_importances"] = dict(
            zip(features, model.feature_importances_.astype(float))
        )
    result.update(
        _cv_summary(
            cv_model,
            {"accuracy": "test_accuracy", "f1": "test_f1", "roc_auc": "test_roc_auc"},
        )
    )
    return result


# --------------------------------------------------------------------------
# Kümeleme
# --------------------------------------------------------------------------
def _scaled_cluster_matrix(df: pd.DataFrame, features: list) -> tuple:
    """Kümeleme özelliklerini standartlaştırır; (matris, scaler) döndürür."""
    _validate(df, features)
    scaler = StandardScaler()
    return scaler.fit_transform(df[features]), scaler


def _fit_kmeans(x_scaled: np.ndarray, n_clusters: int, seed: int = RANDOM_SEED) -> KMeans:
    """Sabit tohumlu KMeans eğitir."""
    return KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(x_scaled)


def _gmm_bic(x_scaled: np.ndarray, n_clusters: int) -> float:
    """Aynı k için Gauss karışım modeli BIC değeri (KMeans'in BIC'i yoktur)."""
    gmm = GaussianMixture(n_components=n_clusters, random_state=RANDOM_SEED, n_init=5)
    return float(gmm.fit(x_scaled).bic(x_scaled))


def _cluster_metrics(x_scaled: np.ndarray, labels: np.ndarray, n_clusters: int) -> dict:
    """Bir kümeleme için silhouette, Calinski-Harabasz ve BIC hesaplar."""
    return {
        "silhouette": float(metrics.silhouette_score(x_scaled, labels)),
        "calinski_harabasz": float(metrics.calinski_harabasz_score(x_scaled, labels)),
        "bic": _gmm_bic(x_scaled, n_clusters),
    }


def run_clustering(df: pd.DataFrame, n_clusters: int = 4, features: list = None) -> dict:
    """
    KMeans ile bölümleri yapay zeka maruziyet yüzdeliği ve maaşa göre gruplar.

    Metrikler: inertia, silhouette, Calinski-Harabasz ve aynı k için Gauss karışım
    modeli BIC'i. Küme merkezleri orijinal birimlere geri çevrilir.
    """
    features = list(features or CLUSTER_COLS)
    x_scaled, scaler = _scaled_cluster_matrix(df, features)
    if not 2 <= n_clusters < len(df):
        raise ValueError("n_clusters 2 ile satır sayısı arasında olmalı.")

    model = _fit_kmeans(x_scaled, n_clusters)
    centers = scaler.inverse_transform(model.cluster_centers_)
    result = {
        "labels": model.labels_.tolist(),
        "n_clusters": n_clusters,
        "features": features,
        "inertia": float(model.inertia_),
        "cluster_centers": {
            i: dict(zip(features, centers[i].astype(float))) for i in range(n_clusters)
        },
    }
    result.update(_cluster_metrics(x_scaled, model.labels_, n_clusters))
    return result


def evaluate_k(df: pd.DataFrame, k_values: list = None, features: list = None) -> list:
    """Her k için inertia, silhouette, Calinski-Harabasz ve BIC döndürür (k seçimi için)."""
    features = list(features or CLUSTER_COLS)
    x_scaled, _ = _scaled_cluster_matrix(df, features)
    rows = []
    for k in list(k_values or range(2, 9)):
        model = _fit_kmeans(x_scaled, k)
        row = {"k": k, "inertia": float(model.inertia_)}
        row.update(_cluster_metrics(x_scaled, model.labels_, k))
        rows.append(row)
    return rows


def cluster_stability(
    df: pd.DataFrame, n_clusters: int = 4, n_boot: int = 50, features: list = None
) -> dict:
    """
    Kümelerin kararlılığı: (1) farklı tohumlarda KMeans etiketlerinin uyumu,
    (2) bootstrap örneklemlerinde eğitilen modelin orijinal etiketlerle uyumu.
    Uyum Adjusted Rand Index (ARI) ile ölçülür (1 = aynı).
    """
    features = list(features or CLUSTER_COLS)
    x_scaled, _ = _scaled_cluster_matrix(df, features)
    base = _fit_kmeans(x_scaled, n_clusters).labels_
    seed_ari = [
        metrics.adjusted_rand_score(base, _fit_kmeans(x_scaled, n_clusters, seed).labels_)
        for seed in range(1, 11)
    ]
    rng = np.random.default_rng(RANDOM_SEED)
    boot_ari = []
    for _ in range(n_boot):
        idx = rng.choice(len(x_scaled), len(x_scaled))
        boot_model = _fit_kmeans(x_scaled[idx], n_clusters)
        boot_ari.append(
            metrics.adjusted_rand_score(base, boot_model.predict(x_scaled))
        )
    return {
        "seed_ari_mean": float(np.mean(seed_ari)),
        "bootstrap_ari_mean": float(np.mean(boot_ari)),
        "bootstrap_ari_min": float(np.min(boot_ari)),
    }


def describe_clusters(df: pd.DataFrame, labels: list) -> pd.DataFrame:
    """
    Her küme için boyut, ortalama maruziyet yüzdeliği, maaş çeyrekleri ve en çok
    görülen geniş alanı özetler; merkeze göre "Düşük/Yüksek Maaş & Yapay Zeka" adı verir.
    """
    tmp = df.copy()
    tmp["cluster"] = list(labels)
    median_salary = tmp[TARGET_REGRESSION].median()
    rows = []
    for cid, sub in tmp.groupby("cluster"):
        salary = sub[TARGET_REGRESSION]
        exposure = sub["ai_exposure_percentile"].mean()
        salary_tag = "Yüksek Maaş" if salary.mean() >= median_salary else "Düşük Maaş"
        exposure_tag = "Yüksek Yapay Zeka" if exposure >= 50 else "Düşük Yapay Zeka"
        rows.append(
            {
                "cluster": int(cid),
                "name": f"{salary_tag} & {exposure_tag}",
                "n_majors": len(sub),
                "mean_exposure_pct": round(exposure, 1),
                "mean_salary": round(salary.mean()),
                "salary_q25": round(salary.quantile(0.25)),
                "salary_q75": round(salary.quantile(0.75)),
                "top_fields": ", ".join(sub["broad_field_short"].value_counts().head(3).index),
            }
        )
    return pd.DataFrame(rows).set_index("cluster")


# --------------------------------------------------------------------------
# İkinci tablo: meslek düzeyi AIOE (major_occupations)
# --------------------------------------------------------------------------
SOC_GROUPS = {
    "11": "Yönetim",
    "13": "İş ve Finans",
    "17": "Mimarlık ve Mühendislik",
    "19": "Fen ve Sosyal Bilimler",
    "21": "Toplum ve Sosyal Hizmet",
    "25": "Eğitim",
    "27": "Sanat, Tasarım ve Medya",
    "29": "Sağlık Uzmanları",
    "43": "Büro ve Yönetim Desteği",
    "49": "Kurulum, Bakım ve Onarım",
}


def occupation_features(occ: pd.DataFrame) -> pd.DataFrame:
    """Meslek tablosundan bölüm (cip4) başına AIOE özetleri üretir.

    Sütunlar: occ_mean, occ_std, occ_min, occ_max, occ_range. Tek mesleği olan
    bölümde standart sapma tanımsız olduğu için 0 yazılır.
    """
    grouped = occ.groupby("cip4")["ai_exposure"]
    out = grouped.agg(
        occ_mean="mean", occ_std="std", occ_min="min", occ_max="max"
    )
    out["occ_std"] = out["occ_std"].fillna(0.0)
    out["occ_range"] = out["occ_max"] - out["occ_min"]
    return out


def merge_occupation_features(df: pd.DataFrame, occ: pd.DataFrame) -> pd.DataFrame:
    """Bölüm tablosuna meslek düzeyi özetlerini ``cip4`` üzerinden ekler (sol birleştirme)."""
    return df.merge(occupation_features(occ), left_on="cip4", right_index=True, how="left")


def occupation_consistency(df: pd.DataFrame, occ: pd.DataFrame) -> dict:
    """Bölüm düzeyi ``ai_exposure`` değerinin meslek ortalamasıyla uyumunu ölçer."""
    merged = merge_occupation_features(df, occ)
    diff = (merged["occ_mean"] - merged["ai_exposure"]).abs()
    return {
        "n_matched": int(merged["occ_mean"].notna().sum()),
        "n_unmatched": int(merged["occ_mean"].isna().sum()),
        "max_abs_diff": float(diff.max()),
        "correlation": float(merged["occ_mean"].corr(merged["ai_exposure"])),
    }


def occupation_group_summary(occ: pd.DataFrame, min_rows: int = 30) -> pd.DataFrame:
    """SOC ana meslek grubuna göre ortalama maruziyet (en az ``min_rows`` satırlı gruplar)."""
    tmp = occ.assign(soc_group=occ["soc"].str[:2])
    out = tmp.groupby("soc_group").agg(
        n_rows=("ai_exposure", "size"),
        mean_exposure=("ai_exposure", "mean"),
        mean_language=("ai_exposure_language", "mean"),
        mean_image=("ai_exposure_image", "mean"),
    )
    out = out[out["n_rows"] >= min_rows].copy()
    out["group_name"] = [SOC_GROUPS.get(code, code) for code in out.index]
    return out.sort_values("mean_exposure")


def extreme_occupations(occ: pd.DataFrame, n_top: int = 5, min_majors: int = 2) -> dict:
    """En az ``min_majors`` bölümde geçen meslekler arasında maruziyeti en düşük/yüksek olanlar."""
    per_job = occ.groupby("occupation").agg(
        n_majors=("cip4", "nunique"), mean_exposure=("ai_exposure", "mean")
    )
    per_job = per_job[per_job["n_majors"] >= min_majors].sort_values("mean_exposure")
    return {"lowest": per_job.head(n_top), "highest": per_job.tail(n_top).iloc[::-1]}


# --------------------------------------------------------------------------
# Uçtan uca akış
# --------------------------------------------------------------------------
def run_pipeline(filepath: str) -> dict:
    """Ham CSV'den tüm metriklere: yükle, temizle, özellik üret, 3 modeli çalıştır."""
    raw = load_data(filepath)
    data = feature_engineering(clean_data(raw))
    return {
        "summary": initial_summary(raw),
        "data": data,
        "regression": run_regression(data),
        "classification": run_classification(data),
        "clustering": run_clustering(data),
    }
