"""
ds.py için birim testleri. Çalıştırmak için: pytest (proje kökünden).

Beklenen değerler testte sabit yazılmaz; sklearn/numpy ile bağımsız olarak
yeniden hesaplanır veya sentetik veriden analitik olarak bilinir.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics

sys.path.insert(0, os.path.dirname(__file__))
import ds  # noqa: E402  pylint: disable=wrong-import-position

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "ai_salary_majors.csv")


def make_df(n_rows: int = 120, seed: int = 0) -> pd.DataFrame:
    """Maaşı özelliklerden doğrusal üretilen sentetik veri (gürültü küçük)."""
    rng = np.random.default_rng(seed)
    lang = rng.normal(size=n_rows)
    image = rng.normal(size=n_rows)
    data = pd.DataFrame(
        {
            "field_of_study": [f"major_{i}" for i in range(n_rows)],
            "broad_field_short": rng.choice(["A", "B", "C"], n_rows),
            "ai_exposure_language": lang,
            "ai_exposure_image": image,
            "ai_exposure": 0.7 * lang + 0.3 * image + rng.normal(scale=0.1, size=n_rows),
            "n_occupations": rng.integers(1, 30, n_rows),
            "n_graduates": rng.integers(20, 3000, n_rows),
        }
    )
    data["ai_exposure_percentile"] = data["ai_exposure"].rank(pct=True) * 100
    data["median_starting_salary"] = (
        50000 - 8000 * lang + 12000 * image + rng.normal(scale=500, size=n_rows)
    )
    return data


@pytest.fixture(name="synthetic")
def synthetic_fixture():
    """Temizlenmiş + özellik üretilmiş sentetik veri."""
    return ds.feature_engineering(ds.clean_data(make_df()))


@pytest.fixture(name="real", scope="module")
def real_fixture():
    """Gerçek veri seti (temizlenmiş + özellik üretilmiş)."""
    return ds.feature_engineering(ds.clean_data(ds.load_data(DATA_PATH)))


# ---- Veri yükleme ve özet --------------------------------------------------
def test_load_data_has_required_columns():
    """Gerçek CSV zorunlu sütunların hepsini içermeli."""
    raw = ds.load_data(DATA_PATH)
    assert set(ds.REQUIRED_COLS).issubset(raw.columns)
    assert len(raw) > 0


def test_load_data_missing_file_raises():
    """Olmayan dosya için FileNotFoundError beklenir."""
    with pytest.raises(FileNotFoundError):
        ds.load_data("yok/boyle_bir_dosya.csv")


def test_load_data_keeps_cip_leading_zeros():
    """cip4 kodu metin kalmalı; baştaki sıfırlar kaybolmamalı."""
    raw = ds.load_data(DATA_PATH)
    assert raw["cip4"].str.len().eq(4).all()


def test_initial_summary_counts_missing_and_duplicates():
    """Bilinçli eklenen eksik ve tekrar sayıları özetle birebir eşleşmeli."""
    data = make_df(30)
    data.loc[[0, 1, 2], "n_graduates"] = np.nan
    data = pd.concat([data, data.iloc[[5]]], ignore_index=True)
    summary = ds.initial_summary(data)
    assert summary["shape"] == (31, data.shape[1])
    assert summary["missing_values"]["n_graduates"] == 3
    assert summary["n_duplicates"] == 1


# ---- Temizleme ------------------------------------------------------------
def test_clean_data_drops_rows_missing_targets_only():
    """Hedef/ai_exposure eksik satırlar düşer, diğerleri kalır."""
    data = make_df(40)
    data.loc[0, "median_starting_salary"] = np.nan
    data.loc[1, "ai_exposure"] = np.nan
    cleaned = ds.clean_data(data)
    assert len(cleaned) == 38
    assert cleaned["median_starting_salary"].notna().all()


def test_clean_data_imputes_feature_with_median():
    """Özellik eksikleri, eksiksiz değerlerin medyanıyla dolmalı."""
    data = make_df(40)
    expected = data["ai_exposure_image"].drop(index=3).median()
    data.loc[3, "ai_exposure_image"] = np.nan
    cleaned = ds.clean_data(data)
    assert cleaned.loc[3, "ai_exposure_image"] == pytest.approx(expected)


def test_clean_data_does_not_invent_unused_columns():
    """Modelde kullanılmayan sütundaki eksikler doldurulmamalı."""
    data = make_df(40)
    data["median_salary_4yr"] = 1.0
    data.loc[0, "median_salary_4yr"] = np.nan
    assert ds.clean_data(data)["median_salary_4yr"].isna().sum() == 1


def test_clean_data_removes_duplicates_and_keeps_input_intact():
    """Tekrarlar silinmeli ve girdi DataFrame değişmemeli."""
    data = pd.concat([make_df(30), make_df(30).iloc[:5]], ignore_index=True)
    before = data.copy(deep=True)
    cleaned = ds.clean_data(data)
    assert len(cleaned) == 30
    pd.testing.assert_frame_equal(data, before)


def test_clean_data_empty_input():
    """Boş DataFrame hata vermeden boş döner."""
    empty = make_df(5).iloc[0:0]
    assert len(ds.clean_data(empty)) == 0


# ---- Özellik mühendisliği -------------------------------------------------
def test_salary_category_matches_threshold(synthetic):
    """salary_category, medyan eşiğiyle elle hesaplananla aynı olmalı."""
    threshold = synthetic["median_starting_salary"].median()
    expected = (synthetic["median_starting_salary"] >= threshold).astype(int)
    pd.testing.assert_series_equal(synthetic["salary_category"], expected, check_names=False)


def test_exposure_gap_is_language_minus_image(synthetic):
    """exposure_gap = dil - görsel maruziyet."""
    diff = synthetic["ai_exposure_language"] - synthetic["ai_exposure_image"]
    assert np.allclose(synthetic["exposure_gap"], diff)


def test_feature_engineering_adds_no_target_derived_feature(synthetic):
    """Hedeften türeyen (sızıntı yaratan) oran özelliği olmamalı."""
    assert "exposure_salary_ratio" not in synthetic.columns
    assert set(synthetic["high_exposure"].unique()) <= {0, 1}


# ---- Bölme, regresyon ve metrik doğruluğu ---------------------------------
def test_regression_split_sizes_and_determinism(synthetic):
    """Test kümesi %20 olmalı; aynı girdi aynı sonucu vermeli."""
    first = ds.run_regression(synthetic)
    second = ds.run_regression(synthetic)
    assert first["n_test"] == int(np.ceil(0.2 * len(synthetic)))
    assert first["n_train"] + first["n_test"] == len(synthetic)
    assert first["y_pred"] == second["y_pred"]
    assert first["test_index"] == second["test_index"]


def test_regression_metrics_match_sklearn(synthetic):
    """R², RMSE ve MAE, döndürülen tahminlerden bağımsız hesaplananla eşleşmeli."""
    res = ds.run_regression(synthetic)
    y_true, y_pred = res["y_test"], res["y_pred"]
    assert res["r2"] == pytest.approx(metrics.r2_score(y_true, y_pred))
    assert res["rmse"] == pytest.approx(np.sqrt(np.mean((np.array(y_true) - y_pred) ** 2)))
    assert res["mae"] == pytest.approx(metrics.mean_absolute_error(y_true, y_pred))


def test_regression_recovers_linear_signal(synthetic):
    """Maaş özelliklerden doğrusal üretildiği için R² yüksek, baseline ~0 olmalı."""
    res = ds.run_regression(synthetic, features=["ai_exposure_language", "ai_exposure_image"])
    assert res["r2"] > 0.95
    assert res["cv_r2_mean"] > 0.95
    assert res["baseline_cv_r2_mean"] < 0.05


def test_regression_pure_noise_has_no_skill():
    """Özelliklerle ilgisiz hedefte çapraz doğrulama R² değeri anlamlı olmamalı."""
    data = make_df(150, seed=3)
    data["median_starting_salary"] = np.random.default_rng(9).normal(50000, 5000, len(data))
    res = ds.run_regression(ds.feature_engineering(data))
    assert res["cv_r2_mean"] < 0.1


def test_regression_too_small_or_nan_input_raises(synthetic):
    """Çok küçük veri ve eksik değerli sütun ValueError üretmeli."""
    with pytest.raises(ValueError):
        ds.run_regression(synthetic.head(5))
    broken = synthetic.copy()
    broken.loc[0, "ai_exposure"] = np.nan
    with pytest.raises(ValueError):
        ds.run_regression(broken)


# ---- Sınıflandırma --------------------------------------------------------
def test_classification_keeps_class_ratio(synthetic):
    """Stratified bölme: test kümesindeki sınıf oranı tüm veriye yakın olmalı."""
    res = ds.run_classification(synthetic)
    overall = synthetic["salary_category"].mean()
    assert abs(np.mean(res["y_test"]) - overall) < 0.05


def test_classification_metrics_match_sklearn(synthetic):
    """Accuracy, F1 ve ROC-AUC döndürülen tahminlerle bağımsız hesaplananla eşleşmeli."""
    res = ds.run_classification(synthetic)
    assert res["accuracy"] == pytest.approx(metrics.accuracy_score(res["y_test"], res["y_pred"]))
    assert res["f1"] == pytest.approx(metrics.f1_score(res["y_test"], res["y_pred"]))
    assert res["roc_auc"] == pytest.approx(metrics.roc_auc_score(res["y_test"], res["y_proba"]))
    assert np.array(res["confusion_matrix"]).sum() == res["n_test"]


def test_classification_learns_clear_signal(synthetic):
    """Hedef özelliklerden üretildiğinde model baseline'ı belirgin aşmalı."""
    res = ds.run_classification(synthetic, model_name="logistic")
    assert res["roc_auc"] > 0.9
    assert res["accuracy"] > res["baseline_accuracy"] + 0.2


def test_classification_handles_class_imbalance():
    """%90/%10 dengesiz veride çalışmalı; baseline accuracy çoğunluk oranına yakın olmalı."""
    data = ds.feature_engineering(ds.clean_data(make_df(200, seed=4)))
    data["salary_category"] = (np.arange(len(data)) < 20).astype(int)
    res = ds.run_classification(data)
    assert res["baseline_accuracy"] == pytest.approx(0.9, abs=0.02)
    assert 0.0 <= res["roc_auc"] <= 1.0


def test_classification_single_class_or_bad_model_raises(synthetic):
    """Tek sınıflı hedef ve bilinmeyen model adı ValueError vermeli."""
    one_class = synthetic.copy()
    one_class["salary_category"] = 1
    with pytest.raises(ValueError):
        ds.run_classification(one_class)
    with pytest.raises(ValueError):
        ds.run_classification(synthetic, model_name="bilinmeyen")


# ---- Kümeleme -------------------------------------------------------------
def make_blobs_df() -> pd.DataFrame:
    """İki iyi ayrışmış nokta bulutu: (düşük yapay zeka, düşük maaş) ve (yüksek yapay zeka, yüksek maaş)."""
    rng = np.random.default_rng(1)
    low = pd.DataFrame(
        {"ai_exposure_percentile": rng.normal(20, 3, 40), "median_starting_salary": rng.normal(30000, 800, 40)}
    )
    high = pd.DataFrame(
        {"ai_exposure_percentile": rng.normal(80, 3, 40), "median_starting_salary": rng.normal(70000, 800, 40)}
    )
    return pd.concat([low, high], ignore_index=True)


def test_clustering_separates_obvious_groups():
    """İki belirgin grup mükemmele yakın ayrılmalı (ARI ~ 1)."""
    blobs = make_blobs_df()
    res = ds.run_clustering(blobs, n_clusters=2)
    truth = [0] * 40 + [1] * 40
    assert metrics.adjusted_rand_score(truth, res["labels"]) == pytest.approx(1.0)
    assert res["silhouette"] > 0.8


def test_clustering_metrics_match_sklearn_and_are_deterministic(synthetic):
    """Etiket sayısı, küme sayısı ve Calinski-Harabasz bağımsız hesapla uyumlu olmalı."""
    first = ds.run_clustering(synthetic, n_clusters=3)
    second = ds.run_clustering(synthetic, n_clusters=3)
    assert first["labels"] == second["labels"]
    assert len(first["labels"]) == len(synthetic)
    assert set(first["labels"]) == {0, 1, 2}
    scaled = (synthetic[ds.CLUSTER_COLS] - synthetic[ds.CLUSTER_COLS].mean()) / synthetic[ds.CLUSTER_COLS].std(ddof=0)
    expected = metrics.calinski_harabasz_score(scaled, first["labels"])
    assert first["calinski_harabasz"] == pytest.approx(expected)
    assert np.isfinite(first["bic"])


def test_evaluate_k_returns_row_per_k(synthetic):
    """Her k için bir satır ve tüm metrikler dönmeli; daha fazla k, inertia'yı azaltmalı."""
    rows = ds.evaluate_k(synthetic, k_values=[2, 3, 4])
    assert [r["k"] for r in rows] == [2, 3, 4]
    assert all({"silhouette", "calinski_harabasz", "bic", "inertia"} <= set(r) for r in rows)
    assert rows[0]["inertia"] > rows[2]["inertia"]


def test_clustering_invalid_k_raises(synthetic):
    """Geçersiz küme sayıları ValueError vermeli."""
    with pytest.raises(ValueError):
        ds.run_clustering(synthetic, n_clusters=1)
    with pytest.raises(ValueError):
        ds.run_clustering(synthetic.head(25), n_clusters=25)


def test_cluster_stability_high_for_clear_structure():
    """Belirgin yapıda kümeleme farklı tohum ve bootstrap'te kararlı olmalı."""
    res = ds.cluster_stability(make_blobs_df(), n_clusters=2, n_boot=10)
    assert res["seed_ari_mean"] > 0.95
    assert res["bootstrap_ari_mean"] > 0.9


def test_describe_clusters_counts_sum_to_rows(synthetic):
    """Küme boyutları toplamı satır sayısına eşit olmalı."""
    res = ds.run_clustering(synthetic, n_clusters=3)
    table = ds.describe_clusters(synthetic, res["labels"])
    assert table["n_majors"].sum() == len(synthetic)


# ---- Yardımcılar ve uçtan uca ---------------------------------------------
def test_correlation_table_and_vif_detect_collinearity(synthetic):
    """ai_exposure, alt boyutlarından türediği için VIF yüksek; hedef korelasyonu işaretli."""
    vif = ds.variance_inflation(synthetic, ["ai_exposure", "ai_exposure_language", "ai_exposure_image"])
    assert vif["ai_exposure"] > 5
    table = ds.correlation_table(synthetic, ["ai_exposure_image"], "median_starting_salary")
    assert table.loc[0, "pearson"] > 0.5


def test_field_dummies_one_hot_per_row(synthetic):
    """Her satırda tam olarak bir alan sütunu 1 olmalı."""
    dummies = ds.field_dummies(synthetic)
    assert (dummies.sum(axis=1) == 1).all()
    assert len(dummies) == len(synthetic)


def test_pipeline_end_to_end_on_real_data():
    """Ham CSV'den metriklere akış çalışmalı; modeller baseline'dan iyi olmalı."""
    out = ds.run_pipeline(DATA_PATH)
    assert out["summary"]["shape"][0] == len(out["data"])
    assert out["regression"]["cv_r2_mean"] > out["regression"]["baseline_cv_r2_mean"]
    assert out["classification"]["roc_auc"] > 0.5
    assert out["clustering"]["calinski_harabasz"] > 0


# --------------------------------------------------------------------------
# İkinci tablo: meslek düzeyi fonksiyonları
# --------------------------------------------------------------------------
def make_occ() -> pd.DataFrame:
    """Elle bilinen değerlerle küçük meslek tablosu."""
    return pd.DataFrame(
        {
            "cip4": ["0100", "0100", "0100", "0200", "0300", "0300"],
            "soc": ["11-1011", "13-2011", "29-1141", "29-1141", "49-9071", "49-9041"],
            "occupation": ["A", "B", "C", "C", "D", "E"],
            "ai_exposure": [1.0, 2.0, 3.0, 0.5, -1.0, -3.0],
            "ai_exposure_language": [1.0, 2.0, 3.0, 0.5, -1.0, -3.0],
            "ai_exposure_image": [0.0] * 6,
        }
    )


def test_occupation_features_known_values():
    """Ortalama, standart sapma ve aralık elle hesaplanan değerlerle eşleşir."""
    feats = ds.occupation_features(make_occ())
    assert feats.loc["0100", "occ_mean"] == pytest.approx(2.0)
    assert feats.loc["0100", "occ_std"] == pytest.approx(1.0)
    assert feats.loc["0100", "occ_range"] == pytest.approx(2.0)
    assert feats.loc["0200", "occ_std"] == 0.0  # tek meslek: tanımsız std -> 0
    assert feats.loc["0300", "occ_min"] == -3.0


def test_merge_occupation_features_keeps_rows():
    """Birleştirme satır sayısını korur; eşleşmeyen bölüm NaN alır."""
    base = pd.DataFrame({"cip4": ["0100", "9999"], "ai_exposure": [2.0, 1.0]})
    merged = ds.merge_occupation_features(base, make_occ())
    assert len(merged) == 2
    assert merged.loc[0, "occ_mean"] == pytest.approx(2.0)
    assert np.isnan(merged.loc[1, "occ_mean"])


def test_occupation_consistency_detects_match_and_mismatch():
    """Bölüm skoru meslek ortalamasına eşitse fark 0, değilse pozitif çıkar."""
    base = pd.DataFrame({"cip4": ["0100", "0200"], "ai_exposure": [2.0, 0.5]})
    ok = ds.occupation_consistency(base, make_occ())
    assert ok["max_abs_diff"] == pytest.approx(0.0)
    assert ok["n_unmatched"] == 0
    bad = base.assign(ai_exposure=[3.0, 0.5])
    assert ds.occupation_consistency(bad, make_occ())["max_abs_diff"] == pytest.approx(1.0)


def test_occupation_group_summary_filters_small_groups():
    """Az satırlı SOC grupları elenir; ad eşleşir ve ortalamaya göre sıralanır."""
    out = ds.occupation_group_summary(make_occ(), min_rows=2)
    assert list(out.index) == ["49", "29"]  # 49: -2,0 ; 29: 1,75
    assert out.loc["49", "group_name"] == "Kurulum, Bakım ve Onarım"
    assert "11" not in out.index


def test_extreme_occupations_respects_min_majors():
    """Yalnızca en az iki bölümde geçen meslekler (burada yalnızca C) listelenir."""
    out = ds.extreme_occupations(make_occ(), n_top=3, min_majors=2)
    assert list(out["lowest"].index) == ["C"]
    assert out["lowest"].loc["C", "mean_exposure"] == pytest.approx(1.75)
