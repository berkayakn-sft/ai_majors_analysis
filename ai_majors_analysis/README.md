# Üniversite bölümleri, yapay zeka maruziyeti ve başlangıç maaşları

Veri bilimi dersi kapsamında hazırladığım bireysel final projesidir. TidyTuesday'in 20 Ekim 2026 veri seti (`ai_salary_majors`, `major_occupations`) üzerinde üç analiz yapılmıştır: bölümün başlangıç maaşının tahmini (regresyon), maaşın medyanın üstünde mi altında mı olduğunun tahmini (sınıflandırma) ve bölümlerin gruplanması (kümeleme).

## Depo içeriği

| Dosya                 | Açıklama                                                                                |
| --------------------- | ----------------------------------------------------------------------------------------- |
| `proposal.qmd`      | Proje önerisi: veri seti gerekçesi, sorular ve etik riskler                             |
| `src/ds.py`         | Tüm analiz fonksiyonları (veri yükleme, temizleme, modeller, metrikler)                |
| `src/test_ds.py`    | `ds.py` için birim testleri                                                            |
| `final_project.qmd` | Analiz defteri; modeller burada eğitilmez, `ds.py`'den çağrılır                    |
| `index.qmd`         | Final raporu                                                                              |
| `data/`             | İki CSV dosyası: bölüm tablosu ve meslek düzeyi AIOE tablosu (`major_occupations`) |

## Çalıştırma

```bash
pip install -r requirements.txt
pytest                # tüm testler geçmelidir
pylint src/ds.py      # en az 9.0 gerekir; mevcut skor 10.00
quarto render         # siteyi üretir
```

Rastgelelik için sabit tohum kullanılmıştır (`RANDOM_SEED = 42`); sonuçlar her çalıştırmada aynıdır.

## Kullanılan metrikler

Regresyon: R², RMSE ve MAE (tekrarlı 5 katlı çapraz doğrulama ve baseline ile birlikte). Sınıflandırma: accuracy, F1, ROC-AUC, precision ve recall. Kümeleme: BIC (aynı k için Gauss karışım modeliyle), Calinski–Harabasz, silhouette ve kararlılık (ARI).

## Kaynaklar

Veri: Tony Galvan / TidyTuesday. Maaşlar: College Scorecard (ABD Eğitim Bakanlığı). Yapay zeka maruziyeti: AIOE, Felten, Raj ve Seamans (2021). Bölüm–meslek eşleştirmesi: NCES CIP–SOC.
