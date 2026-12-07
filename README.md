# OrbitSync-CARA

**OrbitSync-CARA**, düşük ve orta dünya yörüngesindeki uydular için **SGP4** yörünge yayılımı, **apsis tabanlı yakınlaşma elemesi**, **2D çarpışma olasılığı ($P_c$) ve risk sınıflandırması**, **çoklu yer istasyonu geçiş penceresi önceliklendirmesi** ve **FastAPI / Web Konsol** arayüzü sunan modüler bir uzay operasyonları prototipidir.

## Temel Yetenekler

* **Apsis Filtresi (`filter_apsis_pairs`):** Yerberi ($r_p$) ve yeröte ($r_a$) örtüşmesine göre aday uydu çiftlerini hızla daraltır.
* **Vektörize SGP4 Yayılımı (`propagate_sats`):** `sgp4.api.SatrecArray` ve `NumPy` ile çoklu zaman adımlarında ECI konum dizileri üretir.
* **Yakınlaşma & CARA Analizi (`compute_closest_approaches`, `estimate_collision_probability`, `classify_risk_level`):** Minimum yaklaşma mesafesi, TCA adımı, hedef uydu eşleşmesi, yaklaşık 2D $P_c$ ve `CRITICAL / HIGH / MEDIUM / LOW` risk seviyeleri hesaplar.
* **Çoklu Yer İstasyonu Önceliklendirmesi (`compute_prioritized_windows`):** Yükseliş açısı, geçiş süresi, yakınlaşma riski, `PRE-TCA` kritikliği ve istasyon çakışma (`has_station_conflict`) durumuna göre geçiş pencerelerini skorlar.
* **REST API & Web Konsol (`src/api.py`):** `/`, `/health`, `/stations`, `/windows` ve `/analyze-tle` uçları ile JSON / CSV dışa aktarım destekler.

## Kurulum ve Çalıştırma

```bash
pip install numpy sgp4 fastapi uvicorn pytest httpx
python -m pytest -q
python -m src.cli_demo
uvicorn src.api:app --reload
