# Kullanım kılavuzu (Colab)

Bu proje **eğitimi Google Colab'ın GPU'sunda** çalıştıracak şekilde hazırlandı. Siz yalnızca notebook'taki hücreleri sırayla çalıştırırsınız.

## 1. Hazırlık (bir kez)

1. `skin-domain-shift.zip` dosyasını Google Drive'ınızda **`MyDrive/skin_domain_shift/`** klasörüne yükleyin (klasör yoksa oluşturun).
2. Colab'da `Dosya → Not defterini yükle` ile `notebooks/colab_pipeline.ipynb` dosyasını açın.
3. `Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU` seçin.
4. Veri setleri için iki yol var (notebook'ta `DATA_SOURCE` değişkeni):
   * **`"kaggle"`** (varsayılan): Kaggle'dan doğrudan indirir. Giriş isterse kaggle.com → *Settings → API → Create New Token* ile token alın;
     Colab'da sol menüdeki 🔑 **Secrets** bölümüne `KAGGLE_USERNAME` ve `KAGGLE_KEY` adlarıyla ekleyip "Notebook access" açın.
   * **`"drive"`**: İki veri setini kendiniz indirip `MyDrive/skin_domain_shift/data/isic.zip` ve `.../pad.zip` olarak Drive'a yükleyin.

## 2. Hücreleri çalıştırma sırası

| Bölüm | Süre (tahmini, ölçülmedi) | Not |
|---|---|---|
| 1. Drive + kod | dakikalar | |
| 2. Veri + **inspect çıktısı** | veri indirme süresi | Çıktıda her iki veri setinin klasör/CSV yapısı yazar. |
| 3. Veri hazırlama (`prepare`) | ISIC için ~10–20 dk | Sınıf × split tablosunu ve `lesion_id` oranını yazdırır. Bir kez yapılır, Drive'a kaydedilir. |
| 4. Hızlı deneme (isteğe bağlı) | ~10 dk | Tüm zincirin hatasız çalıştığını görmek için. Sayılar anlamsızdır. |
| 5a–5d. Baseline, aug., fine-tuning, DANN | birkaç saat (T4) | Her hücre ayrı çalıştırılabilir; kopma olursa **aynı hücreyi tekrar çalıştırın**, biten koşular atlanır. |
| 6. Rapor, Grad-CAM, t-SNE | dakikalar | `runs/report/results.md` ve grafikler. |
| 7. İndirme | | `results.zip` |

**Önemli:** 2. bölümdeki inspect çıktısında veya 3. bölümde (`prepare`) bir hata/uyarı görürseniz çıktıyı olduğu gibi kopyalayıp bana gönderin;
hazırlama kodu gerçek klasör yapısına göre ayarlanır. Bu kod gerçek veri setlerinde henüz çalıştırılmadı (sentetik veriyle ve birim testleriyle doğrulandı).

## 3. Sonuçları okuma (`runs/report/`)

* `table_domain_gap.csv` / `results.md §1` — **domain gap**: aynı baseline modelin ISIC test'te (in-domain) ve PAD-UFES-20'de (cross-domain) balanced accuracy, macro-F1, accuracy değerleri, farkları ve %95 güven aralıkları.
* `table_gap_per_class.csv` — sınıf bazında recall düşüşü (hangi sınıflar en çok kayıp veriyor?).
* `table_methods.csv` / `results.md §2` — aynı PAD-UFES-20 görüntülerinde tüm yöntemler: baseline, smartphone-aug., fine-tuning (k = 5/10/20/50/all), DANN; baseline'a göre **eşleştirilmiş** fark ve güven aralığı; "gap recovered %"; ISIC'te kalan performans (unutma).
* `fig_domain_gap_*.png`, `fig_methods.png`, `fig_per_class_recall.png`, `fig_finetune_curve.png`, `fig_confusion_*.png`, `fig_training_curves.png`, `fig_class_distribution.png`.
* `runs/gradcam/` — örnek Grad-CAM görselleri ve sayısal özetler; `runs/features/` — t-SNE ve domain ayrılabilirliği.

## 4. Raporda dikkat edilecekler

* **Gap yalnızca görünüm farkı değildir:** ISIC'te NV baskın, PAD-UFES-20'de BCC/AK ağırlıklı; test kümeleri farklı. (`fig_class_distribution.png`)
* **MEL sınıfı PAD-UFES-20'de çok az** (toplam 52 görüntü): MEL recall güven aralıkları geniştir, yorumlarken belirtin.
* **ISIC'te hasta kimliği yok**, yalnızca `lesion_id` var (bazı görüntülerde eksik). Bölme lezyon bazlıdır; `prepare` çıktısındaki `lesion_id` oranını raporlayın.
* **DANN her zaman iyileştirmez.** Sınıf dağılımları farklı olduğundan hizalama zarar verebilir. Epoch bazında domain-discriminator doğruluğu `fig_training_curves.png`'de görülür. λ'ya duyarlılık için `--dann_lambda 0.1 --dann_tag _l0.1` ile ayrı koşu ekleyin; bunu *duyarlılık analizi* olarak raporlayın (test fold'larında en iyi λ'yı seçmeyin).
* **Fine-tuning hedefi iyileştirirken kaynağı unutturabilir:** `ISIC-test BA` sütununa bakın.
* **Grad-CAM sayıları betimleyicidir** (iki veri setinde lezyon maskesi yok): merkez/çevre odağı, entropi, modeller arası bölge örtüşmesi. Yerelleştirme başarısı gibi sunmayın.
* Tüm hiperparametreler (öğrenme oranı, epoch, λ, augmentation şiddeti) **ayarlanmadan, a priori** seçilmiştir.

## 5. Ayarlar

Notebook'ta 5. bölümün başında:

```python
ARCH  = 'efficientnet_b0'   # 'resnet50' da olur
SEEDS = [0]                 # [0, 1, 2] -> ortalama ± std (3 kat süre)
FOLDS = [0, 1, 2, 3, 4]     # tüm PAD-UFES-20 hastaları için out-of-fold tahmin; süre kısıtlıysa [0, 1]
```

Diğer seçenekler (komut satırı bayrakları): `--ft_sizes 5 10 20 50 all`, `--ft_inits baseline smartphone_aug`, `--dann_variants dann dann_smartphone_aug`, `--epochs 15`, `--smartphone_p 0.7`. Hepsi `python -m domainshift.pipeline --help` ile listelenir.

## 6. Sık sorunlar

| Belirti | Çözüm |
|---|---|
| `Could not find ISIC labels` / `Could not build the PAD-UFES-20 table` | inspect çıktısını gönderin. |
| Oturum koptu | Drive'ı tekrar bağlayıp aynı hücreyi çalıştırın; `prep/` ve `runs/` Drive'da kalıcıdır. |
| `CUDA out of memory` | `COMMON` satırına `--batch_size 32` ekleyin. |
| Kaggle giriş istiyor | Bölüm 1'deki token / Secrets adımı veya `DATA_SOURCE = "drive"`. |
| Çok yavaş | GPU açık mı? (`torch.cuda.is_available()`), `ARCH='efficientnet_b0'`, `FOLDS=[0,1]`, `SEEDS=[0]`. |
