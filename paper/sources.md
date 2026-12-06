# Kaynak kaydı (çalışma notu)

Neyi kimden aldık, makalede nerede atıf verilecek. Anahtarlar `references.bib` içindeki girişlerdir.

## Veri ve kurallar
| Ne aldık | Kimden | Anahtar | Makalede yeri |
|---|---|---|---|
| Maç sonuçları, sıralamalar, oyuncu listesi | Jeff Sackmann / Tennis Abstract (arşiv aynasından) | `sackmann` | Veri |
| Puan tabloları, sayma kuralı, commitment tanımı | ATP 2025 Rulebook | `atp2025rulebook` | Model, Veri |
| Yıl içi kural değişiklikleri (referans) | ATP 20 Mayıs 2025 belgesi | `atp2025changes` | Veri |
| 2025 turnuva takvimi | ATP takvim PDF'i | `atp2025calendar` | Veri |
| Şehir koordinatlarının kontrolü | Open-Meteo geocoding; altındaki veri GeoNames | `openmeteo`, `geonames` | Veri |

Koordinatlar ve başkent tablosu elle (yapay zekâ yardımıyla) girildi. Maliyet varsayımlarının kaynağı yoktur; makalede "varsayım" diye yazılır.

| Harita kara sınırları | Natural Earth (kamu malı) | `naturalearth` | Şekil altı |

## Yöntem ve yazılım
| Ne | Anahtar | Makalede yeri |
|---|---|---|
| Yönlendirme ve kısıtlı yol literatürü | `golden1987`, `vansteenwegen2011`, `gunawan2016`, `feillet2005`, `irnich2005`, `pugliese2013`, `kolen2007` | İlgili çalışmalar |
| Spor çizelgeleme | `kendall2010`, `easton2001` | İlgili çalışmalar |
| Tenis turnuva seçimi | `meier2025`, `dubois2009` | İlgili çalışmalar, Tartışma |
| Greedy oran kuralının kökeni (sırt çantası) | `dantzig1957` | Yöntem |
| Simulated annealing | `kirkpatrick1983` | Yöntem |
| HiGHS çözücüsü | `huangfu2018` | Yöntem |
| Haversine mesafesi | `robusto1957` | Model |
| Jaccard benzerliği | `jaccard1912` | Duyarlılık |
| Spearman sıra korelasyonu | `spearman1904` | 2025 sınaması |
| NumPy, pandas, Matplotlib, pytest, Streamlit | `harris2020`, `mckinney2010`, `hunter2007`, `pytest`, `streamlit` | Uygulama |
| Mesafe sınırıyla puan–mesafe eğrisi (ε-kısıt yöntemi) | `haimes1971`, soru için `meier2025` | Yöntem, Sonuçlar |
| Belirsizlik ve sakatlık simülasyonu (Monte Carlo) | `metropolis1949` | Yöntem, Sonuçlar |
| 3 Masters sonucunu değiştirme kuralı (9.03.B) | `atp2025rulebook` | Model |
| Oyuncuya özel tahmin (gelecek çalışma) | `klaassen2003`, `kovalchik2016` | Sınırlılıklar |

`dantzig1957`, `robusto1957`, `jaccard1912`, `spearman1904`, `haimes1971`, `metropolis1949` yöntemin adını taşıyan asıl kaynaklardır; tam metinleri okunmadı. `robusto1957` için yalnız ilk sayfa (38) doğrulandı. `spearman1904` ve `kovalchik2016` sayfa aralıkları arama sonuçlarından (Crossref yalnız ilk sayfayı veriyor ya da hiç vermiyor), `easton2001` cilt numarası (LNCS 2239) genel bilgidir. `haimes1971` için Crossref yazar adı vermiyor; yazarlar genel bilgidir, göndermeden önce IEEE Xplore'dan bakılmalı.

## Arayüz
| Ne | Anahtar / not |
|---|---|
| Dağılım grafikleri (Vega-Altair, Streamlit ile birlikte kurulur) | `vanderplas2018` |
| Renk çifti denetimi (renk körlüğü, kontrast) | Claude Code'un `dataviz` yardımcı betiği |

## Meier 2025 ile ilişki
- Bizim model ve kod, bu tez taramada bulunmadan (5 Aralık 2026) önce yazıldı. Karar değişkenleri benzer; makalede bu açıkça söylenir.
- Tezden bir fikir alınırsa (rota haritası, güzergâh tablosu, km karşılaştırması, "puan savunma" sınırlılığı) alındığı yerde `meier2025` atfı verilir.
- 5 Aralık'ta alınanlar: rota haritası, güzergâh tablosu, km karşılaştırması ve "puan savunma" sınırlılığı fikirleri; makalede bu dördünde `meier2025` atfı verilir.
- Eve dönüş kuralı bizim demo çıktısındaki gözlemimizden çıktı; Meier aynı eksikliği kendi sınırlılığı olarak yazar, makalede bu not edilir.
- Aynı gün alınan diğer fikirler: puan–mesafe ödünleşimi, turnuva sayısı sınırı, zorunlu dinlenme, gerçek ve model rotasını yan yana gösterme, etkileşimli harita. Makalede ve sunumda hepsinde `meier2025` atfı verilir. Uygulama bizimdir (tez ceza ağırlığı λ ve Plotly kullanır; biz km kısıtı ve kendi SVG haritamız).
- Tezin haversine için gösterdiği kaynak da Robusto 1957'dir.

## Bakıldı, kullanılmadı (makalede atıf yok)
| Ne | Neden |
|---|---|
| GitHub: Sebastiandeklerk/Tennis-Tournament-Prediction-and-Ranking-Optimisation | Yalnız arama özetinde görüldü, kodu açılmadı |
| arXiv 2106.09627 (turnuva programı ve yorgunluk) | Tenisle ilgili değil |
| arXiv 2512.16865 (orienteering 2025 taraması) | Yalnız arama özetinde görüldü; ön baskı |
| Klaassen ve Magnus 2001 (JASA, puanların bağımsızlığı) | Tahmin modeli değil; yerine 2003 makalesi atıflandı |
| CEU 2012 iktisat tezi, PLOS ONE 2024 ATP maç istatistikleri | Yalnız arama özetinde görüldü |

Bu listeden bir bilgi makaleye girerse kaynak önce okunur, sonra atıf verilir.

## Yapay zekâ kullanımı (beyan taslağı, öğrenci kontrol edecek)
> AI tools were used substantially in this project. Claude (Anthropic, through Claude Code) was used to write and test code, run experiments, search and check literature, and draft text and documentation. Antigravity was also used to review the work. The author chose the problem and the scope, made the modelling decisions, checked the results and is responsible for the content.

Göndermeden önce: `[Other AI tools]` yerine kullandığın araçların adlarını yaz; cümlelerin gerçekten yaptıklarınla uyuştuğunu kontrol et ("checked the results" dahil).
