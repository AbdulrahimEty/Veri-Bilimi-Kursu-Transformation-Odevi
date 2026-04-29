Airbnb NYC Price Prediction
New York Airbnb ilanlarının özelliklerine bakarak gecelik 
fiyat tahmin etmeye çalıştım.
Dataset
Kaggle'dan aldım: New York City Airbnb Open Data
48.000+ ilan, çeşitli özellikler.
Ne Yaptım
Gereksiz kolonları sildim (id, name, host bilgileri). 
Sıfır ve aşırı yüksek fiyatlı ($4000+) satırları temizledim. Fiyat dağılımı sağa çarpıktı, 
Box-Cox dönüşümü uyguladım. Oda tipi ve semt kolonlarını One-Hot Encoding ile sayısala çevirdim.
10 farklı model denedim, en iyi sonucu XGBoost verdi (R² = 0.647). 
RandomizedSearchCV ile tuning yaptım ama fark yaratmadı — default parametreler yeterliydi.
Önemli Bulgular
Fiyatı en çok etkileyen özellikler: oda tipi (Shared/Private/Entire home) ve konum (Manhattan). 
Yüksek fiyatlı ilanları tahmin etmek zorlaşıyor — outlier etkisi.
Kullanılanlar
Python, Pandas, Scikit-learn, XGBoost, Matplotlib, Seaborn