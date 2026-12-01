# 🦴 Bone Fracture & Osteoporosis Detection

## الملفات
| الملف | بيعمل إيه |
|---|---|
| `train_xray.py` | يدرّب موديل CNN (MobileNetV2 - Transfer Learning) على صور أشعة الركبة: طبيعي / Osteopenia / Osteoporosis |
| `train_tabular.py` | يدرّب موديل على بيانات المريض (السن، الكالسيوم، التدخين...) ويقارن Logistic Regression و KNN و Random Forest |
| `app.py` | الموقع: رفع أشعة + استبيان + شات بوت + أقرب دكتور بـ K-Nearest Neighbors |
| `doctors.csv` | بيانات دكاترة **تجريبية** (مثال) — بدّلها ببيانات حقيقية |

## الخطوات

### 1) تسطيب المكتبات
```
pip install -r requirements.txt
```
(أسهل حاجة تدرّب على Google Colab أو Kaggle Notebook عشان فيهم GPU مجانًا)

### 2) تنزيل الداتا سيت من Kaggle
- **صور الأشعة:** دوّر على Kaggle عن `Multi-Class Knee Osteoporosis X-Ray Dataset`
  (فيها 3 فئات: Normal, Osteopenia, Osteoporosis ومتقسمة train/val/test).
  فك الضغط في فولدر اسمه `dataset` بحيث يبقى الشكل:
  ```
  dataset/train/Normal  dataset/train/Osteopenia  dataset/train/Osteoporosis
  dataset/val/...       dataset/test/...
  ```
  لو أسماء الفولدرات مختلفة، غيّر أسماءها لـ Normal / Osteopenia / Osteoporosis عشان النصايح تظهر صح.
- **بيانات المريض:** دوّر على `Lifestyle Factors Influencing Osteoporosis` وحط ملف `osteoporosis.csv` جنب الكود.

### 3) التدريب
```
python train_xray.py --data dataset --epochs 15
python train_tabular.py --csv osteoporosis.csv
```
الموديلات بتتحفظ في فولدر `models/`.

### 4) تشغيل الموقع
```
streamlit run app.py
```

## الفكرة العلمية باختصار (للعرض)
- **Transfer Learning:** بناخد موديل متدرب قبل كده على ملايين الصور (ImageNet) ونعلّمه الطبقة الأخيرة بس على الأشعة، وبعدين Fine-tuning لآخر طبقات.
- **Data Augmentation:** لف وتكبير وتغيير تباين للصور عشان الموديل ميحفظش الداتا (Overfitting).
- **التقييم:** Accuracy و Precision و Recall و Confusion Matrix على داتا الـ test اللي الموديل مشافهاش.
- **K-Nearest Neighbors:** بنحسب المسافة بين مكان المريض وكل دكتور بمعادلة Haversine (مسافة على سطح الكرة الأرضية) ونرجّع أقرب K دكاترة.
- **تنبيه:** النتيجة تشخيص مبدئي مش مؤكد 100%، والتشخيص الأكيد بفحص DEXA عند الدكتور.

## موديل كشف الكسور
- الداتا سيت على Kaggle: **Bone Fracture Multi-Region X-ray Data** (فيها `fractured` و `not fractured`).
- فك الضغط في فولدر اسمه `fracture_dataset` بحيث يكون جواه `train` و `val` و `test` على طول.
- التدريب (`--clean` بيشيل الصور البايظة لفولدر `_bad_images`):
  ```
  python train_xray.py --data fracture_dataset --name fracture --clean --epochs 10
  ```
- هيطلّع `models/fracture_model.keras` و `models/fracture_classes.json`.
- صور المثال للكسور تتحط في فولدر `samples_fracture`.
