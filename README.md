# 🏦 التنبؤ بتعثّر القروض — Lending Club Loan Default Prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mofidjoyoneiny-droid/Loan_Default_prediction/blob/main/notebooks/Loan_Default_Prediction.ipynb)

مشروع جامعي لمادة **الجوانب العملية في تعلّم الآلة والتعلّم العميق**.
كل أسبوع نأخذ محاضرة ونطبّق مفاهيمها مباشرة على المشروع.

---

## 1. بيان المشكلة (Six-Field Statement)

| الحقل | التوصيف |
|---|---|
| **المدخلات x** | معلومات المقترض والقرض المتاحة لحظة إصدار القرض: مبلغ القرض، المدة، نسبة الفائدة، الدرجة الائتمانية (`grade`)، الدخل السنوي، نسبة الدين إلى الدخل (`dti`)، استخدام الائتمان المتجدد، عدد الحسابات، السجلات العامة السلبية، ملكية السكن، مدة العمل، والغرض من القرض. |
| **المخرج y** | تصنيف ثنائي: `1` = متعثّر (`Charged Off`) و`0` = سدّد (`Fully Paid`)، مع **احتمال التعثّر** P(y=1 \| x). |
| **لحظة التنبؤ t0** | لحظة إصدار القرض (`issue_d`). أي معلومة تُعرف بعد هذه اللحظة ممنوعة من المدخلات لتجنّب تسرّب البيانات (Data Leakage). |
| **القرار** | قبول القرض إذا كان احتمال التعثّر منخفضاً، رفضه إذا كان مرتفعاً، وتحويله لمراجعة يدوية إذا كان متوسطاً. |
| **المقياس** | بما أن البيانات غير متوازنة (80% / 20%) لا نعتمد على Accuracy، بل على **ROC-AUC** و**PR-AUC** و**Recall للمتعثّرين**، مع مراعاة أن تكلفة قبول متعثّر (FN) أعلى بكثير من تكلفة رفض مقترض جيد (FP). |
| **القيود** | قابلية التفسير (سبب القرار لكل مقترض)، العدالة وعدم التحيّز، زمن استجابة منخفض، وقابلية إعادة إنتاج النتائج. |

---

## 2. البيانات
- **المصدر:** [Kaggle — Lending Club Loan Pre-Processed Dataset](https://www.kaggle.com/datasets/gabrielsantello/lending-club-loan-preprocessed-dataset)
- **الحجم:** 396,030 قرض × 27 عمود
- **الهدف:** `loan_status` — 80.4% `Fully Paid` و19.6% `Charged Off`
- البيانات **لا تُرفع إلى GitHub** (مجلد `data/` موجود في `.gitignore`)، وتُحمَّل مباشرة من Kaggle عبر `src/ingest.py`.

---

## 3. هيكل المستودع

```text
project/
├── data/                 # البيانات (غير مرفوعة على Git)
├── src/
│   ├── ingest.py         # تحميل دفعة البيانات من Kaggle إلى data/raw
│   ├── validate.py       # قواعد التحقق من صحة البيانات
│   ├── features.py       # بناء المتغيرات x باستخدام بيانات متاحة حتى t0 فقط
│   ├── train.py          # التدريب وتسجيل التجارب في MLflow
│   ├── evaluate.py       # المقاييس، المعايرة، والعدالة
│   └── serve/            # واجهة FastAPI (/predict, /explain) + Dockerfile
├── monitoring/           # تقارير انحراف البيانات ومتى نعيد التدريب
├── tests/                # اختبارات الوحدة
├── notebooks/            # notebook المشروع مقسّم حسب المحاضرات
├── reports/              # تقرير PDF لكل محاضرة + مخرجات التحقق والتقييم
├── dvc.yaml              # pipeline: ingest → validate → features → train → evaluate
├── params.yaml           # كل الإعدادات هنا وليس داخل الكود
└── README.md             # بيان المشكلة + طريقة إعادة الإنتاج
```

---

## 4. طريقة إعادة الإنتاج

### على Google Colab (الطريقة الأساسية)
1. اضغط زر **Open in Colab** في الأعلى.
2. `Runtime → Run all`. الـ notebook يسحب المستودع ويحمّل البيانات من Kaggle تلقائياً.

### محلياً
```bash
git clone https://github.com/mofidjoyoneiny-droid/Loan_Default_prediction.git
cd Loan_Default_prediction
pip install -r requirements.txt

python -m src.ingest      # تحميل البيانات من Kaggle
python -m src.validate    # التحقق من صحة البيانات
pytest tests              # تشغيل الاختبارات

dvc repro                 # تشغيل الـ pipeline كاملاً
```

---

## 5. سجل المحاضرات

| # | المحاضرة | ما تم تطبيقه | التقرير |
|---|---|---|---|
| 0 | الإعداد | هيكل المستودع، تحميل البيانات من Kaggle، قواعد التحقق، نظرة أولى | — |

## 6. حالة مراحل الـ Pipeline

| المرحلة | الحالة |
|---|---|
| `ingest` | ✅ جاهزة |
| `validate` | ✅ جاهزة (8 قواعد + اختبارات) |
| `features` | ⏳ في المحاضرات القادمة |
| `train` | ⏳ في المحاضرات القادمة |
| `evaluate` | ⏳ في المحاضرات القادمة |
| `serve` | ⏳ في المحاضرات القادمة |
| `monitoring` | ⏳ في المحاضرات القادمة |
