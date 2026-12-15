البيانات هي قاعدة بيانات **Heart Failure Clinical Records** الرسمية (دراسة _Chicco & Jurman, 2020_ — 299 مريضًا و13 عمودًا) من مستودع **UCI Machine Learning Repository**.

## backend/data/heart_failure_clinical_records.csv

بحسب الكود في [seed_data.py](file:///p:/Projects/medical-kmeans/backend/data/seed_data.py#L40-L44)، السكريبت بيحاول يحمل الملف `heart_failure_clinical_records_dataset.csv` بالترتيب من الروابط دي (الرابط الرسمي أولًا ثم نسختين احتياطيتين على GitHub):

1. **المصدر الرسمي (UCI ML Repository):**
   https://archive.ics.uci.edu/ml/machine-learning-databases/00519/heart_failure_clinical_records_dataset.csv
2. **نسخة GitHub (Mirror 1):**
   https://raw.githubusercontent.com/LeoFernanndes/datasets/master/heart_failure_clinical_records_dataset.csv
3. **نسخة GitHub (Mirror 2):**
   https://raw.githubusercontent.com/kb22/Heart-Disease-Prediction/master/heart_failure_clinical_records_dataset.csv

والملف الموجود حاليًا في [heart_failure_clinical_records.csv](file:///p:/Projects/medical-kmeans/backend/data/heart_failure_clinical_records.csv) هو بالفعل البيانات الحقيقية المحملة (300 سطر شاملة صف العناوين = 299 مريضًا)، وليس البيانات المولّدة صناعيًا التي يستخدمها السكريبت فقط لو فشل التحميل أو لو مفيش إنترنت.
