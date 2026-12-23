# داده‌کاوی پیشرفته

| تمرین | موضوع | صورت‌مسئله و گزارش | کد |
| --- | --- | --- | --- |
| [HW1](HW1/) | پاک‌سازی، یکپارچه‌سازی و تحلیل داده‌های فروش Olist | [صورت‌مسئله](HW1/Assignment.pdf)، [گزارش](HW1/Solution.pdf) | [نوت‌بوک](HW1/dm-hw1.ipynb) |
| [HW2](HW2/) | انبار داده، مکعب داده و OLAP | [صورت‌مسئله](HW2/Assignment.pdf)، [گزارش](HW2/Solution.pdf) | تمرین نظری |
| [HW3](HW3/) | الگوهای پرتکرار و قواعد انجمنی با Apriori و FP-Growth | [صورت‌مسئلهٔ نظری](HW3/Assignment-Theory.pdf)، [گزارش نظری](HW3/Solution-Theory.pdf)، [صورت‌مسئلهٔ عملی](HW3/Assignment-Practical.pdf)، [گزارش عملی](HW3/Solution-Practical.pdf) | [نوت‌بوک بخش عملی](HW3/dm-hw3.ipynb) |
| [HW4](HW4/) | طبقه‌بندی، توازن کلاس‌ها و انتخاب ویژگی | [صورت‌مسئله](HW4/Assignment.pdf)، [گزارش](HW4/Solution.pdf) | [نوت‌بوک](HW4/dm-hw4.ipynb)، [وابستگی‌ها](HW4/requirements.txt) |
| [HW5](HW5/) | خوشه‌بندی با K-Means، K-Medoids، روش سلسله‌مراتبی و DBSCAN | [صورت‌مسئله](HW5/Assignment.pdf)، [گزارش](HW5/Solution.pdf) | [نوت‌بوک بخش عملی](HW5/dm-hw5.ipynb) |
| [HW6](HW6/) | تشخیص موجودیت نام‌دار با BiRNN، BiLSTM و BiGRU | [صورت‌مسئله](HW6/Assignment.pdf)، [گزارش](HW6/Solution.pdf) | [نوت‌بوک](HW6/dm-hw6.ipynb) |
| [HW7](HW7/) | تمرین امتیازی، رده‌بندی گره و پیش‌بینی پیوند با GraphSAGE | [صورت‌مسئله](HW7/Assignment.pdf)، [گزارش](HW7/Solution.pdf) | [نوت‌بوک](HW7/dm-hw7.ipynb) |

## داده‌ها و اجرا

هر نوت‌بوک را از پوشهٔ همان تمرین باز کنید. مسیرهای ورودی نسبت به آن پوشه هستند.

- **HW1** نُه فایل CSV دادهٔ Olist را مستقیم در `HW1/data/` استخراج کنید. [نمودار روابط جدول‌ها](HW1/ER-diagram.jpeg) و [دادهٔ Olist در Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- **HW3** فایل `Groceries_dataset.csv` را با نام `Groceries.csv` در `HW3/data/` بگذارید. [دادهٔ Groceries در Kaggle](https://www.kaggle.com/datasets/heeraldedhia/groceries-dataset)
- **HW4** فایل `Teen_Mental_Health_Dataset.csv` همراه تمرین را در `HW4/data/` بگذارید. وابستگی‌های نصب در `requirements.txt` آمده‌اند.
- **HW5** بستهٔ دادهٔ همراه تمرین را استخراج کنید. فایل `metadata.csv` و شش فایل `bert_embeddings.npz`، `bow_embeddings.npz`، `fasttext_embeddings.npz`، `OpenAI_embeddings.npz`، `tfidf_embeddings.npz` و `w2v_embeddings.npz` را مستقیم در `HW5/data/` بگذارید. پاسخ تشریحی سؤال‌های ۱ و ۲ در گزارش آمده است.
- **HW6** نوت‌بوک مجموعهٔ CoNLL-2003 را هنگام اجرا دریافت می‌کند. [دادهٔ CoNLL-2003 در Hugging Face](https://huggingface.co/datasets/lhoestq/conll2003)
- **HW7** فایل `reddit_subset_with_splits.pt` از بستهٔ همراه تمرین را در `HW7/data/` بگذارید. اجرای نوت‌بوک به PyTorch و PyTorch Geometric نیاز دارد.
