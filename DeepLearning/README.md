# یادگیری عمیق

[راهنمای تمرین‌های درس](NNDL_HW_Guide.pdf)

| تمرین | موضوع | صورت‌مسئله و گزارش | کد |
| --- | --- | --- | --- |
| [HW1](HW1/) | پرسپترون، پس‌انتشار، اتوانکدر MNIST و رگرسیون امید به زندگی | [صورت‌مسئله](HW1/Assignment.pdf)، [گزارش](HW1/Solution.pdf) | [اتوانکدر](HW1/HW1-coding.ipynb)، [نمودارهای بخش نظری](HW1/theory-visualisation/) |
| [HW2](HW2/) | طبقه‌بندی با CNN و تابع زیان حاشیهٔ زاویه‌ای | [صورت‌مسئله](HW2/Assignment.pdf)، [گزارش](HW2/Solution.pdf) | [نوت‌بوک](HW2/deep-hw2.ipynb) |
| [HW3](HW3/) | تشخیص اشکال مصنوعی با Sparse R-CNN | [صورت‌مسئله](HW3/Assignment.pdf)، [گزارش](HW3/Solution.pdf) | [نوت‌بوک](HW3/deep-hw3.ipynb) |
| [HW4](HW4/) | تحلیل احساسات و مقایسهٔ RNN، LSTM و GRU | [صورت‌مسئله](HW4/Assignment.pdf)، [گزارش](HW4/Solution.pdf) | [نوت‌بوک](HW4/deep-hw4.ipynb) |
| [HW5](HW5/) | طبقه‌بندی توییت‌های بحران با Tiny Transformer و DistilBERT | [صورت‌مسئله](HW5/Assignment.pdf)، [گزارش](HW5/Solution.pdf) | [نوت‌بوک](HW5/deep-hw5.ipynb) |
| [HW6](HW6/) | تولید تصویر با GAN، WGAN-GP و BEGAN | [صورت‌مسئله](HW6/Assignment.pdf)، [گزارش](HW6/Solution.pdf) | [نوت‌بوک](HW6/deep-hw6.ipynb) |

## داده‌ها و اجرای کد

نوت‌بوک‌ها را از پوشهٔ تمرین مربوط اجرا کنید تا مسیرهای نسبی پیدا شوند. بعضی مدل‌ها برای آموزش به GPU و برای دریافت وزن‌های اولیه به اینترنت نیاز دارند.

- **HW1** فایل‌های فشردهٔ MNIST از طریق [اسکریپت بارگذاری](HW1/load_MNITS_data.py) خوانده می‌شوند. کد طبقه‌بندی MNIST با انکودر آموزش‌دیده در سؤال ۱ و کد رگرسیون امید به زندگی در سؤال ۲ در انتظار دریافت‌اند. [داده‌های MNIST](HW1/Data/) · [داده‌های امید به زندگی](https://www.kaggle.com/datasets/kumarajarshi/life-expectancy-who)
- **HW2** نوت‌بوک داده‌ها را حین اجرا تولید می‌کند. [مقالهٔ تابع زیان حاشیهٔ زاویه‌ای](https://www.sciencedirect.com/science/article/pii/S0923596519302450)
- **HW3** نوت‌بوک تصاویر اشکال مصنوعی را تولید می‌کند و آشکارساز را آموزش و ارزیابی می‌کند. کتابخانه‌های `opencv-python`، `matplotlib`، `numpy`، `torch`، `torchvision` و `scipy` برای اجرا لازم‌اند. [مقالهٔ Sparse R-CNN](https://arxiv.org/abs/2011.12450)
- **HW4** فایل‌های `rt-polarity.pos` و `rt-polarity.neg` از نسخهٔ ۱٫۰ مجموعه‌دادهٔ Pang و Lee را در `HW4/data/` بگذارید یا مسیر داده را با `POLARITY_DATA_DIR` تنظیم کنید. [منبع دادهٔ Cornell](https://www.cs.cornell.edu/people/pabo/movie-review-data/)
- **HW5** فایل `tweets.csv` را در `HW5/data/` بگذارید یا `DISASTER_TWEETS_DATA_DIR` را تنظیم کنید. نوت‌بوک داده را به‌صورت طبقه‌بندی‌شده به سه بخش می‌شکند و وزن‌های `distilbert-base-uncased` را در صورت نیاز دریافت می‌کند. [دادهٔ Disaster Tweets](https://www.kaggle.com/datasets/vstepanenko/disaster-tweets) · [مقالهٔ مرجع](https://arxiv.org/abs/2202.00795)
- **HW6** نوت‌بوک MNIST را با `torchvision` دریافت می‌کند و نمونه‌های تولیدشده و نمودارها را ذخیره می‌کند. [GAN](https://arxiv.org/abs/1406.2661) · [WGAN-GP](https://arxiv.org/abs/1704.00028) · [BEGAN](https://arxiv.org/abs/1703.10717)

چهار فایل دادهٔ MNIST در `HW1/Data/` از نسخهٔ همراه تمرین آمده‌اند. پدیدآورندگان مجموعه‌داده Yann LeCun، Corinna Cortes و Christopher J. C. Burges هستند. [منبع فایل‌ها](https://github.com/cvdfoundation/mnist) · [مجوز CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
