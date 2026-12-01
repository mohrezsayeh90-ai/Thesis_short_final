# به‌روزرسانی شکل‌های جریان در پایان‌نامه

نسخهٔ پایهٔ پایان‌نامه `993bb19cc445a6ad4c3961fdcacb73fef449b01c` است.
وزن ثابت گام ۳۱۴٬۰۰۰ از نسخهٔ پژوهشی `f6b8690059716e809c2dac27c8715e65fcb1d267` آمد.
هش SHA-256 وزن برابر `e46687f8d50818329072eca1af7c70136fb9e3d314207f89e9427ccc140dfbf9` است.
مقایسهٔ تاریخی از وزن ثابت گام ۹۴٬۰۰۰ استفاده کرد.
منشأ تاریخی شکل‌ها در پرونده‌های اصلی فصل چهار باقی مانده است.
[منبع مدل](https://github.com/mohrezsayeh90-ai/inverse_fromtrajectory_to_FlowReconstruction/tree/f6b8690059716e809c2dac27c8715e65fcb1d267) · [منبع آزمایش‌ها](https://github.com/mohrezsayeh90-ai/inverse_fromtrajectory_to_FlowReconstruction/tree/92897a6962e537a4bea88042609be102095db037)

## پیش‌بینی مستقیم

بخش ۴–۳–۱ پایان‌نامه ده پروفایل منتخب از [جدول ۳۶ آزمون وزن گام ۳۱۴٬۰۰۰](forward_profiles/all-profile-errors.csv) را نشان می‌دهد. جدول کامل، چهار آزمون تکرارشونده، ۱۴ آزمون ورودی نرم، ده مقایسهٔ میدان و هشت آزمون تکمیلی در رینولدز ۳۰ را پوشش می‌دهد. بتا در رینولدز ۳۰ بین دو مجموعه مشترک بود و یک‌بار شمرده شد.

در شکل‌ها، شمارهٔ ۰۱ سهموی از بایگانی ورودی‌های نرم و شمارهٔ ۰۲ بتا از [چهار آزمون تکرارشونده](forward/) است. شماره‌های ۰۳ تا ۰۶ از [بایگانی ده مقایسهٔ میدان](https://github.com/mohrezsayeh90-ai/inverse_fromtrajectory_to_FlowReconstruction/tree/f6b8690059716e809c2dac27c8715e65fcb1d267/reports/experiments/soap_cosine_200k/ten_field_comparisons) گرفته شدند. برای شماره‌های ۰۷ تا ۱۰، شبکه با وزن ثابت در نقاط [مرجع اجزای محدود مجموعهٔ رینولدز ۳۰](https://github.com/mohrezsayeh90-ai/inverse_fromtrajectory_to_FlowReconstruction/tree/92897a6962e537a4bea88042609be102095db037/results/particle_count/reference) ارزیابی شد.

میدان هر ورودی در ۷٬۰۸۱ نقطه با مرجع اجزای محدود مقایسه شده است. مقیاس رنگ مرجع و پیش‌بینی برای هر کمیت در هر دو صفحه و برای هر ده ورودی مشترک است. مقیاس اختلاف نیز برای هر کمیت میان هر ده ورودی مشترک و حول صفر متقارن است.

[اسکریپت ترسیم](../../figs/chapter4/plot_forward_profiles.py) از وزن و نسخه‌های پژوهشی ثبت‌شده در بالای این صفحه استفاده می‌کند و خطاهای میدان محاسبه‌شده از آرایه‌ها را با جدول کامل تطبیق می‌دهد. برای بازتولید از ریشهٔ مخزن پایان‌نامه اجرا کنید.

```bash
python figs/chapter4/plot_forward_profiles.py --soap "$SOAP" --archive "$ARCHIVE" --output "$STAGE/forward_profiles"
```

[پروفایل‌های ورودی](../../figs/chapter4/forward-flow-314k-inlets.pdf) · [مقایسهٔ میدان ورودی‌های ۰۱ تا ۰۵](../../figs/chapter4/forward-flow-314k-fields-01-05.pdf) · [مقایسهٔ میدان ورودی‌های ۰۶ تا ۱۰](../../figs/chapter4/forward-flow-314k-fields-06-10.pdf)

## بازسازی زمان‌دار

هر سه نمونه با زمان‌ها، نویز و شرایط رهاسازی ثبت‌شده بازبرازش شدند.
هر شش بازپخش مستقل به پایان بازه رسیدند.
هر سه پاسخ منتخب در سقف تکرار پایان یافتند.
آرایه‌های میدان در مقیاس مرجع ذخیره شدند.
سرعت با ضریب $A$ و فشار با ضریب $A^2$ مقیاس شد.
این مقیاس‌گذاری جداگانه با ارزیابی خروجی مدل بررسی شد.
[خطاها و منشأ شکل‌ها](timed/timed.json) · [آرایه‌ها و بازپخش‌ها](timed/)

## بازسازی از هندسهٔ مسیر

سه برازش هندسی فقط از منحنی‌های مرتب، بدون زمان، استفاده کردند.
مدت مشاهده فقط در مقایسهٔ پس از برازش به کار رفت.
هر شش بازپخش هندسی و هر شش بازپخش زمان‌دار مقایسه کامل شدند.
محور پروفایل ورودی شکل هندسی از ۲٫۲۳۲ به ۲٫۶۵۹ گسترش یافت.
این گسترش برای نمایش اوج پروفایل جدید نمونهٔ مایل لازم بود.
محدودهٔ محورهای خطای مسیر و نمودار مدت حفظ شد.
[خطاهای هندسی، شش اختلاف مدت و منشأ شکل‌ها](geometry/geometry.json) · [آرایه‌های مسیر و ساعت](geometry/)

## مطالعهٔ ثابت ۲ تا ۶ ذره

همان ده پروفایل و همان مسیرهای تودرتو با نویز ثبت‌شده استفاده شدند.
تابع هدف و گرادیان محاسبهٔ سریع برای هر پنج تعداد بررسی شدند.
هر ۵۰ برازش و ۲۰۰ بازپخش با تنظیمات اصلی اجرا شدند.
همگرایی بهینه‌ساز برای پاسخ‌های منتخب ثبت نشد.
میانهٔ خطا برای دو ذره ۲۶٫۰۰٪ و برای شش ذره ۴٫۹۳٪ بود.
[آرایه‌های پروفایل](count/inlets.npz) · [معیارها و گزارش اجراها](count/count.json)

## طراحی معکوس دیواره

برگ شانزدهم PDF پژوهشی، در ابعاد اصلی، برای بخش آینده استخراج شد.
وزن دیواره گام ۴۴۲٬۴۰۰ و هش آن در فراداده آمده است.
در هندسه‌های نهایی، آبی پیش‌بینی و سبز پاسخ مش ریز است.
شش طرح با کمک مش درشت اصلاح شدند.
بیشترین خطای مش ریز ۰٫۹۲۶٪ عرض کانال بود.
بیشترین مجموع خطای مطلق و اختلاف دو مش ۰٫۹۵۱٪ عرض کانال بود.
شکل و جدول این مطالعه در زیربخش طراحی معکوس دیواره در فصل نتایج پایان‌نامه آمده‌اند.
[شکل برداری](wall/wall-inverse-stokes-overview.pdf) · [جدول خطای مش ریز](wall/fine-fem-errors-percent-W.csv) · [داده‌های خام](wall/results.csv) · [فراداده](wall/provenance.json)

## شکل‌های ثابت

۳۰ شکل بخش‌های قرمز با نسخهٔ پژوهشی `a9984f07e91680eb22e2a236e74116190d0cb210` مطابقت دارند.
۱۴ شکل شبکهٔ ذره با نسخهٔ پژوهشی `323458e38b9fb8d08f3c97219820a29c1ee6ede2` مطابقت دارند.
سه گروه قرمز، شکل‌های مغناطیسی، شکل‌های مرجع منتشرشده، نمودار ورودی‌های مستقیم و نمودار طرح تعداد ذرات حفظ شدند.

## بازتولید در پوشهٔ مرحله‌بندی

از Python 3.12 با JAX 0.11.1، NumPy 2.3.5، SciPy 1.17.0 و Matplotlib 3.10.8 استفاده شد.
به متغیرهای `SOAP`، `ARCHIVE` و `REWRITE` مسیر مخزن‌های خواندنی بدهید.
این مسیرها به‌ترتیب به نسخه‌های ثابت مدل، آزمایش و کد شتاب‌دهی اشاره می‌کنند.
`STAGE` باید مسیر جداگانه‌ای برای خروجی‌های تازه باشد.
دستورها از ریشهٔ پایان‌نامه اجرا می‌شوند.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_ENABLE_X64=true
export MPLCONFIGDIR=/tmp/thesis-refresh-mpl

driver=figs/chapter4/refresh_flow_inputs.py
renderer=figs/chapter4/render_flow_refresh.py

python "$driver" --soap "$SOAP" --archive "$ARCHIVE" --output "$STAGE/forward/forward" forward

for case in corners_beta4 corners_beta5 oblique_beta5; do
  for kind in timed geometry; do
    python "$driver" --soap "$SOAP" --archive "$ARCHIVE" \
      --output "$STAGE/$kind/$case" "$kind" --case "$case"
  done
done

python "$driver" --soap "$SOAP" --archive "$ARCHIVE" --cache-source "$REWRITE" \
  --output "$STAGE/count/run" count --profiles \
  beta5 lobes4_r30 flat30 nine30 parabolic skew_b3 twin_b3_r30 mixed shoulder waves3_r30

for group in forward timed geometry count; do
  python "$renderer" --soap "$SOAP" --archive "$ARCHIVE" --staging "$STAGE" \
    --output "$STAGE/rendered/$group" "$group"
done
```

پوشه‌های خروجی باید تازه باشند.
دستور رسم شکل‌های اصلی پایان‌نامه را بازنویسی نمی‌کند.
فایل‌های JSON، مسیر شکل، هش ورودی و خروجی، و برچسب‌های مرتبط را ثبت می‌کنند.
