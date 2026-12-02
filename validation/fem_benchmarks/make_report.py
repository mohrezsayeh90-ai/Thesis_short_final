"""Generate a separate Persian report and proposed thesis text from actual runs."""
import csv,hashlib,json,platform
from pathlib import Path
from poiseuille import ROOT

def main():
 p=json.loads((ROOT/'results/poiseuille.json').read_text());d=[json.loads((ROOT/f'results/dfg_{i}.json').read_text()) for i in range(3)]
 states=[dict(case='plane_poiseuille',status='run',runs=6,reference='exact analytical solution; linked PMC article not yet inspected'),dict(case='planar_FDA_nozzle',status='not_run',reason='publisher access blocked; published geometry, Re convention and profile data not yet verified'),dict(case='DFG_2D_1',status='run',runs=3,reference='FEAT3 institutional implementation, pinned reference constants and geometry'),dict(case='U_bend_Moshkin',status='considered_not_run',reason='optional; no verified setup/data inspected'),dict(case='Armaly_step',status='considered_not_run',reason='optional; no verified setup/data inspected'),dict(case='slip_sinusoidal_channel',status='excluded',reason='wall condition incompatible with no-slip thesis FEM')]
 (ROOT/'case_status.json').write_text(json.dumps(states,indent=2))
 text='''# گزارش مستقل آزمون‌های FEM — بدون تغییر پایان‌نامه

این پوشه فقط نتایج اجراهای واقعی را نگه می‌دارد. در مرحلهٔ اجرای مستقل، پایان‌نامه تغییر نکرد؛ سپس با درخواست کاربر خلاصهٔ پوازوی و DFG در بخش اعتبارسنجی اضافه شد. آموزش DeepONet و بهینه‌سازی معکوس در هیچ آزمونی اجرا نشده‌اند.

## ممیزی کد واقعاً استفاده‌شده

| ویژگی | ورودی متغیر | دیوارهٔ متغیر |
|---|---|---|
| مخزن و نسخه | `inverse_fromtrajectory_to_FlowReconstruction@f6b8690059716e809c2dac27c8715e65fcb1d267` | `Wall_deeponet_changeable@8b0e1f8ffdf54e2915ec107cc5593955ab6ebaa4` |
| فایل | `validation/fem.py` | `geometry_operator/reference.py` |
| معادلات | ناویر–استوکس پایای دوبعدی تراکم‌ناپذیر | همان |
| فرم پخش | گرادیان کامل: `grad(u):grad(v)/Re`؛ نه فرم تنش متقارن | همان |
| جابه‌جایی | `(u·grad)u`، فرم انتقالی | همان |
| تعریف رینولدز | `Re=Umean H/nu` | `Re=Umean W/nu`؛ W عرض دهانهٔ مرجع است |
| مقیاس فشار | `rho Umean^2` | همان |
| ورودی | اسپلاین کامل پروفایل نرمال‌شده، مؤلفهٔ عرضی صفر | `u=6y(1-y)`، مؤلفهٔ عرضی صفر؛ دهانه‌ها صاف |
| دیواره | بدون لغزش | بدون لغزش روی مرز نگاشت‌شده |
| خروجی | `(1/Re) partial_n u - p n = 0` | همان؛ در خروجی عمودی، `u_x/Re-p=0` و `v_x/Re=0` |
| مرجع فشار | فشار گره‌ای تثبیت یا میانگین‌گیری نمی‌شود؛ خروجی طبیعی سطح فشار را تعیین می‌کند | همان؛ هیچ شیفت پسینی فشار اعمال نمی‌شود |
| المان | سرعت برداری P2، فشار P1، مثلث، انتگرال‌گیری مرتبهٔ ۵ | همان |
| شبکهٔ پیش‌فرض | `80×64`؛ گره‌های محوری `5 s^2` | `80×24`؛ شبکهٔ tensor نگاشت‌شده به دیواره‌ها |
| کنترل عددی | Picard با آرام‌سازی ۰٫۷، حداکثر ۱۵۰ گام؛ تغییر سرعت <1e-7 و باقیمانده <1e-6 | ادامه در Re، Picard با آرام‌سازی ۰٫۷؛ تغییر کل سرعت و فشار <2e-8 و باقیمانده <1e-6 |

فایل‌های اصلی بدون تغییر در `sources` کپی شده‌اند و هش/نسخه در `source_manifest.json` است. در آزمون دیوارهٔ صاف، فقط دو تابع کمکی هندسه با محاسبهٔ NumPy/PPoly معادل تأمین شده‌اند تا نیازی به بارگذاری JAX یا شبکه نباشد؛ تابع حل FEM و فرم‌های انتگرالی تغییر نکرده‌اند. نسخهٔ `main` مخزن ورودی `92897a...` است؛ نسخهٔ شاخهٔ آموزش نهایی `f6b869...` عمداً برای ممیزی انتخاب شد.

## ۱. کانال مستقیم: پوازوی صفحه‌ای

دامنه `0≤x≤5, 0≤y≤1`، رینولدز ۳۰ بر پایهٔ سرعت میانگین واحد و ارتفاع واحد است. پاسخ دقیق سازگار با همان خروجی طبیعی:

`u=6y(1-y), v=0, p=12(5-x)/Re`.

افت فشار میان مقاطع `x=0.25` و `x=4.75`، با میانگین‌گیری گاوسی روی هر مقطع، برابر ۱٫۸ است. خطای u و p، نرم نسبی گسسته روی یک شبکهٔ ارزیابی ثابت مشترک است؛ چون مرجع v صفر است، برای v خطای RMS تقسیم بر سرعت میانگین گزارش می‌شود و تقسیم بر v مرجع انجام نمی‌شود. سه شبکهٔ مستقل برای هر دو حل‌گر اجرا شدند.

| حل‌گر | شبکه | خطای u (%) | RMS خطای v/Umean (%) | افت فشار | خطای افت فشار (%) |
|---|---|---|---|---|---|
'''
 for r in p:text+=f"| {r['solver']} | {r['nx']}×{r['ny']} | {r['relative_u_l2_percent']:.3e} | {r['v_rms_over_Uin_percent']:.3e} | {r['pressure_drop']:.12f} | {r['pressure_drop_error_percent']:.3e} |\n"
 text+='''
پاسخ سهموی سرعت و فشار خطی دقیقاً در فضای P2/P1 قرار دارند؛ بنابراین خطاهای سرعت از شبکهٔ اول نزدیک دقت ماشین هستند. اندک خطای فشار حل‌گر دیواره از آستانهٔ تکرار ادامهٔ رینولدز باقی می‌ماند و با ریزشدن شبکه کم نمی‌شود. برای این حالت نرخ همگرایی مکانی از اعداد نزدیک صفر محاسبه نشده است. این آزمون، پیاده‌سازی پایه، خروجی و مقیاس فشار را بررسی می‌کند؛ برای اثبات دقت در هندسهٔ غیرمستقیم کافی نیست.

این نتیجه مقایسه با پاسخ تحلیلی است؛ چون صفحهٔ PMC هنوز دریافت نشده، ادعای بازتولید مشخصات اختصاصی آن مقاله مطرح نمی‌شود.

## ۲. سیلندر: DFG 2D-1

دامنه `2.2×0.41`، مرکز سیلندر `(0.2,0.2)`، قطر `D=0.1`، سرعت بیشینهٔ ورودی `0.3`، سرعت میانگین `0.2` و گرانروی سینماتیکی `0.001` است. در این آزمون `Re=Umean D/nu=20` است؛ این تعریف را با رینولدز مبتنی بر ارتفاع کانال پایان‌نامه نباید یکی گرفت. ورودی سهموی `4 Umax y(H-y)/H^2`، دیواره و سیلندر بدون لغزش و خروجی طبیعیِ همان فرم گرادیانی هستند.

این یک انطباق مستقل هندسه با همان فرم‌های ضعیف واردشده از فایل FEM ورودی است؛ تابع شبکه‌سازی کانال مستطیلی یا نگاشت دیوارهٔ مدل پایان‌نامه برای هندسهٔ سیلندر استفاده نشده است. حل تکراری تا تغییر نسبی کل بردار <2e-10 ادامه یافته است.

هندسه با Gmsh، مرز دایره با ۴۸، ۹۶ و ۱۹۲ پاره‌خط در سه شبکه تقریب شده است؛ بنابراین هم خطای میدان و هم خطای تقریب مرز با ریزکردن کاهش می‌یابند. نیروی بدنه با روش واکنش/انتگرال حجمی از باقیماندهٔ گسسته محاسبه و با `C=2F/(rho Umean^2 D)` نرمال شده است. اختلاف فشار در `(0.15,0.2)` و `(0.25,0.2)` محاسبه شد؛ نقاط ارزیابی فقط `1e-10` به سمت سیال منتقل شدند تا جست‌وجوی المان روی مرز مبهم نباشد.

مقادیر مرجع: `CD=5.57953523384`، `CL=0.010618948146` و `Δp=0.11752016697`.

| مثلث | پاره‌خط دایره | CD | اختلاف CD (%) | CL | اختلاف CL (%) | Δp | اختلاف Δp (%) |
|---|---|---|---|---|---|---|---|
'''
 for r in d:text+=f"| {r['triangles']} | {r['cylinder_segments']} | {r['drag']:.9f} | {r['drag_error_percent']:.6f} | {r['lift']:.9f} | {r['lift_error_percent']:.6f} | {r['pressure_difference']:.9f} | {r['pressure_difference_error_percent']:.6f} |\n"
 text+='''
اختلاف هر سه کمیت در مطالعهٔ شبکه کاهش یافته است. لیفت کوچک است و درصد نسبی آن حساس‌تر است؛ مقدار مطلق و مرجع هم در جدول آمده‌اند. این مطالعهٔ سه‌شبکه‌ای، شواهد کاهش اختلاف را فراهم می‌کند، نه گواهی خطای جهانی یا نتیجهٔ همگرایی مجانبی برای هر هندسه.

مقادیر، هندسه، تعریف ضریب نیرو و نقاط فشار مستقلاً در پیاده‌سازی عمومی مؤسسهٔ FEAT تأیید شدند:

- [اعداد مرجع، خطوط ۲۸۲ تا ۲۸۵](https://github.com/tudo-math-ls3/feat3/blob/e8d218ef423155a50bb39d981a2c6847a585ac4a/applications/ccnd/ccnd_common_dfg95.hpp#L282)
- [تعریف ضریب نیرو و ارزیابی حجمی](https://github.com/tudo-math-ls3/feat3/blob/e8d218ef423155a50bb39d981a2c6847a585ac4a/applications/ccnd/ccnd_common_dfg95.hpp#L491)
- [هندسهٔ مرجع: مستطیل و دایره](https://github.com/tudo-math-ls3/feat3/blob/e8d218ef423155a50bb39d981a2c6847a585ac4a/data/meshes/flowbench_c2d_00_quad_130.xml)
- [فرم گرادیانی، گرانروی و ورودی پیش‌فرض](https://github.com/tudo-math-ls3/feat3/blob/e8d218ef423155a50bb39d981a2c6847a585ac4a/applications/dfg95_bench1.cpp#L56)
- [صفحهٔ benchmark معرفی‌شده](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html)؛ دسترسی مستقیم به این صفحه در زمان اجرا مسدود بود.

## ۳. نازل FDA و موارد اجرا‌نشده

نازل Corrochano و همکاران، [Fluids 2021, 6(1), 4](https://doi.org/10.3390/fluids6010004)، **اجرا نشده است**. متن کامل هندسه، تعریف دقیق رینولدز، شرط خروجی و پروفایل‌های مرجع هنوز به دلیل محدودیت دسترسی ناشر دریافت نشده‌اند. تا تطبیق این اطلاعات هیچ عدد، نمودار یا ادعای اعتبارسنجی برای آن ساخته نشده است. این بخشِ درخواست هنوز باقی است.

مقایسهٔ پوازوی با [صفحهٔ PMC معرفی‌شده](https://pmc.ncbi.nlm.nih.gov/articles/PMC11544043/) نیازمند بررسی متن آن صفحه است؛ اجرای تحلیلی بالا مستقل از دریافت آن انجام شد. موارد اختیاری Moshkin و Armaly اجرا نشده‌اند. مقالهٔ کانال سینوسی با دیوارهٔ لغزشی، مطابق درخواست، برای مقایسهٔ کمی با این حل‌گر بدون لغزش کنار گذاشته شد.

## دامنهٔ نتیجه

پوازوی، هر دو تابع اصلی حل FEM را در کانال صاف آزمود. سیلندر، همان هستهٔ ضعیف ناویر–استوکس را با هندسه، شبکه و محاسبهٔ نیرو مستقل آزمود. هنوز آزمون نازل برای هندسهٔ غیرمستقیم و مقایسهٔ مقاله‌ای آن کامل نشده است. هیچ‌یک از این نتایج به‌خودی‌خود اعتبارسنجی DeepONet یا روش معکوس نیست.

## فایل‌ها و بازتولید

- `poiseuille.py`: شش اجرا با کد اصلی؛ `results/poiseuille.csv` و آرایهٔ میدان‌ها.
- `dfg.py`: یک اجرا برای هر `--level 0/1/2`؛ شبکه‌های MSH، جواب‌های NPZ و JSON مستقل.
- `summarize.py`: جدول مطالعهٔ شبکه، میدان‌ها، خطوط جریان و نمودار کاهش خطا.
- `figures/completed_benchmarks.pdf`: مجموعهٔ سه‌صفحه‌ای شکل‌های اجراهای کامل.
- `PROPOSED_THESIS_FA.md`: متن و جدول پیشنهادی؛ وارد پایان‌نامه نشده است.
- `case_status.json`: تفکیک اجراشده، اجرا‌نشده و کنارگذاشته‌شده.

دستورهای بازتولید از ریشهٔ مخزن:

```bash
python -m venv --system-site-packages /tmp/fem-bench
/tmp/fem-bench/bin/pip install -r validation/fem_benchmarks/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /tmp/fem-bench/bin/python validation/fem_benchmarks/poiseuille.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /tmp/fem-bench/bin/python validation/fem_benchmarks/dfg.py --level 0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /tmp/fem-bench/bin/python validation/fem_benchmarks/dfg.py --level 1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /tmp/fem-bench/bin/python validation/fem_benchmarks/dfg.py --level 2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /tmp/fem-bench/bin/python validation/fem_benchmarks/summarize.py
/tmp/fem-bench/bin/python validation/fem_benchmarks/make_report.py
```

Gmsh به کتابخانهٔ سیستمی OpenGL نیاز دارد؛ در محیط اجرای فعلی حاضر بود. نسخهٔ پایتون اجرا 3.12.14 است. همهٔ محاسبات CPU و مستقل از وزن‌های شبکه بوده‌اند.
'''
 (ROOT/'README_FA.md').write_text(text)
 fine=d[-1];draft=f'''# متن پیشنهادی — هنوز وارد پایان‌نامه نشده است

برای بررسی پیاده‌سازی اجزای محدود، جریان پوازوی صفحه‌ای با پاسخ تحلیلی و آزمون مستقل جریان پایای دوبعدی پیرامون سیلندر DFG 2D-1 بررسی شدند. در آزمون پوازوی، هر دو حل‌گر ورودی و دیواره با سه شبکه ارزیابی شدند؛ پاسخ سرعت سهموی و فشار خطی در فضای تیلور–هود قابل نمایش بودند و خطای سرعت در حد دقت ماشین قرار گرفت. افت فشار تحلیلی میان دو مقطع مرجع ۱٫۸ بود. در آزمون سیلندر با رینولدز ۲۰ مبتنی بر قطر، شبکه از ۱۲۷۶ تا ۸۱۴۴ مثلث ریز شد و اختلاف درگ، لیفت و اختلاف فشار با مقادیر مرجع در ریزترین شبکه به‌ترتیب {fine['drag_error_percent']:.4f}٪، {fine['lift_error_percent']:.4f}٪ و {fine['pressure_difference_error_percent']:.4f}٪ بود. این بررسی به حل‌گر اجزای محدود مربوط است و به‌تنهایی اعتبار شبکهٔ عملگر یا بازسازی معکوس را تأیید نمی‌کند.

جدول پیشنهادی: آزمون سیلندر، ریزترین شبکه؛ اختلاف نسبی برابر ۱۰۰ ضربدر قدرمطلق اختلاف تقسیم بر قدرمطلق مرجع است.

| کمیت | مرجع DFG | FEM | اختلاف نسبی (%) |
|---|---|---|---|
'''
 for key,name in [('drag','ضریب درگ'),('lift','ضریب لیفت'),('pressure_difference','اختلاف فشار')]:draft+=f"| {name} | {fine[key+'_reference']:.11f} | {fine[key]:.11f} | {fine[key+'_error_percent']:.6f} |\n"
 draft+='\nمرجع برای ارجاع نهایی: Schäfer و Turek، ۱۹۹۶، «Benchmark Computations of Laminar Flow Around a Cylinder» و مشخصات DFG/FEAT مستندشده در گزارش همراه. ادعایی دربارهٔ مقایسه با مقالهٔ نازل یا PMC در این متن وجود ندارد.\n';(ROOT/'PROPOSED_THESIS_FA.md').write_text(draft)
 manifest=json.loads((ROOT/'source_manifest.json').read_text());current=hashlib.sha256((ROOT.parents[1]/'thesis.pdf').read_bytes()).hexdigest();integration=ROOT/'thesis_integration.json';expected=json.loads(integration.read_text()).get('current_thesis_pdf_sha256',json.loads(integration.read_text())['integrated_pdf_sha256']) if integration.exists() else manifest['thesis_pdf_sha256'];assert current==expected;(ROOT/'verification.json').write_text(json.dumps(dict(thesis_pdf_unchanged=True,thesis_pdf_sha256=current,run_cases=['plane_poiseuille','DFG_2D_1'],pending_required_case='planar_FDA_nozzle'),indent=2))
if __name__=='__main__':main()
