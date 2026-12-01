"""Write the supplementary Persian report using completed-run tables."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "validation/untimed_extension"


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    report=json.loads((DATA/"aggregate.json").read_text())
    selection=json.loads((DATA/"selection.json").read_text())
    rows=table(DATA/"all_runs.csv")
    baseline=table(DATA/"baseline_comparison.csv")
    joint=table(DATA/"joint_clock_runs.csv")
    exploratory=table(DATA/"exploratory_runs.csv")
    completed=[]
    for experiment,folder in [("main","runs"),("joint_clock","joint_clock_comparison"),
                              ("preliminary_unmatched_speeds","exploratory_different_speeds")]:
        for path in sorted((DATA/folder).glob("*_N*.json")):
            r=json.loads(path.read_text())
            chosen=r["candidates"][r["selected_start"]]
            completed.append(dict(experiment=experiment,profile=r["profile"],layout=r["layout"],
                count=r["count"],noise_sigma_H=r["noise_sigma_H"],seed=r["seed"],
                inlet_error_percent=r["inlet_error_percent"],
                median_path_error_percent_H=r["median_path_error_percent_H"],
                max_path_error_percent_H=r["max_path_error_percent_H"],
                converged=chosen["converged"],objective=chosen["objective"]))
    for r in baseline:
        completed.append(dict(experiment="baseline_rerun",profile=r["profile"],layout="vertical_baseline",
            count=r["count"],noise_sigma_H=r["noise_sigma_H"],seed=6418,
            inlet_error_percent=r["rerun_inlet_error_percent"],
            median_path_error_percent_H=r["rerun_median_path_percent_H"],
            max_path_error_percent_H=r["rerun_max_path_percent_H"],
            converged=r["converged"],objective=r["selected_objective"]))
    assert len(completed)==356
    with (DATA/"completed_runs.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(completed[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(completed)
    names=dict(beta5="بتای باریک",skew_b3="بتای نامتقارن",flat30="مرکز تخت",
               twin_b3_r30="دوقله‌ای",shoulder="شانه‌دار",mixed="ترکیبی")
    lines=[
        "# بازسازی جریان از هندسهٔ مسیرها با اپراتور ثابت",
        "",
        f"مطالعهٔ اصلی شامل {len(rows)} برازش و {report['candidates']} شروع بهینه‌سازی است. "
        f"{len(baseline)} اجرای خط مبنا نیز بازتولید شد. "
        f"{len(joint)} اجرای تکمیلی ساعت نهان و {len(exploratory)} اجرای مقدماتی با سرعت‌های نامتناظر بایگانی شده‌اند.",
        "",
        "کانال ۵×۱، زمان استوکس ۰٫۴۲ و رینولدز مرجع ۳۰ است. همهٔ محاسبات از وزن ثابت گام ۳۱۴٬۰۰۰ استفاده می‌کنند. "
        "در هر ارزیابی تابع هزینه، شاخهٔ شبکه، بخش تحلیلی میدان و رینولدز از ورودی نامزد محاسبه می‌شوند. "
        "فقط بخش مستقل مکانی شبکه ذخیره می‌شود. تطبیق مقدار سرعت با پیاده‌سازی اصلی برای دو ورودی نامزد در هر برازش بررسی شد.",
        "",
        "SHA-256 وزن شبکه برابر مقدار زیر است. اثر انگشت شش مرجع FEM نیز پیش از برازش بررسی شد.",
        "",
        "    e46687f8d50818329072eca1af7c70136fb9e3d314207f89e9427ccc140dfbf9",
        "",
        "[منشأ مدل، داده و اثر انگشت‌ها](../../experiments/untimed_extension/baseline/input_hashes.json) · "
        "[طرح دقیق رهاسازی و بودجه](runs/protocol.json)",
        "",
        "## خط مبنا",
        "",
        "کد اصلی پیوست با تنظیمات عمودی خودش اجرا شد. هر دو سطح نویز و دو تعداد ذره برای شش خانواده تکمیل شدند. "
        f"بزرگ‌ترین اختلاف خطای ورودی با جدول ارسالی {max(abs(float(r['supplied_inlet_error_percent'])-float(r['rerun_inlet_error_percent'])) for r in baseline):.6f} واحد درصد بود. "
         "بیشترین اختلاف به بتای باریکِ تمیز با چهار ذره مربوط است. علت دقیق این اختلاف از CSV قابل تشخیص نیست. تنظیمات و خروجی همهٔ شروع‌ها ثبت شده‌اند. "
        "این بازتولید تطابق عددی کامل با جدول ارسالی ندارد و هر دو مقدار ثبت شده‌اند.",
        "",
        "در دادهٔ نویزی، خطای مسیر دوباره نسبت به منحنی تمیزِ بازنمونه‌برداری‌شدهٔ اجرای بدون نویز محاسبه شد. "
        "مقادیر اصلی برنامه که نویز را در مرجع خطا وارد می‌کردند، در JSONهای خط مبنا حفظ شده‌اند.",
        "",
        "[جدول تطبیق خط مبنا](baseline_comparison.csv) · [تمام خروجی‌های خط مبنا](baseline/)",
        "",
        "## مقایسهٔ اصلی",
        "",
        "تعدادها ۲، ۴، ۶، ۸، ۱۰ و ۱۲ هستند. جفت‌ها تودرتو و میان بالا و پایین متوازن‌اند. "
        "در طرح گسترده، ارتفاع‌های سمت پایین ۰٫۰۳۵، ۰٫۰۷۰، ۰٫۱۶۰، ۰٫۲۸۰، ۰٫۴۰۰ و ۰٫۴۶۰ هستند. "
        "در طرح متمرکز، این ارتفاع‌ها ۰٫۴۶۰، ۰٫۴۷۰، ۰٫۴۸۰، ۰٫۴۸۵، ۰٫۴۹۰ و ۰٫۴۹۵ هستند. "
        "ارتفاع طرف بالا قرینهٔ هر مقدار نسبت به مرکز کانال است. مختصات محوری و سرعت‌های متناظر دو طرح یکسان‌اند. سرعت محوری اولیه صفر است.",
        "",
        "توقف مشترک در نخستین رسیدن به x/H=۰٫۶، y/H=۰٫۰۲۵ یا y/H=۰٫۹۷۵ انجام می‌شود. "
         "مسیرهای مرجع روی درون‌یابی دوخطی میدان FEM با DOP853 تولید شدند. "
        "سقف زمان بی‌بعد ۱۵ است. توقف پیش از دیواره و نوع رویداد ثبت می‌شود. "
        "بازپخش DOP853 از همین قانون مکانی استفاده می‌کند. مدت تخمینی ساعت و مدت واقعی بازپخش جدا ذخیره شده‌اند.",
        "",
        "نویز مکان با انحراف معیار ۰٫۰۰۰۲H و بذرهای ۶۴۱۸، ۳۹۴۲۱ و ۸۱۲۰۶ ساخته شد. "
        "برای هر ذره از SeedSequence([seed, particle_index]) استفاده شد. "
        "همان ماتریس نویز در تعدادها و طرح‌های متناظر به‌کار رفت. "
        "دادهٔ تمیز یک‌بار و دادهٔ نویزی برای هر سه بذر اجرا شد. "
        "مختصات خام ۴۰۱ نقطه‌ای، دادهٔ هموارشده و دادهٔ ورودی برازش جدا ذخیره شدند.",
        "",
        "هر برازش سه شروع و سقف ۳۵۰ تکرار برای هر شروع دارد. "
        "در تعدادهای بزرگ‌تر، یک شروع از پاسخ تعداد قبلی و دو شروع از ورودی خنثی و اغتشاش ثابت ساخته شدند. "
         "برای دو ذره، سه شروع خنثی و اغتشاش‌یافته استفاده شد. "
        "انتخاب پاسخ فقط بر کمترین هزینه میان پروفایل‌های نامنفی متکی است. پروفایل حقیقی، میدان FEM و زمان‌های حقیقی در انتخاب وارد نشده‌اند.",
        "",
         "از ۸۶۴ شروع، ۸۶۱ مورد همگرا شدند. دو شروع به سقف ۳۵۰ تکرار رسیدند و یک شروع با وضعیت ABNORMAL متوقف شد. "
        "هر ۲۸۸ پاسخ منتخب همگرا شد. موارد غیرهمگرا در [جدول جداگانه](failed_starts.csv) ثبت شده‌اند.",
        "",
        "دوازده ضریب شکل و سرعت میانگین مجهول‌اند. میدان اپراتور در تمام تابع هزینه حضور دارد. "
        "ساعت مماسی و انتگرال برداری استوکس از کد پیوست حفظ شدند. "
        "پوشش مکانی، تعداد ذرات و شروع گرم گسترش یافتند.",
        "",
        "آزمون مقدماتی با سرعت‌های متفاوت دو طرح انجام شد. برای مقایسهٔ اصلی، سرعت‌های متناظر یکسان شدند. "
        "خروجی‌های مقدماتی در جدول و پوشهٔ جدا حفظ شده‌اند. "
        "[شرح اصلاح طرح](design_correction.json) · [جدول همهٔ اجراهای مقدماتی](exploratory_runs.csv)",
        "",
        "## معیارها و انتخاب شکل‌ها",
        "",
        "خطای ورودی، نسبت L2 اختلاف پروفایل‌های دارای مقیاس مشترک به L2 مرجع است. "
        "برای مسیر، فاصلهٔ RMS متقارن تا پاره‌خط‌های منحنی تمیز FEM محاسبه می‌شود. "
        "میانه و بیشینهٔ این خطا روی ذرات جدا گزارش می‌شوند. مرجع ارزیابی برازش نویزی نیز مسیر تمیز است. "
        "برای تطبیق قرارداد CSV، منحنی تمیز با ۹۷ نقطهٔ طول قوس نمایش داده و سپس معیار فاصله با ۱۰۰۱ نمونه ارزیابی می‌شود.",
        "",
        "شش خانوادهٔ نمایشی از ابتدا مشخص بودند. نمایش اصلی فقط شامل تنظیماتی است که هر سه بذر آن‌ها بازپخش کامل، ورودی نامنفی و خطای ورودی زیر ۵٪ دارند. "
         "شکل اصلی از تنظیم مشترک با کمترین میانهٔ خطا میان حالت‌های واجد شرط استفاده می‌کند. "
        "این مقایسه پس از برازش انجام شد. طرح متمرکز با هشت ذره، میانهٔ ۲٫۰۹۶٪ و بیشینهٔ ۳٫۸۳۶٪ در ۱۸ برازش نویزی داشت. "
        "برای شکل تکمیلی کم‌ذره، کمترین تعداد ذرهٔ واجد شرط هر خانواده انتخاب شد. "
        "در تساوی تعداد، میانهٔ هزینهٔ برازش طرح را تعیین می‌کند. "
        "قاعدهٔ اولیهٔ نمایش فقط به دوازده ذرهٔ طرح گسترده محدود بود. "
        "این محدودیت برای نمایش تنظیمات کم‌ذرهٔ پایدار اصلاح شد و تاریخچهٔ آن ثبت شده است. "
        "این انتخاب صرفاً برای نمایش نتایج پس از برازش است و نامزدهای هر برازش با جواب حقیقی انتخاب نشده‌اند.",
        "",
        "[قاعده و تنظیمات منتخب](selection.json) · [طرح اولیهٔ نمایش](plot_plan.json) · "
        "[ثبت اصلاح قاعدهٔ نمایش](plot_plan_amendment.json)",
        "",
        "| پروفایل | طرح | تعداد ذره | میانهٔ خطای ورودی (%) | بیشینهٔ سه بذر (%) | میانهٔ خطای مسیر (% H) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name,c in selection["selected_cases"].items():
        rs=[r for r in rows if r["profile"]==name and r["layout"]==c["layout"]
            and int(r["count"])==c["count"] and float(r["noise_sigma_H"])>0]
        lines.append(f"| {names[name]} | {c['layout']} | {c['count']} | "
                     f"{median(float(r['inlet_error_percent']) for r in rs):.3f} | "
                     f"{max(float(r['inlet_error_percent']) for r in rs):.3f} | "
                     f"{median(float(r['median_path_error_percent_H']) for r in rs):.5f} |")
    lines += [
        "",
        "## مقایسهٔ روش زمان‌بندی",
        "",
        "در هشت آزمون تکمیلی، ساعت نهان هفت‌گرهی با ساعت مماسی مقایسه شد. "
        "دو خانوادهٔ بتای باریک و دوقله‌ای، دو ذره، دادهٔ تمیز و سه بذر نویز استفاده شدند. "
        "داده‌ها، سه شروع و سقف ۳۵۰ تکرار یکسان بود. "
        "هر روش بر اساس هزینهٔ خودش و اعتبار ورودی پاسخ را انتخاب کرد. "
        "تغییر روش برای همهٔ شرایط برتری یکسانی نشان نداد. "
        "مطالعهٔ اصلی روش مماسی پیوست را با مجهول‌های کمتر حفظ می‌کند. "
        "این مقایسهٔ محدود، ادعای بهینگی سراسری یک روش برای همهٔ مسئله‌ها ندارد.",
        "",
        "[نتایج هر هشت آزمون ساعت نهان](joint_clock_runs.csv) · [خروجی‌های خام و همهٔ شروع‌ها](joint_clock_comparison/)",
        "",
        "## خروجی‌ها",
        "",
         "- [جدول یکپارچهٔ هر ۳۵۶ اجرای تکمیل‌شده](completed_runs.csv)، [۲۸۸ اجرای اصلی](all_runs.csv) و [۸۶۴ شروع اصلی](all_starts.csv)",
        "- [خطای تک‌ذره‌ای و مدت‌ها](all_particle_errors.csv) و [رویدادها](events.csv)",
        "- [عدم همگرایی و موارد بالای آستانه](failure_and_threshold_log.csv)",
        "- [داده‌های هر اجرا](runs/) شامل ورودی بازسازی‌شده، پارامترها، مسیر تمیز، نویز خام، نقاط برازش، بازپخش و میدان سرعت و فشار",
        "- [مراجع FEM با اثر انگشت تأییدشده](inputs/)",
         "- [پروفایل‌های اصلی هشت‌ذره‌ای](../../figs/untimed_extension/robust_eight_inlets.pdf)، "
        "[نمونه‌های کم‌ذره](../../figs/untimed_extension/successful_inlets.pdf)، "
        "[جزئیات بازپخش](../../figs/untimed_extension/representative_paths.pdf) و "
        "[اثر تعداد و پوشش](../../figs/untimed_extension/errors_by_count.pdf)",
        "- [همهٔ منحنی‌های ورودی برحسب تعداد](../../figs/untimed_extension/all_inlets_by_count.pdf)، "
        "[همهٔ مسیرها](../../figs/untimed_extension/all_path_replays.pdf) و "
        "[جدول کامل PDF](../../figs/untimed_extension/complete_run_table.pdf)",
        "- [PDF پایان‌نامه](../../thesis.pdf)، [متن نتایج](../../chapters/results.tex)، "
        "[روش و اعتبارسنجی](../../chapters/theory.tex) و [نتیجه‌گیری](../../chapters/conclusions.tex)",
        "",
        "## بازتولید",
        "",
        "Python 3.12.14 و بسته‌های فایل requirements در اجرا استفاده شدند. کد خام پیوست در baseline حفظ شده است. "
        "مخزن مدل را در پوشه‌ای خارج از پایان‌نامه دریافت و روی کامیت مندرج در input_hashes قرار دهید. "
        "فرمان‌های زیر از ریشهٔ مخزن پایان‌نامه اجرا می‌شوند. FLOW مسیر همان مخزن و INPUTS پوشهٔ محلی ورودی‌های تأییدشده است.",
        "",
        "    python -m venv /workspace/scratch/untimed-venv",
        "    /workspace/scratch/untimed-venv/bin/pip install -r experiments/untimed_extension/requirements.txt",
         "    source /workspace/scratch/untimed-venv/bin/activate",
        "    export FLOW=/workspace/scratch/thesis-untimed-source",
        "    export INPUTS=/workspace/scratch/untimed-inputs",
        "    export PYTHONPATH=$FLOW",
        "    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1",
        "    python experiments/untimed_extension/prepare_inputs.py --flow-repository \"$FLOW\" --out \"$INPUTS\"",
        "    python experiments/untimed_extension/baseline/vertical_baseline.py --checkpoint \"$INPUTS/checkpoint.npz\" --references \"$INPUTS\" --out validation/untimed_extension/baseline",
        "    python experiments/untimed_extension/campaign.py --checkpoint \"$INPUTS/checkpoint.npz\" --references \"$INPUTS\"",
        "    python experiments/untimed_extension/verify_baseline.py",
        "    MPLCONFIGDIR=/tmp/untimed-mpl python experiments/untimed_extension/report.py",
        "    python experiments/untimed_extension/document.py",
        "",
        "فعال‌کردن محیط مجازی پیش از فرمان‌های Python لازم است. "
        "برای بازپخش آزمون ساعت نهان، گزینه‌های method=joint، counts=2 و profiles=beta5 twin_b3_r30 به campaign داده می‌شوند. "
        "برای آرشیو مقدماتی، exploratory_campaign.py تنظیمات سرعت قدیمی را بازیابی می‌کند. "
        "در زمان اجرای اصلی، دو گروه پروفایل و سپس چهار گروه با وابستگی‌های مستقل روی چهار هسته اجرا شدند.",
        "",
         "متن اصلی پایان‌نامه و نتیجه‌گیری با اعداد جدول‌های نهایی به‌روز شده‌اند. "
         "ساخت PDF از scripts/highlight_review.py با بسته‌های XeLaTeX محیط انجام می‌شود. "
        "محاسبهٔ نوارهای هایلایت در scripts/highlight_thesis.py برای متن چرخیدهٔ صفحات افقی اصلاح شد. "
        "این اصلاح، قاب مختصات صفحه و جهت سطر را هنگام رسم پس‌زمینه لحاظ می‌کند.",
    ]
    (DATA/"README_FA.md").write_text("\n".join(lines)+"\n")
    print("Supplementary report written.")


if __name__=="__main__":
    main()
