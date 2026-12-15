"""Bundle the existing live demos and twelve original Chapter 4 figures."""

import base64
import io
import json
import re
from pathlib import Path

import fitz
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIGURES = [
    (1, "۴–۱", "مسیر ذره در کانال مستقیم", "پیش‌بینی PINN و حل مستقل DOP853 در چهار رهاسازی.", "figs/persian_panels/27-P02_trajectories.pdf"),
    (1, "۴–۴", "آرایش حروف S، C و T", "مسیرهای بازپخش مستقل و آرایش نهایی حروف.", "figs/parametric_particle_pinn/F05_letters_replay.pdf"),
    (1, "۴–۶", "چهار آرایش تصویری", "هدف و بازپخش اردک، ماهی، پروانه و لاک‌پشت.", "figs/formation_refresh/boundary_interior_formations.pdf"),
    (2, "۴–۱۲", "پیش‌بینی میدان برای ورودی‌های مختلف", "مرجع اجزای محدود، پیش‌بینی شبکه و اختلاف در پنج ورودی.", "figs/chapter4/forward-flow-314k-fields-01-05.pdf"),
    (2, "۴–۲۰", "بازسازی ورودی با افزایش تعداد ذرات", "پروفایل تقریباً تخت در دو طرح رهاسازی تصادفی و ترکیبی.", "New_Adaptive_Particle_Results/inverse_rewrite/figures/flat30.pdf"),
    (2, "۴–۲۷", "بازسازی ورودی از هندسهٔ مسیرها", "بازسازی پروفایل‌ها با هشت ذره و رهاسازی متمرکز.", "figs/untimed_extension/robust_eight_inlets.pdf"),
    (3, "۴–۳۲", "پیش‌بینی مسیر مغناطیسی", "تحریک منابع و مقایسهٔ پاسخ شبکه با بازپخش مستقل در چهار نمونه.", "figs/persian_panels/52-forward-magnetic-paths.pdf"),
    (3, "۴–۳۶", "هدایت مغناطیسی به نه مسیر هدف", "مسیر هدف، پیش‌بینی شبکه و بازپخش مستقل در هر پنل.", "figs/persian_panels/56-inverse-magnetic-nine-targets.pdf"),
    (3, "۴–۳۷", "فرمان دو منبع مغناطیسی", "تحریک‌های طراحی‌شدهٔ منبع چپ و راست برای نه مسیر.", "figs/persian_panels/57-inverse-magnetic-nine-commands.pdf"),
    (4, "۴–۴۱", "میدان سرعت در کانال با دیوارهٔ متغیر", "سرعت محوری مرجع، پیش‌بینی و اختلاف برای پنج هندسه.", "figs/chapter4/wall-forward-selected-u.pdf"),
    (4, "۴–۴۴", "خطای پیش‌بینی میدان در بیست هندسه", "مقایسهٔ میدان‌های پیش‌بینی‌شده با حل اجزای محدود.", "figs/chapter4/wall-forward-errors-442400.pdf"),
    (4, "۴–۴۶", "طراحی دیواره برای رسیدن به هدف خروج", "۱۵ طرح برای سه زمان پاسخ ذره و پنج ارتفاع هدف.", "validation/flow_refresh_314000/wall/wall-inverse-stokes-overview.pdf"),
]


def original_figure(path):
    with fitz.open(ROOT / path) as document:
        page = document[0]
        scale = 2400 / max(page.rect.width, page.rect.height)
        raster = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    image = Image.frombytes("RGB", (raster.width, raster.height), raster.samples)
    data = io.BytesIO()
    image.save(data, format="WEBP", lossless=True, method=5)
    return "data:image/webp;base64," + base64.b64encode(data.getvalue()).decode("ascii")


def main():
    demos = {name: (HERE / file).read_text() for name, file in [
        ("particle", "03-particle-results.html"), ("channel", "04-channel-results.html")
    ]}
    figures = [
        dict(phase=phase, number=number, title=title, caption=caption,
             original=path, image=original_figure(path))
        for phase, number, title, caption, path in FIGURES
    ]
    page = HERE / "05-defense-results.html"
    html = page.read_text()
    asset = json.dumps({"demos": demos, "figures": figures}, ensure_ascii=False, separators=(",", ":"))
    asset = asset.replace("<", "\\u003c")
    html, count = re.subn(r'(<script id="bundle" type="application/json">).*?(</script>)',
                          lambda m: m[1]+asset+m[2], html, flags=re.S)
    assert count == 1
    font = re.search(r"@font-face\s*\{[^}]+\}", demos["particle"])[0]
    license_text = re.search(r"<!-- Vazirmatn is distributed.*?-->", demos["particle"], re.S)[0]
    html = re.sub(r"(?<=<!-- font:start -->).*?(?=<!-- font:end -->)",
                  lambda _: f"\n{license_text}\n<style>{font}</style>\n", html, flags=re.S)
    page.write_text(html)


if __name__ == "__main__":
    main()
