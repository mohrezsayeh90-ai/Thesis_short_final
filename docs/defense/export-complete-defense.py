"""Assemble the defense sections and results in their presentation order."""

import json
import re
from pathlib import Path

from export_defense_figures import literature_slides, results_slides


HERE = Path(__file__).resolve().parent
FILES = {
    "applications": "01-applications.html",
    "ai": "02-ai-literature.html",
    "particle": "03-particle-results.html",
    "channel": "04-channel-results.html",
}
APPLICATIONS = [
    "شمارش سلول‌ها", "جداسازی ذرات", "هدایت مغناطیسی", "آرایش چند ذره",
    "دارورسانی هدفمند", "قطره‌های میکروسیالی", "پایش جریان",
]
AI = [
    "قید نرم و قید سخت", "نمونه‌برداری تطبیقی", "وزن‌دهی گرادیانی", "آموزش مرحله‌ای",
    "تغییر بهینه‌ساز در میانهٔ آموزش", "بهینه‌ساز SOAP", "معماری PirateNet",
]


def interactive_slides(key, titles):
    return [dict(section=key, kind=key, title=title, case=i) for i, title in enumerate(titles)]


def main():
    pages = {kind: (HERE / name).read_text() for kind, name in FILES.items()}
    slides = [
        *interactive_slides("applications", APPLICATIONS),
        *literature_slides(HERE),
        *interactive_slides("ai", AI),
        *results_slides(HERE),
    ]
    target = HERE / "06-complete-defense.html"
    html = target.read_text()
    payload = json.dumps(dict(pages=pages, slides=slides), ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c")
    html, count = re.subn(
        r'(<script id="deck-data" type="application/json">).*?(</script>)',
        lambda match: match[1] + payload + match[2], html, flags=re.S,
    )
    assert count == 1
    font = re.search(r"@font-face\s*\{[^}]+\}", pages["particle"])[0]
    license_text = re.search(r"<!-- Vazirmatn is distributed.*?-->", pages["particle"], re.S)[0]
    html = re.sub(
        r"(?<=<!-- font:start -->).*?(?=<!-- font:end -->)",
        lambda _: f"\n{license_text}\n<style>{font}</style>\n", html, flags=re.S,
    )
    target.write_text(html)


if __name__ == "__main__":
    main()
