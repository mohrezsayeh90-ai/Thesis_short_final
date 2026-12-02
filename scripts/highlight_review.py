"""Build the thesis and render source-selected review passages in yellow."""
import json
from pathlib import Path
import subprocess

import fitz

from highlight_thesis import MARKER_INK, highlight_bands, lines, matching_layout

ROOT = Path(__file__).resolve().parents[1]


def review_bands(page):
    bands = list(highlight_bands(page))
    previous = None
    for line in sorted(lines(page), key=lambda item: item['bbox'][1]):
        spans = line['spans']
        rect = fitz.Rect(line['bbox'])
        colored = spans and all(span['color'] == MARKER_INK for span in spans)
        # XePersian can reset the color of a short final RTL line at a group end.
        # Recover that line only when it directly continues a fully marked line.
        if previous is not None and spans and all(span['color'] == 0 for span in spans):
            prior, baseline, size = previous
            current_baseline = max(span['origin'][1] for span in spans)
            continues = (
                prior.x0 < 90 and prior.x1 > page.rect.width - 95
                and rect.x0 > page.rect.width * .42
                and rect.x1 > page.rect.width - 80
                and 0 < current_baseline - baseline < 1.9 * size
            )
            if continues:
                bands.append(fitz.Rect(rect.x0 - .6, current_baseline - .86 * size,
                                       rect.x1 + .6, current_baseline + .22 * size))
        previous = (rect, max(span['origin'][1] for span in spans),
                    max(span['size'] for span in spans)) if colored else None
    return bands


def build(source, folder):
    for subfolder in ('chapters', 'front/template', 'bibs'):
        (folder / subfolder).mkdir(parents=True, exist_ok=True)
    styles = folder / 'styles'
    if not styles.exists():
        styles.symlink_to(ROOT / 'styles', target_is_directory=True)
    subprocess.run([
        'latexmk', '-xelatex', f'-outdir={folder}', '-interaction=nonstopmode',
        '-halt-on-error', '-file-line-error', str(source),
    ], cwd=ROOT, check=True)


def main():
    normal_folder = ROOT / 'build'
    build(ROOT / 'thesis.tex', normal_folder)
    marker_source = normal_folder / 'review-marker-input.tex'
    marker_source.write_text('\\def\\ReviewConcernMarker{1}\n\\input{thesis.tex}\n')
    marker_folder = normal_folder / 'review-marker'
    build(marker_source, marker_folder)
    output = ROOT / 'thesis.pdf'
    temporary = normal_folder / 'highlighted-review.pdf'
    review = []
    with fitz.open(normal_folder / 'thesis.pdf') as normal, fitz.open(
        marker_folder / 'review-marker-input.pdf'
    ) as marker:
        if len(normal) != len(marker):
            raise ValueError('Review and normal builds have different page counts.')
        for index, (base, mask) in enumerate(zip(normal, marker, strict=True)):
            bands = review_bands(mask)
            if not bands:
                continue
            if not matching_layout(base, mask):
                raise ValueError(f'Text layout changed on PDF page {index + 1}.')
            background = base.new_shape()
            for band in bands:
                background.draw_rect(band)
            background.finish(color=None, fill=(1, 1, 0))
            background.commit(overlay=False)
            review.append({'pdf_page': index + 1, 'printed_page': base.get_label(),
                           'bands': [list(rect) for rect in bands]})
        if not review:
            raise ValueError('No review passages were selected.')
        from review_current_thesis import mark
        mark(normal)
        normal.save(temporary, garbage=3, deflate=True)
    temporary.replace(output)
    (normal_folder / 'review-highlights.json').write_text(json.dumps(review, indent=2))
    print(f'Yellow review highlights on {len(review)} pages.')


if __name__ == '__main__':
    main()
