# Persian panel labels

These PDF figures replace panel identifiers with Persian letters. The original plots and numerical content remain in their source assets. Each matching `.tex` file typesets the label overlay; `labels.json` records its source and coordinates.

Compile a figure from the repository root with XeLaTeX, for example:

```sh
mkdir -p build/persian_panels
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build/persian_panels figs/persian_panels/14-deeponet-flow-forward.tex
```

Copy the resulting PDF into this directory after checking it. Revised captions and panel references are in the corresponding chapter sources.
