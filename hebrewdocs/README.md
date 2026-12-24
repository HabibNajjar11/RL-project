# Hebrew documents

Hebrew-language companions to the English report and slides. They are study and
presentation aids, not extra results: every number in them comes from the same
runs as `docs/report.pdf`.

| File | What it is |
|---|---|
| `RL_Project_Guide_Hebrew.pdf` | Full walkthrough of the project from first principles (20 pp): what reinforcement learning is, what each algorithm does, what we built, what we found, and prepared answers to likely questions. |
| `RL_Project_Slides_Hebrew.pdf` | Hebrew version of the talk (19 slides), in case the presentation is given in Hebrew. |

## Rebuilding

The PDFs are rendered from the HTML sources in this folder with headless Chrome.

```sh
# guide: assembles he1/he2/he3 into he_guide.html with a table of contents
python3 hebrewdocs/he_build.py
chrome --headless=new --no-pdf-header-footer \
       --print-to-pdf=hebrewdocs/RL_Project_Guide_Hebrew.pdf \
       file://$PWD/hebrewdocs/he_guide.html

# slides (figures are referenced from ../figures/)
chrome --headless=new --no-pdf-header-footer \
       --print-to-pdf=hebrewdocs/RL_Project_Slides_Hebrew.pdf \
       file://$PWD/hebrewdocs/he_slides.html
```

Rendering needs the Arial Hebrew font for correct right-to-left text, so it is
done on macOS. Opening `he_slides.html` directly in a browser also works.
