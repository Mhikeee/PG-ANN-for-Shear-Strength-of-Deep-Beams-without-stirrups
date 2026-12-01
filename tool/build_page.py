"""Build the shear tool page from page_template.html + tool_core.js + model.json.

    python TOOL/build_page.py

Outputs:
  TOOL/shear_tool.html        self-contained (model inlined), opens offline by double-click
  TOOL/artifact/index.html    the same page body, loads model.json beside it (published artifact)
  TOOL/artifact/model.json    copy of the model
  TOOL/site/                  index.html (full document) + model.json + .nojekyll, for GitHub Pages
"""
from __future__ import annotations

import shutil
from pathlib import Path

TOOL = Path(__file__).resolve().parent
SKELETON = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n</head>\n<body>\n{body}\n</body>\n</html>\n')


def main():
    tpl = (TOOL / "page_template.html").read_text(encoding="utf-8")
    core = (TOOL / "tool_core.js").read_text(encoding="utf-8")
    model = (TOOL / "model.json").read_text(encoding="utf-8")
    assert "</script" not in core and "</script" not in model
    page = tpl.replace("<!--CORE-->", "<script>\n" + core + "\n</script>")
    offline = page.replace("<!--MODEL-->", "<script>window.__MODEL__=" + model + ";</script>")
    (TOOL / "shear_tool.html").write_text(SKELETON.format(body=offline), encoding="utf-8")
    art = TOOL / "artifact"
    art.mkdir(exist_ok=True)
    (art / "index.html").write_text(page.replace("<!--MODEL-->", ""), encoding="utf-8")
    shutil.copyfile(TOOL / "model.json", art / "model.json")
    site = TOOL / "site"   # GitHub Pages: full HTML document, loads model.json beside it
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text(SKELETON.format(body=page.replace("<!--MODEL-->", "")), encoding="utf-8")
    shutil.copyfile(TOOL / "model.json", site / "model.json")
    (site / ".nojekyll").write_text("", encoding="utf-8")
    for p in (TOOL / "shear_tool.html", art / "index.html", site / "index.html"):
        print(f"{p.relative_to(TOOL)}: {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
