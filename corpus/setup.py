#!/usr/bin/env python3
"""Install the local toolchains used by corpus/extract.py.

Everything lands under ``.tools/`` (git-ignored); no root access is needed.
Run ``python corpus/fetch.py`` first so the Python Doc requirements and the
Docker npm lockfile are available.

    python corpus/setup.py

The script is idempotent and skips work that is already done.  It needs
``uv``, ``node``/``npm``, ``perl``, ``xmllint`` and ``xsltproc`` on PATH.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parent
REPO_ROOT = CORPUS_DIR.parent
TOOLS = REPO_ROOT / ".tools"
SHARE = TOOLS / "share"
CACHE = TOOLS / "cache"

HUGO_VERSION = "0.171.0"
ASCIIDOCTOR_CLI_VERSION = "4.0.0"
DOCBOOK_XSL_VERSION = "1.79.2"

DOCBOOK_XSL_URL = (
    "https://github.com/docbook/xslt10-stylesheets/releases/download/"
    f"release/{DOCBOOK_XSL_VERSION}/docbook-xsl-{DOCBOOK_XSL_VERSION}.zip"
)
DOCBOOK_XML_URL = "https://www.oasis-open.org/docbook/xml/4.5/docbook-xml-4.5.zip"


def run(cmd: list[str], *, cwd: Path | None = None, check: bool = True) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=check)


def download(url: str, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        print(f"downloading {url}")
        request = urllib.request.Request(url, headers={"User-Agent": "ragopt-corpus"})
        with urllib.request.urlopen(request, timeout=120) as response:
            target.write_bytes(response.read())
    return target


def python_bin() -> Path:
    if os.name == "nt":
        return TOOLS / "venv" / "Scripts" / "python.exe"
    return TOOLS / "venv" / "bin" / "python"


def setup_python() -> None:
    requirements = CORPUS_DIR / "data" / "python" / "Doc" / "requirements.txt"
    if not requirements.exists():
        print("python: skipped (run corpus/fetch.py first)")
        return
    if not python_bin().exists():
        run(["uv", "venv", "--python", "3.13", str(TOOLS / "venv")])
    run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python_bin()),
            "-r",
            str(requirements),
        ]
    )


def setup_node_tools() -> None:
    package = TOOLS / "package.json"
    if not package.exists():
        package.write_text(
            '{\n  "name": "ragopt-corpus-tools",\n  "private": true\n}\n',
            encoding="utf-8",
        )
    run(
        [
            "npm",
            "install",
            "--no-audit",
            "--no-fund",
            f"hugo-extended@{HUGO_VERSION}",
            f"@asciidoctor/cli@{ASCIIDOCTOR_CLI_VERSION}",
        ],
        cwd=TOOLS,
    )
    # npm 11+ blocks postinstall scripts unless approved; run Hugo's installer
    # explicitly so the binary is present regardless of npm's policy.
    hugo_install = TOOLS / "node_modules" / "hugo-extended" / "postinstall.js"
    if hugo_install.exists():
        run(["node", str(hugo_install)], cwd=TOOLS)


def _extract_zip(archive: Path, target: Path, *, strip_top: bool) -> None:
    if target.exists() and any(target.iterdir()):
        print(f"already extracted: {target}")
        return
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        names = zipped.namelist()
        roots = {name.split("/")[0] for name in names if "/" in name}
        strip = strip_top and len(roots) == 1
        for info in zipped.infolist():
            name = info.filename
            if strip:
                name = name.split("/", 1)[1] if "/" in name else ""
            if not name:
                continue
            destination = target / name
            if info.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(zipped.read(info))


def setup_docbook() -> None:
    xsl_zip = download(DOCBOOK_XSL_URL, CACHE / f"docbook-xsl-{DOCBOOK_XSL_VERSION}.zip")
    _extract_zip(xsl_zip, SHARE / f"docbook-xsl-{DOCBOOK_XSL_VERSION}", strip_top=True)
    xml_zip = download(DOCBOOK_XML_URL, CACHE / "docbook-xml-4.5.zip")
    _extract_zip(xml_zip, SHARE / "docbook-xml-4.5", strip_top=False)


def setup_docker_node_modules() -> None:
    docker = CORPUS_DIR / "data" / "docker"
    if not (docker / "package-lock.json").exists():
        print("docker: skipped (run corpus/fetch.py first)")
        return
    if (docker / "node_modules").exists():
        print("docker: node_modules already present")
        return
    run(
        ["npm", "ci", "--ignore-scripts", "--no-audit", "--no-fund"],
        cwd=docker,
    )


def verify() -> int:
    missing = [
        name
        for name in ("uv", "node", "npm", "perl", "xmllint", "xsltproc")
        if not shutil.which(name)
    ]
    hugo = TOOLS / "node_modules" / "hugo-extended" / "bin" / "hugo"
    sphinx = python_bin().parent / ("sphinx-build.exe" if os.name == "nt" else "sphinx-build")
    if not hugo.exists():
        missing.append("hugo")
    if not sphinx.exists():
        missing.append("sphinx-build")
    xsl = SHARE / f"docbook-xsl-{DOCBOOK_XSL_VERSION}"
    if not (xsl / "xhtml" / "chunk.xsl").exists() and not (xsl / "html" / "chunk.xsl").exists():
        missing.append("docbook-xsl")
    if not (SHARE / "docbook-xml-4.5" / "docbookx.dtd").exists():
        missing.append("docbook-xml")
    if missing:
        print("missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    print("all corpus tools installed")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--skip-docker", action="store_true", help="do not install Docker's npm deps"
    )
    args = parser.parse_args(argv)

    TOOLS.mkdir(parents=True, exist_ok=True)
    setup_python()
    setup_node_tools()
    setup_docbook()
    if not args.skip_docker:
        setup_docker_node_modules()
    return verify()


if __name__ == "__main__":
    raise SystemExit(main())
