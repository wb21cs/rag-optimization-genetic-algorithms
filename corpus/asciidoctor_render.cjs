#!/usr/bin/env node
/*
 * Batch-render Git's AsciiDoc files to HTML with Asciidoctor.js.
 *
 * Usage: node corpus/asciidoctor_render.cjs jobs.json
 *
 * jobs.json is a list of {input, output, doctype}.  NODE_PATH must point at
 * the directory containing @asciidoctor/core (corpus/extract.py sets it).
 */

const fs = require("fs");
const path = require("path");
const asciidoctor = require("@asciidoctor/core")();

const jobsPath = process.argv[2];
if (!jobsPath) {
  console.error("usage: node asciidoctor_render.cjs jobs.json");
  process.exit(2);
}

const jobs = JSON.parse(fs.readFileSync(jobsPath, "utf8"));
const attributes = {
  "compat-mode": "",
  tabsize: 8,
  litdd: "--",
  docinfo: "shared",
  "attribute-missing": "drop",
  "git-relative-html-prefix": "../",
};

let failed = 0;
for (const job of jobs) {
  try {
    const doc = asciidoctor.loadFile(job.input, {
      safe: "safe",
      backend: "html5",
      doctype: job.doctype || "manpage",
      attributes,
    });
    fs.mkdirSync(path.dirname(job.output), { recursive: true });
    fs.writeFileSync(job.output, doc.convert());
  } catch (error) {
    failed += 1;
    console.error(`${job.input}: ${error.message}`);
  }
}

if (failed) {
  console.error(`${failed} of ${jobs.length} documents failed`);
  process.exit(1);
}
