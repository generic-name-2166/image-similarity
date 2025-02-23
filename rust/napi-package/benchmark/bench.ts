import { readFile } from "node:fs/promises";

import { Bench } from "tinybench";

import { CvLibrary } from "../index.js";

const b = new Bench();

const gpu = new CvLibrary();

const signal: Buffer = await readFile(
  "../core-package/examples/source.data",
);
const template: Buffer = await readFile(
  "../core-package/examples/template.data",
);

b.add("ccoeff gpu", () => {
  gpu.matchTemplate(signal, 2160, 1080, template, 333, 239);
});

await b.run();

console.table(b.table());
