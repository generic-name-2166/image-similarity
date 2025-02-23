import { readFile } from "node:fs/promises";

import { CvLibrary } from "./index.js";

const gpu = new CvLibrary();

const signal: Buffer = await readFile("../core-package/examples/source.data");
/* const template: Buffer = await readFile(
  "../core-package/examples/template.data",
); */

const start = Bun.nanoseconds();

// const extremes = gpu.matchTemplate(signal, 2160, 1080, template, 333, 239);
const _buffer = gpu.lumaOcl(signal, 2160, 1080);
/* const _buffer = gpu.lumaVk(signal, 2160, 1080); */

const elapsed = Bun.nanoseconds() - start;

console.info("Simple test passed: ", elapsed / 1_000_000, "milliseconds");
