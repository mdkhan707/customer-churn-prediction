// Verifies that the TypeScript inference code reproduces scikit-learn's predictions.
// Uses test vectors exported by ml/run_pipeline.py. Run: npm run verify-model
import { readFileSync, mkdirSync, writeFileSync } from "node:fs";
import { execSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const out = path.join(root, ".verify");
mkdirSync(out, { recursive: true });

// Compile src/lib/model.ts to plain JS with tsc (JSON imports resolved to files).
const src = readFileSync(path.join(root, "src/lib/model.ts"), "utf8")
  .replace('import modelJson from "@/data/model.json";', 'import { createRequire } from "node:module"; const require = createRequire(import.meta.url); const modelJson = require("../src/data/model.json");')
  .replace('import explainerJson from "@/data/explainer.json";', 'const explainerJson = require("../src/data/explainer.json");');
writeFileSync(path.join(out, "model.ts"), src);
execSync(`npx tsc ${path.join(out, "model.ts")} --target es2020 --module es2020 --moduleResolution bundler --skipLibCheck --outDir ${out}`, { stdio: "inherit", cwd: root });

const lib = await import(pathToFileURL(path.join(out, "model.js")).href);
const vectors = JSON.parse(readFileSync(path.join(root, "src/data/test-vectors.json"), "utf8"));
let maxErr = 0;
for (const v of vectors) {
  const parsed = lib.parseCustomer(v.input);
  if (!parsed.ok) throw new Error(parsed.error);
  maxErr = Math.max(maxErr, Math.abs(lib.predict(parsed.value) - v.expected));
}
// explanation must add up exactly to the logit of the explainer model
const c = lib.parseCustomer(vectors[0].input).value;
const e = lib.explain(c);
const logit = e.baseline + e.contributions.reduce((s, x) => s + x.logit, 0);
const pExpl = 1 / (1 + Math.exp(-logit));
const pLr = lib.predictWith(lib.EXPLAINER, c);
console.log(`checked ${vectors.length} vectors · max |sklearn - ts| = ${maxErr.toExponential(2)} · explanation sum error = ${Math.abs(pExpl - pLr).toExponential(2)}`);
if (maxErr > 1e-6 || Math.abs(pExpl - pLr) > 1e-9) {
  console.error("FAILED");
  process.exit(1);
}
console.log("OK");
