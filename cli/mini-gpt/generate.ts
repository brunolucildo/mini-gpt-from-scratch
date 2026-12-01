/**
 * CLI: npx tsx cli/mini-gpt/generate.ts --prompt="attention lets"
 *
 * Raw next-token continuation of a learned prefix.
 * Stops at newline (how sentences were trained). Use --tokens=N to keep going.
 *
 * For questions (“what is attention?”), use cli/mini-gpt/chat.ts instead.
 */

import path from "node:path";
import ps from "node:process";
import { loadModel } from "../../src/mini-gpt";
import { generate } from "../../src/train-gpt";

const root = ps.cwd();
const modelPath = path.join(root, "models", "mini-gpt.json");

const promptArg = process.argv.find((a) => a.startsWith("--prompt="));
const prompt = promptArg
  ? promptArg.slice("--prompt=".length).replace(/\\n/g, "\n")
  : "attention lets";

const tempArg = process.argv.find((a) => a.startsWith("--temperature="));
const temperature = tempArg ? Number(tempArg.split("=")[1]) : 0.2;

const tokensArg = process.argv.find((a) => a.startsWith("--tokens="));
// Default short: one sentence. Pass --tokens=120 to sample past the first \n.
const maxNewTokens = tokensArg ? Number(tokensArg.split("=")[1]) : 80;

const { model, tokenizer } = loadModel(modelPath);
const out = generate(model, tokenizer, prompt, {
  maxNewTokens,
  temperature,
  // Training windows end with \n — without this, post-sentence sampling is noise.
  stopChars: ["\n"],
});

console.log(out.trimEnd());
