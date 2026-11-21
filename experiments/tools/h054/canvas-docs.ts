// H054 tier 0, pass 1: one row per prepared document (train and validation splits):
// split, source, language, tokens N (training tokenizer), labelled distinct facts L.
// Tokenisation as .agents/tf-data-stats.ts in dre-training-findings (spm_encode on the NFC text,
// line by line, exact for this model). Documents over 512 tokens are kept with their N and
// marked by the analysis (the loader skips them).
// Usage: bun canvas-docs.ts <prepared root> <spm_encode> <tokenizer.model> <lib dir> <out.tsv> [workers]
const [root, encoder, model, lib, out, workersArg, shardArg] = Bun.argv.slice(2);
const workers = Number(workersArg ?? 8);
const [shard, shards] = (shardArg ?? "0/1").split("/").map(Number); // this process takes ranges with index % shards == shard
const CHUNK = 4000;
const files = (await Array.fromAsync(new Bun.Glob("*/*/{train,validation}.jsonl").scan({ cwd: root }))).sort();
const encoderBytes = new TextEncoder();

async function tokenCounts(texts: string[]): Promise<number[]> {
  const lines: string[] = []; const owner: number[] = [];
  texts.forEach((text, index) => { for (const line of text.split("\n")) { lines.push(line); owner.push(index); } });
  const process = Bun.spawn([encoder, `--model=${model}`, "--output_format=piece"], {
    stdin: "pipe", stdout: "pipe", env: { ...Bun.env, LD_LIBRARY_PATH: lib } });
  process.stdin.write(lines.join("\n") + "\n"); process.stdin.end();
  const output = (await new Response(process.stdout).text()).split("\n");
  if ((await process.exited) !== 0) throw new Error("spm_encode failed");
  const counts = texts.map(() => 0); const bytes = texts.map(() => 0);
  lines.forEach((line, index) => {
    const document = owner[index];
    if (index > 0 && owner[index - 1] === document) { counts[document]++; bytes[document]++; } // "\n" byte-fallback token
    const pieces = output[index] === "" ? [] : output[index].split(" ");
    for (const piece of pieces) {
      counts[document]++;
      bytes[document] += /^<0x[0-9A-F]{2}>$/.test(piece) ? 1 : encoderBytes.encode(piece.replaceAll("\u2581", " ")).length;
    }
  });
  texts.forEach((text, index) => {
    if (bytes[index] !== encoderBytes.encode(text).length) throw new Error(`token bytes ${bytes[index]} != text bytes`);
  });
  return counts;
}

type PreparedRecord = { text: string; relations: { subject: number; object: number; label: string }[] };
const sink = Bun.file(out).writer();
let documents = 0;
// One task per byte range of a file; a line belongs to the range its first byte falls in.
async function measure([file, start, end]: [string, number, number]) {
  const [source, language, name] = file.split("/");
  const split = name.replace(".jsonl", "");
  const reader = Bun.file(`${root}/${file}`).slice(Math.max(0, start - 1)).stream();
  const decoder = new TextDecoder();
  let offset = Math.max(0, start - 1); // byte offset of `pending[0]`
  let pending = new Uint8Array(0); let skipFirst = start > 0; let batch: PreparedRecord[] = [];
  const flush = async () => {
    if (batch.length === 0) return;
    const counts = await tokenCounts(batch.map((record) => record.text.normalize("NFC")));
    let text = "";
    batch.forEach((record, index) => {
      const facts = new Set(record.relations.map((r) => `${r.subject}|${r.object}|${r.label}`)).size;
      text += `${split}\t${source}\t${language}\t${counts[index]}\t${facts}\n`;
    });
    sink.write(text); documents += batch.length; batch = [];
  };
  let done = false;
  for await (const chunk of reader) {
    const joined = new Uint8Array(pending.length + chunk.length); joined.set(pending); joined.set(chunk, pending.length);
    let from = 0;
    for (let index = joined.indexOf(10); index >= 0; index = joined.indexOf(10, from)) {
      const lineStart = offset + from;
      if (skipFirst) { skipFirst = false; from = index + 1; continue; } // byte start-1 up to the first newline
      if (lineStart >= end) { done = true; break; }
      const line = decoder.decode(joined.subarray(from, index));
      if (line.trim()) batch.push(JSON.parse(line));
      if (batch.length >= CHUNK) await flush();
      from = index + 1;
    }
    if (done) break;
    pending = joined.slice(from); offset += from;
  }
  if (!done && !skipFirst && pending.length > 0 && offset < end) {
    const line = decoder.decode(pending); if (line.trim()) batch.push(JSON.parse(line));
  }
  await flush();
  console.error(`${file} ${start} done; documents ${documents}`);
}
const RANGE = 128 * 1024 * 1024;
const queue: [string, number, number][] = [];
for (const file of files) {
  const size = Bun.file(`${root}/${file}`).size;
  for (let start = 0; start < size; start += RANGE) queue.push([file, start, Math.min(size, start + RANGE)]);
}
queue.sort((a, b) => (b[2] - b[1]) - (a[2] - a[1]) || a[0].localeCompare(b[0]) || a[1] - b[1]);
for (let index = queue.length - 1; index >= 0; index--) if (index % shards !== shard) queue.splice(index, 1);
await Promise.all(Array.from({ length: workers }, async () => { for (let task; (task = queue.shift()); ) await measure(task); }));
await sink.end();
console.error(`all done; documents ${documents}`);
