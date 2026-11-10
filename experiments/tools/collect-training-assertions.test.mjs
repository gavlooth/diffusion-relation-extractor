import test from 'node:test';
import assert from 'node:assert/strict';
import { baselineTarget, recordHash, readFullRecordAfterByte } from './collect-training-assertions.mjs';
import { mkdtemp, open, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';

const endpoint = (start_byte, end_byte) => ({ start_byte, end_byte });
function record() {
  return { source: 'redfm', entities: [
    { mentions: [{ start: 1, end: 4 }] },
    { mentions: [{ start: 14, end: 18 }] },
    { mentions: [{ start: 20, end: 24 }] },
  ], relations: [{ subject: 0, object: 1, label: 'redfm:r' }] };
}

test('unrated predicates and nested entity fragments stay unknown on a partial source', () => {
  const r = record();
  assert.equal(baselineTarget(r, endpoint(1,4), endpoint(14,18), 'redfm:r').value, true);
  assert.equal(baselineTarget(r, endpoint(1,4), endpoint(14,18), 'redfm:other').value, null);
  assert.equal(baselineTarget(r, endpoint(2,3), endpoint(14,18), 'redfm:r').value, null);
  assert.equal(baselineTarget(r, endpoint(20,24), endpoint(14,18), 'redfm:r').value, null);
});

test('exact and ambiguous entity matches take precedence over overlapping mention edges', () => {
  const r = record();
  assert.equal(baselineTarget(r, endpoint(0,5), endpoint(14,18), 'redfm:r').value, false);
  r.entities[2].mentions.push({ start: 0, end: 5 });
  assert.equal(baselineTarget(r, endpoint(0,5), endpoint(14,18), 'redfm:r').value, null);
  r.entities.push({ mentions: [{ start: 14, end: 18 }] });
  assert.equal(baselineTarget(r, endpoint(1,4), endpoint(14,18), 'redfm:r').value, null);
  assert.equal(baselineTarget(r, endpoint(0,2), endpoint(14,18), 'redfm:r').value, false);
});

test('negative-only annotations do not turn mention overlaps into false assertions', () => {
  const r = record();r.relations[0].label = 'NO_RELATION';
  assert.equal(baselineTarget(r, endpoint(0,5), endpoint(14,18), 'redfm:r').value, null);
});

test('record identity preserves floating metadata type while ignoring JSON object key order', () => {
  const r = {id:'one',text:'A B',entities:[
    {id:0,mentions:[{start:0,end:1,text:'A'}],entity_type:'UNK',source_id:null},
    {id:1,mentions:[{start:2,end:3,text:'B'}],entity_type:'UNK',source_id:null},
  ],relations:[{subject:0,object:1,label:'redfm:r',evidence:[],evidence_granularity:null,metadata:{confidence:1}}],language:'en',source:'redfm',split:'train',licence:'CC-BY-SA-4.0',annotation_quality:'human_filtered',text_origin:'released_raw_text',source_id:null,source_title:null,converter_version:'relations-1'};
  const integer = JSON.stringify(r);
  const floating = integer.replace('"confidence":1', '"confidence":1.0');
  const reordered = JSON.stringify(Object.fromEntries(Object.entries(r).reverse())).replace('"confidence":1', '"confidence":1.0');
  assert.notEqual(recordHash(integer), recordHash(floating));
  assert.equal(recordHash(floating), recordHash(reordered));
});

test('byte seeks discard partial UTF-8 rows and preserve a row across read chunks', async () => {
  const directory = await mkdtemp(path.join(tmpdir(), 'dre-byte-record-'));
  const filename = path.join(directory, 'train.jsonl');
  const text = 'x'.repeat(65518) + '🧪';
  const first = Buffer.from(JSON.stringify({id:'first',text}) + '\n');
  const second = Buffer.from(JSON.stringify({id:'second',text:'ñ'}) + '\n');
  await writeFile(filename, Buffer.concat([first, second]));
  const file = await open(filename, 'r');
  try {
    const initial = await readFullRecordAfterByte(file, 0, first.length + second.length);
    assert.deepEqual(JSON.parse(initial.raw), {id:'first',text});
    const next = await readFullRecordAfterByte(file, first.length - 4, first.length + second.length);
    assert.equal(next.record_start_byte, first.length);
    assert.deepEqual(JSON.parse(next.raw), {id:'second',text:'ñ'});
    assert.equal(await readFullRecordAfterByte(file, first.length + second.length - 2, first.length + second.length), null);
  } finally { await file.close(); await rm(directory, {recursive:true}); }
});

test('a complete final record without a newline is readable from offset zero', async () => {
  const directory = await mkdtemp(path.join(tmpdir(), 'dre-byte-eof-'));
  const filename = path.join(directory, 'train.jsonl');
  const bytes = Buffer.from(JSON.stringify({id:'only',text:'শেষ'}));
  await writeFile(filename, bytes);
  const file = await open(filename, 'r');
  try {
    assert.deepEqual(JSON.parse((await readFullRecordAfterByte(file, 0, bytes.length)).raw), {id:'only',text:'শেষ'});
    assert.equal(await readFullRecordAfterByte(file, 1, bytes.length), null);
  } finally { await file.close(); await rm(directory, {recursive:true}); }
});
