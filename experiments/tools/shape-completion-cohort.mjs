#!/usr/bin/env bun
// Prospective input-only selection: no checkpoint predictions are read.
import {readFile,writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
const [source,target]=process.argv.slice(2);if(!source||!target)throw Error('Usage: shape-completion-cohort.mjs NATIVE_SELECTION.json FIXED_COHORT.json');
const bytes=await readFile(source),cohort=JSON.parse(bytes);
if(cohort.batches.length!==10)throw Error('Expected the model-independent ten-batch native selection');
const batches=cohort.batches.map(batch=>{
 if(batch.documents!==batch.records.length)throw Error('Native document count differs from records');
 const records=batch.records.slice(0,90),projected=records.length!==batch.records.length;
 return {...batch,native_documents:batch.documents,native_tokens:batch.tokens,documents:records.length,
  tokens:projected?null:batch.tokens,records,token_count_note:projected?'Selected-prefix token count was not exported by native CPU preparation; not estimated.':null};
});
if(batches.filter(x=>x.documents===90).length!==6)throw Error('Expected six ninety-document batches');
const result={...cohort,selection:cohort.selection+'; take the first90 records of each selected large batch, retain the four small heavy batches in full. This is a fixed diagnostic grouping of training records, not an exact native update replay.',
 native_selection_sha256:createHash('sha256').update(bytes).digest('hex'),batches};
await writeFile(target,JSON.stringify(result,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify({selection:result.selection,batches:batches.map(({records,...rest})=>rest)},null,2));
