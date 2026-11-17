import {test,expect} from 'bun:test';
import {runChecks} from './alias-partition-reference.mjs';
import {fileURLToPath} from 'node:url';

test('H040 FP64 disjoint partition preserves both channels and exact support',async()=>{
  const result=runChecks();
  expect(result.cases).toHaveLength(3);
  expect(result.max_absolute_error).toBeLessThanOrEqual(result.tolerance);
  expect(result.invalid_partitions_rejected).toBe(4);
  await Bun.write(fileURLToPath(new URL('../results/H040-reference-checks.json',import.meta.url)),JSON.stringify(result,null,2)+'\n');
  console.log(JSON.stringify(result));
});
