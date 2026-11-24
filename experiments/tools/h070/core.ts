// H070's offline CPU reference only; this is not wired to the Rust model, trainer, or extractor.
export type Law = readonly number[];
export type Decision = {
  expectedMissing: number;
  f1Threshold: number;
  tailCut: number;
  openings: number;
  nextLevel: number;
  stop: "open" | "continue" | "natural" | "capacity";
};

const finite = (x: number, name: string) => {
  if (!Number.isFinite(x)) throw new Error(`${name} must be finite`);
};

export function normalizeLogWeights(logWeights: readonly number[]): number[] {
  if (logWeights.length === 0) throw new Error("empty support");
  if (logWeights.some((x) => Number.isNaN(x) || x === Infinity)) throw new Error("log weights must be finite or negative infinity");
  const max = Math.max(...logWeights);
  if (max === -Infinity) throw new Error("no finite mass on legal support");
  const weights = logWeights.map((x) => Math.exp(x - max));
  const total = weights.reduce((a, b) => a + b, 0);
  if (!(total > 0) || !Number.isFinite(total)) throw new Error("invalid normalizer");
  return weights.map((x) => x / total);
}

/** Pinned H070 total-count law; source selection follows H062 names, with only KLUE/WebRED
 * using H063's persisted teacher-weighted source-term means. */
export function h070TotalCountLogMasses(source: string, language: string, utf8Bytes: number, maxCount: number): number[] {
  const languages = ["ar","ca","de","el","en","es","fr","hi","it","ja","ko","nl","pl","pt","ru","sv","vi","zh"];
  const languageTerms = [-0.0023641604914946815,0.10505609859977683,0.17445664084764015,-0.262136262831428,
    0.18843272533364938,0.25731758021144824,0.024976004695852972,-0.5119425988304728,0.01728496801432882,
    0.07553758599568842,-0.18493460036757564,0.05974840430749766,0.2340517883407406,0.3707071576020317,
    -0.3536956728711419,-0.2556996598013642,0.05775399253831833,0.005450008706419931];
  const index = languages.indexOf(language);
  if (index < 0) throw new Error(`H070 count prior has no language ${JSON.stringify(language)}`);
  const terms: Record<string, readonly [number, number, number]> = {
    redfm: [2.5658692641076377, 0.8121482078580676, -0.015330603530144846],
    sredfm: [3.4394604315922774, 1.0306011544877407, -0.08637255771493926],
    redocred: [2.9733204268080007, 1.3617281788779798, 0],
    klue: [3.147351227225754, 1.2407167215436288, 0],
    webred: [3.147351227225754, 1.2407167215436288, 0],
  };
  const term = terms[source];
  if (!term) throw new Error(`H070 count prior has no source ${JSON.stringify(source)}`);
  const eta = term[0] + languageTerms[index] + 0.3541344639073885 *
    (Math.log(Math.max(utf8Bytes, 1)) - 6.571259329415561) / 0.7309000592728985 + term[2];
  const mean = Math.exp(eta), dispersion = Math.exp(term[1]);
  const masses = [dispersion * Math.log(dispersion / (dispersion + mean))];
  for (let count = 0; count < maxCount; count++)
    masses.push(masses[count] + Math.log((count + dispersion) / (count + 1)) + Math.log(mean) - Math.log(dispersion + mean));
  return masses;
}

/** H070's zero-residual q0: condition the pinned count prior on C >= nHat, then restrict to remaining canvas capacity. */
export function missingCountLaw(
  totalCountLogMass: readonly number[], nHat: number, remainingCapacity: number,
  residualLogits: readonly number[] = [],
): number[] {
  if (!Number.isInteger(nHat) || nHat < 0) throw new Error("nHat must be a nonnegative integer");
  if (!Number.isInteger(remainingCapacity) || remainingCapacity < 0) throw new Error("remaining capacity must be nonnegative");
  const count = Math.min(remainingCapacity, totalCountLogMass.length - nHat - 1) + 1;
  if (count <= 0) throw new Error("count prior has no mass on legal support");
  if (residualLogits.length !== 0 && residualLogits.length !== count) throw new Error("residual support mismatch");
  const logits = Array.from({ length: count }, (_, m) => {
    const prior = totalCountLogMass[nHat + m];
    if (Number.isNaN(prior) || prior === Infinity) throw new Error("count prior mass must be finite or negative infinity");
    const residual = residualLogits.length === 0 ? 0 : residualLogits[m];
    finite(residual, "residual logit");
    return prior + residual;
  });
  return normalizeLogWeights(logits);
}

const expected = (law: Law) => law.reduce((sum, p, i) => sum + p * i, 0);

function f1For(nHat: number, listSize: number, missing: number): number {
  const denominator = 2 * nHat + listSize + missing;
  return denominator === 0 ? 1 : 2 * (nHat + Math.min(listSize, missing)) / denominator;
}

export function openingDecision(args: {
  law: Law;
  nHat: number;
  existingSlots: number;
  maxSlots: number;
  level: number;
  fourCountDraws: readonly [number, number, number, number];
  contentChange: number;
}): Decision {
  const { law, nHat, existingSlots, maxSlots, level, fourCountDraws, contentChange } = args;
  if (law.length !== maxSlots - existingSlots + 1) throw new Error("law support must equal remaining slot capacity");
  if (!Number.isInteger(nHat) || nHat < 0 || nHat > existingSlots) throw new Error("invalid occupied-count estimate");
  if (!Number.isInteger(maxSlots) || existingSlots < 0 || maxSlots < existingSlots) throw new Error("invalid canvas size");
  if (!(level > 0 && level <= 1)) throw new Error("level must be in (0,1]");
  if (!(contentChange >= 0) || !Number.isFinite(contentChange)) throw new Error("content change must be finite and nonnegative");
  if (fourCountDraws.some((m) => !Number.isInteger(m) || m < 0 || m >= law.length)) throw new Error("count draw outside legal support");
  const mass = law.reduce((a, p) => a + p, 0);
  if (law.some((p) => !Number.isFinite(p) || p < 0) || Math.abs(mass - 1) > 1e-12) throw new Error("count law is not normalized");
  const mu = expected(law);
  const remaining = maxSlots - existingSlots;
  let bestF1 = -Infinity;
  for (let j = 0; j <= remaining; j++) {
    const score = fourCountDraws.reduce((sum, m) => sum + f1For(nHat, j, m), 0) / fourCountDraws.length;
    bestF1 = Math.max(bestF1, score);
  }
  let tailCut = 0;
  let tail = 0;
  for (let j = law.length - 1; j >= 1; j--) {
    tail += law[j];
    if (tail > bestF1 / 2) tailCut++;
  }
  let openings = 0;
  let nextLevel = level;
  let stop: Decision["stop"];
  if (tailCut > 0) {
    openings = Math.min(remaining, mu > nHat + 1 ? nHat + 1 : tailCut);
    nextLevel = mu > nHat + 1 ? level * (1 - openings / mu) : level / 2;
    stop = openings > 0 ? "open" : "capacity";
  } else if (contentChange >= 0.5) {
    nextLevel = level / 2;
    stop = "continue";
  } else {
    nextLevel = 0;
    stop = "natural";
  }
  return { expectedMissing: mu, f1Threshold: bestF1, tailCut, openings, nextLevel, stop };
}

export type RefFact = { identity: string };
export type CandidateSlot = {
  id: number;
  bornBeforeDecision: boolean;
  state: "hidden" | "empty" | "fact";
  possibleIdentities: readonly string[];
};

/** Deterministic maximum one-to-one alias matching; duplicates cover an identity at most once. */
export function preOpeningTarget(references: readonly RefFact[], slots: readonly CandidateSlot[]) {
  const referenceIds = [...new Set(references.map((r) => r.identity))].sort();
  const legal = new Set(referenceIds);
  const candidates = slots.filter((s) => s.bornBeforeDecision && s.state === "fact")
    .slice().sort((a, b) => a.id - b.id);
  const owner = new Map<string, number>();
  const visit = (slotIndex: number, seen: Set<string>): boolean => {
    const slot = candidates[slotIndex];
    for (const identity of [...new Set(slot.possibleIdentities)].sort()) {
      if (!legal.has(identity) || seen.has(identity)) continue;
      seen.add(identity);
      const previous = owner.get(identity);
      if (previous === undefined || visit(previous, seen)) {
        owner.set(identity, slotIndex);
        return true;
      }
    }
    return false;
  };
  candidates.forEach((_, index) => visit(index, new Set()));
  const covered = [...owner.keys()].sort();
  return { target: referenceIds.length - covered.length, referenceIds, covered, matching: [...owner.entries()].map(([identity, slotIndex]) => [slotIndex, identity] as const).sort((a, b) => a[0] - b[0]) };
}

export function partialLabelTargets(args: { positives: readonly string[]; checkedNegatives: readonly string[]; unknown: readonly string[] }) {
  const positives = [...new Set(args.positives)].sort();
  const checkedNegatives = [...new Set(args.checkedNegatives)].sort();
  const unknown = [...new Set(args.unknown)].filter((x) => !positives.includes(x) && !checkedNegatives.includes(x)).sort();
  return { positives, checkedNegatives, unknown, missingCountTarget: null as null };
}

export type Field = { supplied: boolean; visible: boolean; value: string };
export type Slot = { id: number; birthLevel: number; fields: Field[] };

export function transition(args: {
  oldSlots: readonly Slot[];
  newbornCount: number;
  level: number;
  nextLevel: number;
  revealDraws: readonly (readonly number[])[];
  remask: readonly (readonly boolean[])[];
  newbornTau: readonly (readonly number[])[];
  newbornRevealDraws: readonly (readonly number[])[];
  jointValues: readonly (readonly string[])[];
}) {
  const { oldSlots, newbornCount, level, nextLevel, revealDraws, remask, newbornTau, newbornRevealDraws, jointValues } = args;
  if (!(level > 0 && level <= 1) || !(nextLevel >= 0 && nextLevel < level)) throw new Error("level must decrease from a positive level");
  if (oldSlots.length !== revealDraws.length || oldSlots.length !== remask.length) throw new Error("existing slot event count mismatch");
  if (newbornCount !== newbornTau.length || newbornCount !== newbornRevealDraws.length || newbornCount !== jointValues.length - oldSlots.length) throw new Error("newborn event count mismatch");
  const fields = oldSlots[0]?.fields.length ?? jointValues[0]?.length ?? 0;
  if (fields === 0 && oldSlots.length + newbornCount > 0) throw new Error("slots need fields");
  const out: Slot[] = oldSlots.map((slot, s) => {
    if (slot.fields.length !== fields || revealDraws[s].length !== fields || remask[s].length !== fields || jointValues[s].length !== fields) throw new Error("field count mismatch");
    const updated = slot.fields.map((field, f) => {
      if (field.supplied) return { ...field, visible: true };
      if (remask[s][f] && nextLevel > 0) return { ...field, visible: false };
      const revealProbability = (level - nextLevel) / level;
      return !field.visible && revealDraws[s][f] < revealProbability
        ? { ...field, visible: true, value: jointValues[s][f] }
        : field;
    });
    return { ...slot, fields: updated };
  });
  for (let b = 0; b < newbornCount; b++) {
    const index = oldSlots.length + b;
    if (newbornTau[b].length !== fields || newbornRevealDraws[b].length !== fields || jointValues[index].length !== fields) throw new Error("newborn field count mismatch");
    const newbornFields = Array.from({ length: fields }, (_, f) => {
      const tau = newbornTau[b][f];
      if (!(tau > nextLevel && tau <= level)) throw new Error("newborn tau outside (nextLevel, level]");
      const hidden = newbornRevealDraws[b][f] < nextLevel / tau;
      return { supplied: false, visible: !hidden, value: jointValues[index][f] };
    });
    out.push({ id: oldSlots.length + b, birthLevel: level, fields: newbornFields });
  }
  return out;
}

export function closed(slot: Slot): boolean {
  return slot.fields[0]?.visible === true && slot.fields[0]?.value === "EMPTY";
}

/** Small exact two-slot binary circuit used to check normalization and cross-slot dependence. */
export function pairCircuit(logPotential: readonly (readonly [number, number])[]) {
  if (logPotential.length !== 2 || logPotential.some((row) => row.length !== 2)) throw new Error("pair circuit needs a 2x2 joint");
  const flattened = normalizeLogWeights(logPotential.flat());
  return [flattened.slice(0, 2), flattened.slice(2, 4)];
}

export function residualGradient(logits: readonly number[], target: number) {
  if (!Number.isInteger(target) || target < 0 || target >= logits.length) throw new Error("target outside support");
  const probabilities = normalizeLogWeights(logits);
  return probabilities.map((p, i) => p - Number(i === target));
}
export function scoreReadout(status: "completed" | "failed", predicted: readonly string[] | undefined, references: readonly string[]) {
  const referenceIds = [...new Set(references)];
  if (status === "failed") {
    return { status, predictedCount: undefined, exactCountCorrect: false, countAbsoluteError: undefined,
      tp: 0, fp: 0, fn: referenceIds.length, missed: referenceIds };
  }
  if (predicted === undefined) throw new Error("a completed readout must carry its prediction");
  const predictedIds = [...new Set(predicted)];
  const gold = new Set(referenceIds);
  const output = new Set(predictedIds);
  const tp = predictedIds.filter((id) => gold.has(id)).length;
  const fp = predictedIds.length - tp;
  const fn = referenceIds.length - tp;
  const denominator = 2 * tp + fp + fn;
  return { status, predictedCount: predictedIds.length, exactCountCorrect: predictedIds.length === referenceIds.length,
    countAbsoluteError: Math.abs(predictedIds.length - referenceIds.length), tp, fp, fn,
    missed: referenceIds.filter((id) => !output.has(id)), f1: denominator === 0 ? 1 : 2 * tp / denominator };
}

export function fixedTargetLogProbability(
  logPotential: readonly (readonly [number, number])[],
  targetRow: 0 | 1,
  targetValue: 0 | 1,
  contextEvidence: readonly [number, number],
) {
  if (contextEvidence.some((weight) => !Number.isFinite(weight) || weight < 0) || contextEvidence[0] + contextEvidence[1] === 0) {
    throw new Error("context evidence must have positive finite mass");
  }
  const joint = pairCircuit(logPotential);
  let numerator = 0;
  let denominator = 0;
  for (let row = 0; row < 2; row++) for (let column = 0; column < 2; column++) {
    const mass = joint[row][column] * contextEvidence[targetRow === 0 ? column : row];
    denominator += mass;
    if ((targetRow === 0 ? row : column) === targetValue) numerator += mass;
  }
  if (!(denominator > 0) || !(numerator > 0)) throw new Error("target event has no legal mass under context");
  return Math.log(numerator / denominator);
}
