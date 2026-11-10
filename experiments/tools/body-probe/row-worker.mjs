// One worker thread of PairProbe; waits on the shared generation counter and runs its share of each phase.
import { DONE, GENERATION, PHASE, STOP, attachState, runPhase } from './probe.mjs';
self.onmessage = ({ data }) => {
  const state = attachState(data.buffers, data.shape), control = state.control, threads = data.shape.threads;
  for (let seen = 0; ;) {
    Atomics.wait(control, GENERATION, seen);
    seen = Atomics.load(control, GENERATION);
    const phase = control[PHASE];
    if (phase === STOP) return;
    runPhase(state, phase, data.worker);
    if (Atomics.add(control, DONE, 1) + 1 === threads) Atomics.notify(control, DONE);
  }
};
