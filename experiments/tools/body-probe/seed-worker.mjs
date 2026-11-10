// Loads the exports and runs one probe seed; fit.mjs starts one of these per seed.
import { loadStudy, runSeed } from './fit.mjs';
self.onmessage = async ({ data }) => {
  try {
    const study = await loadStudy(data);
    postMessage({ result: runSeed(study, data.seed, data.threads, log => postMessage({ log })) });
  } catch (error) {
    postMessage({ error: error.stack ?? String(error) });
  }
};
