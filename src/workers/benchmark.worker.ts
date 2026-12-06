/// <reference lib="webworker" />
import { computeReference } from "../benchmark/reference";
import { createRun } from "../benchmark/runner";
import { getEnvironment } from "./environment";
import type { WorkerRequest, WorkerResponse } from "./messages";

declare const self: DedicatedWorkerGlobalScope;

let cancelledGeneration = -1;
let paused = false;
const queue: Extract<WorkerRequest, { type: "run" }>[] = [];
let busy = false;

const post = (msg: WorkerResponse, transfer: Transferable[] = []) =>
  self.postMessage(msg, transfer);
const tick = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

async function processQueue(): Promise<void> {
  if (busy) return;
  busy = true;
  while (queue.length) {
    const job = queue.shift()!;
    if (job.generation <= cancelledGeneration) {
      post({ type: "cancelled", jobId: job.jobId, generation: job.generation });
      continue;
    }
    try {
      const env = getEnvironment(job.config.scenarioId, job.config.scenarioSeed, job.config.domain);
      const { domain, model } = env;
      const handle = createRun(job.config, domain, model);
      let lastPost = 0;
      let cancelled = false;
      for (;;) {
        while (paused && job.generation > cancelledGeneration)
          await new Promise((r) => setTimeout(r, 50));
        if (job.generation <= cancelledGeneration) {
          cancelled = true;
          break;
        }
        const done = handle.step(40);
        const now = performance.now();
        if (now - lastPost > 150) {
          post({
            type: "progress",
            jobId: job.jobId,
            generation: job.generation,
            fraction: handle.progress,
          });
          lastPost = now;
        }
        if (done) break;
        await tick(); // let cancel/pause messages in
      }
      if (cancelled) {
        post({ type: "cancelled", jobId: job.jobId, generation: job.generation });
        continue;
      }
      const result = { ...handle.result(), fStar: env.referenceBest() };
      post({ type: "result", jobId: job.jobId, generation: job.generation, result }, [
        result.points.buffer,
        result.observed.buffer,
        result.truth.buffer,
        result.flags.buffer,
        result.bestTrue.buffer,
        result.recommendedTrue.buffer,
      ]);
    } catch (e) {
      post({
        type: "error",
        jobId: job.jobId,
        generation: job.generation,
        message: (e as Error).message,
      });
    }
    await tick();
  }
  busy = false;
}

self.onmessage = (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data;
  switch (msg.type) {
    case "run":
      queue.push(msg);
      void processQueue();
      break;
    case "cancel":
      cancelledGeneration = Math.max(cancelledGeneration, msg.generation);
      break;
    case "pause":
      paused = msg.paused;
      break;
    case "reference": {
      try {
        const { domain, model } = getEnvironment(msg.scenarioId, msg.scenarioSeed, msg.domain);
        const ref = computeReference(domain, model, {
          onProgress: (done, total) => {
            post({ type: "reference-progress", requestId: msg.requestId, done, total });
          },
        });
        const field = ref.field;
        post(
          {
            type: "reference-result",
            requestId: msg.requestId,
            payload: {
              best: ref.best,
              worst: ref.worst,
              argmax: ref.argmax,
              field,
              size: domain.size,
              elapsedMs: ref.elapsedMs,
              fixtureHash: model.fixtureHash,
            },
          },
          [field.buffer],
        );
      } catch (e) {
        post({ type: "error", requestId: msg.requestId, message: (e as Error).message });
      }
      break;
    }
  }
};
