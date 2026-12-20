'use strict';
const assert = require('assert');
const S = require('../static/scale-calc');
const P = S.PRESETS, base = { weightPrec: 'bf16', kvPrec: 'bf16', context: 8192, concurrency: 1, gpu: 'h200', tokensB: 0.05, mfu: 0 };
const run = (preset, o) => S.estimate({ ...P[preset], ...base, ...o });

// Serving: weights = params x 2 bytes; a 9B model fits one GPU, the 1.8T target does not.
const flash = run('flash', { mode: 'serve' });
assert.ok(Math.abs(flash.weightsGB - 18) < 0.01); assert.ok(flash.fitsOneGpu);
const tgt = run('target', { mode: 'serve' });
assert.ok(Math.abs(tgt.weightsGB - 3600) < 0.01);
assert.ok(tgt.minGpus >= 28 && tgt.minGpus <= 40, 'min GPUs ' + tgt.minGpus);        // ~3.6 TB / (141 GB x 0.9)

// KV cache: 2 (K and V) x layers x kvHeads x headDim x 2 bytes per token. 2 x 96 x 8 x 128 x 2 = 393,216 bytes.
assert.ok(Math.abs(tgt.kvPerTokenKB - 393.216) < 0.01);
const ten = run('target', { mode: 'serve', context: 10e6 });
assert.ok(ten.kvGB > 3800 && ten.kvGB < 4100, 'KV for 10M tokens ' + ten.kvGB);      // ~3.9 TB of cache for ONE sequence
assert.ok(ten.minGpus > 64);
assert.ok(ten.notes.some(n => /reserved cluster/.test(n)));

// fp8 weights halve the weights; int4 quarters them.
assert.ok(Math.abs(run('flash', { mode: 'serve', weightPrec: 'fp8' }).weightsGB - 9) < 0.01);
assert.ok(Math.abs(run('flash', { mode: 'serve', weightPrec: 'int4' }).weightsGB - 4.5) < 0.01);

// Pretraining the target: 6 x active x tokens, tens of millions of GPU hours, years on 64 GPUs.
const pre = run('target', { mode: 'pretrain', gpuCount: 64, tokensB: 15000 });
assert.ok(Math.abs(pre.flops / 9e24 - 1) < 0.01, 'flops ' + pre.flops);
assert.ok(pre.gpuHours > 5e6 && pre.gpuHours < 8e6, 'gpu hours ' + pre.gpuHours);
assert.ok(pre.gpuCount > 200 && pre.gpuCount === pre.minGpus, 'memory alone forces ' + pre.gpuCount + ' GPUs');
assert.ok(pre.wallHours / 24 / 365 > 2, 'years ' + pre.wallHours / 24 / 365);   // even on 262 GPUs, nearly three years
assert.ok(pre.cost > 2e7, 'cost ' + pre.cost);
assert.ok(pre.minGpus > 64);                                                         // full-parameter memory alone exceeds 64 GPUs

// LoRA on Pro on one GPU is feasible and cheap.
const lora = run('pro', { mode: 'lora', tokensB: 0.05, gpu: 'h100' });
assert.strictEqual(lora.minGpus, 1); assert.ok(lora.cost < 50, 'lora cost ' + lora.cost);
// More GPUs never reduce GPU-hours, only wall time.
const a = run('big', { mode: 'lora', gpuCount: 8 }), b = run('big', { mode: 'lora', gpuCount: 16 });
assert.ok(Math.abs(a.gpuHours - b.gpuHours) < 1e-6 && b.wallHours < a.wallHours);
// Custom price overrides the table.
assert.strictEqual(run('flash', { mode: 'serve', price: 10, gpuCount: 2 }).hourlyCost, 20);
assert.strictEqual(S.duration(0.5), '30 min'); assert.ok(/years/.test(S.duration(24 * 800)));
console.log('scale calc tests passed');
