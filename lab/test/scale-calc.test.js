'use strict';
const assert = require('assert');
const S = require('../static/scale-calc');
const P = S.PRESETS, base = { weightPrec: 'bf16', kvPrec: 'bf16', context: 8192, concurrency: 1, gpu: 'h200', tokensB: 0.05, mfu: 0 };
const run = (preset, o) => S.estimate({ ...P[preset], ...base, ...o });

// Serving: weights = params x 2 bytes; a 9B model fits one GPU, the 1.8T target does not.
const flash = run('flash', { mode: 'serve' });
assert.ok(Math.abs(flash.weightsGB - 18) < 0.01); assert.ok(flash.fitsOneGpu);
const tgt = run('target', { mode: 'serve' });
assert.ok(Math.abs(tgt.weightsGB - 3596) < 0.01);
assert.ok(tgt.minGpus >= 28 && tgt.minGpus <= 40, 'min GPUs ' + tgt.minGpus);        // ~3.6 TB / (141 GB x 0.9)

// KV cache: 2 (K and V) x layers x kvHeads x headDim x 2 bytes per token. 2 x 96 x 8 x 256 x 2 = 786,432 bytes (all-global attention; the design's hybrid layers cache less).
assert.ok(Math.abs(tgt.kvPerTokenKB - 786.432) < 0.01);
const ten = run('target', { mode: 'serve', context: 10e6 });
assert.ok(ten.kvGB > 7600 && ten.kvGB < 8100, 'KV for 10M tokens ' + ten.kvGB);      // ~7.9 TB of cache for ONE sequence if every layer were global
assert.ok(ten.minGpus > 64);
assert.ok(ten.notes.some(n => /reserved cluster/.test(n)));

// fp8 weights halve the weights; int4 quarters them.
assert.ok(Math.abs(run('flash', { mode: 'serve', weightPrec: 'fp8' }).weightsGB - 9) < 0.01);
assert.ok(Math.abs(run('flash', { mode: 'serve', weightPrec: 'int4' }).weightsGB - 4.5) < 0.01);

// Pretraining the target: 6 x active x tokens, tens of millions of GPU hours, years on 64 GPUs.
const pre = run('target', { mode: 'pretrain', gpuCount: 64, tokensB: 15000 });   // 15T tokens is far above the design's 1T floor on purpose: the extreme case
assert.ok(Math.abs(pre.flops / 4.275e24 - 1) < 0.01, 'flops ' + pre.flops);
assert.ok(pre.gpuHours > 2e6 && pre.gpuHours < 4e6, 'gpu hours ' + pre.gpuHours);
assert.ok(pre.gpuCount > 200 && pre.gpuCount === pre.minGpus, 'memory alone forces ' + pre.gpuCount + ' GPUs');
assert.ok(pre.wallHours / 24 / 365 > 1, 'years ' + pre.wallHours / 24 / 365);   // 15T tokens even on the minimum GPU count: over a year
assert.ok(pre.cost > 1e7, 'cost ' + pre.cost);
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

// ── MoE from scratch: the planner must agree with training/moe_model.py count_params (values printed by that function) ──
{
  const S2 = require('../static/scale-calc');
  const proof = S2.moeParams(S2.MOE_PRESETS.proof), target = S2.moeParams(S2.MOE_PRESETS.target);
  assert.strictEqual(proof.total, 1013277952); assert.strictEqual(proof.active, 220554496); assert.strictEqual(proof.dense, 107308288);   // same numbers as count_params() in moe_model.py
  assert.strictEqual(proof.vision, 3410176); assert.strictEqual(proof.audioIn, 3602688); assert.strictEqual(proof.audioOut, 25165824);
  assert.strictEqual(target.total, 701985146112); assert.strictEqual(target.active, 17072080128); assert.strictEqual(target.dense, 6200444160);
  const d18 = S2.moeParams(S2.MOE_PRESETS.design18);               // the 1.8T design; same numbers as count_params() on training/config_moe_1p8t.yaml
  assert.strictEqual(d18.total, 1797790848256); assert.strictEqual(d18.active, 47457457408); assert.strictEqual(d18.dense, 19674387712);
  const m100 = S2.moeParams(S2.MOE_PRESETS.model100);                // the chosen size; same numbers as count_params() on training/config_moe_100b.yaml
  assert.strictEqual(m100.total, 102843571968); assert.strictEqual(m100.active, 5326003968); assert.strictEqual(m100.dense, 2180275968);
  const e100 = S2.estimateMoe({ ...S2.MOE_PRESETS.model100, gpu: 'h200', gpuCount: 32, price: 0, mfu: 0.15 });
  assert.strictEqual(e100.minGpusShipped, 16); assert.ok(e100.notes.some(n => /NOT measured/.test(n)));
  assert.strictEqual(S2.moeParams({ ...S2.MOE_PRESETS.proof, multimodal: false }).total, 981099264);   // text-only warm-up size
  const ep = S2.estimateMoe({ ...S2.MOE_PRESETS.proof, gpu: 'a100', gpuCount: 0, price: 0, mfu: 0 });
  assert.strictEqual(ep.minGpusShipped, 1);                          // the proof model fits one 80 GB GPU with the shipped layout
  assert.ok(ep.shippedPerGpuGB(1) < 72 && ep.shippedPerGpuGB(1) > 10);
  const et = S2.estimateMoe({ ...S2.MOE_PRESETS.target, gpu: 'h200', gpuCount: 256, price: 0, mfu: 0.35 });
  assert.ok(et.statesGB > 10000 && et.statesGB < 12000);             // about 11 TB of training state
  assert.ok(et.minGpusIdeal > 95 && et.minGpusIdeal < 115);
  assert.strictEqual(et.minGpusShipped, 128);                        // with shard_dense + activation checkpointing the shipped code fits from 128 H200
  assert.ok(et.actGB > 5 && et.actGB < 12);
  const plain = S2.estimateMoe({ ...S2.MOE_PRESETS.target, shardDense: false, checkpointing: false, gpu: 'h200', gpuCount: 256, price: 0, mfu: 0.35 });
  assert.strictEqual(plain.minGpusShipped, null);                    // without them: dense copies (about 99 GB of state) + activations leave no room on 141 GB
  assert.ok(plain.notes.some(n => /shard_dense/.test(n)));
  assert.ok(et.wallHours / 24 > 90 && et.wallHours / 24 < 170, 'about 4 months on 256 H200s at 35% of peak');
  assert.ok(et.cost > 2.5e6 && et.cost < 4.5e6);
  const b200 = S2.estimateMoe({ ...S2.MOE_PRESETS.target, gpu: 'b200', gpuCount: 0, price: 0, mfu: 0 });
  assert.ok(b200.minGpusShipped !== null && b200.minGpusShipped <= 128);
  console.log('moe planner tests passed');
}
