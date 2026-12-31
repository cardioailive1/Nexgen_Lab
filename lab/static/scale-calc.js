/* Scale planner math: memory, compute, time and cost for serving or training a model of a given size.
   Plain functions, no DOM. Loaded by the Lab (window.ScaleCalc) and by node tests (module.exports).
   Everything is an ESTIMATE from standard rules of thumb; the UI says so. */
(function (root) {
  'use strict';
  const GB = 1e9;
  // Peak dense bf16 throughput (TFLOPS) and memory. Prices are editable in the UI (they differ by page and change often).
  const GPUS = {
    a100:  { name: 'A100 80GB',  mem: 80,  tflops: 312,  price: 2.2 },
    h100:  { name: 'H100 80GB',  mem: 80,  tflops: 989,  price: 3.6 },
    h200:  { name: 'H200 141GB', mem: 141, tflops: 989,  price: 4.4 },
    b200:  { name: 'B200 180GB', mem: 180, tflops: 2250, price: 6.0 },
  };
  const BYTES = { bf16: 2, fp8: 1, int4: 0.5 };
  // Architecture numbers for the presets are approximate (public configs); the planned NexGen row uses assumptions the page does not state.
  const PRESETS = {
    flash:  { name: 'NexGen Flash (9B dense)',          totalB: 9,    activeB: 9,   layers: 36, kvHeads: 8, headDim: 128, tokensB: 0.05, note: 'Approximate architecture of a 9B Qwen model.' },
    pro:    { name: 'NexGen Pro (27B dense)',           totalB: 27,   activeB: 27,  layers: 64, kvHeads: 8, headDim: 128, tokensB: 0.05, note: 'Approximate architecture.' },
    ultra:  { name: 'NexGen Ultra (30B MoE, 3B active)', totalB: 30,  activeB: 3,   layers: 48, kvHeads: 4, headDim: 128, tokensB: 0.05, note: 'Qwen3-Omni-30B-A3B class. Approximate.' },
    big:    { name: 'Large open MoE (235B, 22B active)', totalB: 235, activeB: 22,  layers: 94, kvHeads: 4, headDim: 128, tokensB: 0.05, note: 'Qwen3-235B-A22B class. Approximate.' },
    target: { name: 'Axiom Zenith (1.8T design, 47B active)',    totalB: 1798, activeB: 47.5, layers: 96, kvHeads: 8, headDim: 256, tokensB: 1007, note: 'config_moe_1p8t.yaml: 96 layers, 512 experts, 8 used per token, 8 KV heads of size 256. A design, not a trained model. Sizes are counted by the same formula as moe_model.count_params(); nothing was measured.' },
  };

  // inp: {totalB, activeB, layers, kvHeads, headDim, weightPrec, kvPrec ('bf16'|'fp8'), context, concurrency,
  //       mode ('serve'|'lora'|'full'|'pretrain'), tokensB, gpu, gpuCount, mfu, price}
  function estimate(inp) {
    const g = GPUS[inp.gpu] || GPUS.h200;
    const price = inp.price > 0 ? inp.price : g.price;
    const wBytes = BYTES[inp.weightPrec] || 2, kvBytes = BYTES[inp.kvPrec] || 2;
    const weightsGB = inp.totalB * 1e9 * wBytes / GB;
    const kvPerTokenKB = 2 * inp.layers * inp.kvHeads * inp.headDim * kvBytes / 1e3;
    const kvGB = kvPerTokenKB * 1e3 * inp.context * Math.max(1, inp.concurrency || 1) / GB;
    const usable = g.mem * 0.9;
    const out = { gpu: g.name, gpuMemGB: g.mem, weightsGB, kvPerTokenKB, kvGB, price, notes: [] };

    let memGB;
    if (inp.mode === 'serve') memGB = (weightsGB + kvGB) * 1.1;
    else if (inp.mode === 'lora') memGB = weightsGB * 1.25 + kvGB * 0.5;            // frozen weights + adapters/optimizer + checkpointed activations
    else memGB = inp.totalB * 16 * 1.15 + kvGB * 0.5;                              // full: bf16 weights+grads, fp32 Adam moments and master copy = 16 bytes/param
    out.memGB = memGB;
    out.minGpus = Math.max(1, Math.ceil(memGB / usable));
    out.fitsOneGpu = out.minGpus === 1;

    if (inp.mode !== 'serve') {
      const factor = inp.mode === 'lora' ? 4 : 6;                                    // 2N forward + 2N activation grads (+2N weight grads when not frozen)
      out.flops = factor * inp.activeB * 1e9 * inp.tokensB * 1e9;
      const n = Math.max(inp.gpuCount || out.minGpus, out.minGpus);
      const mfu = inp.mfu > 0 ? inp.mfu : (inp.mode === 'pretrain' ? 0.4 : 0.3);
      out.gpuCount = n; out.mfu = mfu;
      out.gpuHours = out.flops / (g.tflops * 1e12 * mfu) / 3600;
      out.wallHours = out.gpuHours / n;
      out.cost = out.gpuHours * price;
    } else {
      out.gpuCount = Math.max(inp.gpuCount || out.minGpus, out.minGpus);
      out.hourlyCost = out.gpuCount * price;
    }
    if (out.minGpus > 8) out.notes.push('More than 8 GPUs means several machines linked by a fast network. A single RunPod pod cannot do this; it needs Instant Clusters (self-serve up to about 64 GPUs).');
    if (out.minGpus > 64) out.notes.push('Beyond what a self-serve cluster offers. This needs a reserved cluster contract.');
    if (inp.mode !== 'serve' && out.wallHours > 24 * 90) out.notes.push('Longer than 90 days of wall-clock time on this many GPUs.');
    return out;
  }


  // ── Sparse MoE pretrained from scratch (training/moe_model.py + train_moe_scratch.py) ──────────────────────────────
  // Same parameter formula as moe_model.count_params(); the node test checks the two agree on the shipped configs.
  const MOE_PRESETS = {
    proof:  { name: 'Axiom Seed (1B proof)',      vocab: 32000,  d: 768,  layers: 16, heads: 12, kvHeads: 4, headDim: 0, experts: 64,  topK: 8, expertDim: 384,  tied: false, tokensB: 4,     seqLen: 2048, microBatch: 4,
              multimodal: true, imageSize: 64, patchSize: 8, visionDim: 256, visionLayers: 4, nMels: 80, audioDim: 256, audioLayers: 4, codebooks: 8, codebookSize: 2048, shardDense: false, checkpointing: false,
              note: 'config_moe_proof.yaml: text, vision, speech in and speech out. Runs on one 40-80 GB GPU. Its job is to show the code trains before money goes into a cluster.' },
    model100: { name: 'Axiom Core (103B, about 5B active)', vocab: 128000, d: 2560, layers: 40, heads: 20, kvHeads: 4, headDim: 0, experts: 256, topK: 8, expertDim: 1280, tied: false, tokensB: 110, seqLen: 4096, microBatch: 2,
              multimodal: true, imageSize: 448, patchSize: 14, visionDim: 1280, visionLayers: 24, nMels: 128, audioDim: 1024, audioLayers: 24, codebooks: 8, codebookSize: 2048, shardDense: true, checkpointing: true,
              note: 'config_moe_100b.yaml, the size chosen on 22 Dec 2026: about 103B parameters, 5.3B used per token, 110B training tokens (about 20 per active parameter). Needs 16 H200 at the very least and 32 are planned. Never run yet: it waits on the gates in MOE_FROM_SCRATCH.md.' },
    design18: { name: 'Axiom Zenith (1.8T design, 47B active)', vocab: 128000, d: 8192, layers: 96, heads: 32, kvHeads: 8, headDim: 0, experts: 512, topK: 8, expertDim: 1472, tied: false, tokensB: 1007, seqLen: 8192, microBatch: 1,
              multimodal: true, imageSize: 448, patchSize: 14, visionDim: 1280, visionLayers: 24, nMels: 128, audioDim: 1024, audioLayers: 24, codebooks: 8, codebookSize: 2048, shardDense: true, checkpointing: true,
              note: 'config_moe_1p8t.yaml. Axiom Zenith, the 1.8 trillion-parameter design target: 512 experts per layer, 8 used per token, about 47B active, with eyes, ears and a voice. A design, not a trained model; no compute is committed to it. 1T tokens is about 21 per active parameter, a floor.' },
    target: { name: 'Axiom Apex (702B design)', vocab: 128000, d: 4096, layers: 96, heads: 32, kvHeads: 8, headDim: 0, experts: 512, topK: 8, expertDim: 1152, tied: false, tokensB: 10000, seqLen: 8192, microBatch: 1,
              multimodal: true, imageSize: 448, patchSize: 14, visionDim: 1280, visionLayers: 24, nMels: 128, audioDim: 1024, audioLayers: 24, codebooks: 8, codebookSize: 2048, shardDense: true, checkpointing: true,
              note: 'config_moe_target.yaml. A design spec: 96 layers, 512 experts, 8 used per token, with eyes, ears and a voice. Never run at this size.' },
  };
  function moeParams(a) {
    const hd = a.headDim > 0 ? a.headDim : Math.floor(a.d / a.heads);
    const embed = a.vocab * a.d, head = a.tied ? 0 : a.vocab * a.d;
    const attn = a.d * a.heads * hd + 2 * a.d * a.kvHeads * hd + a.heads * hd * a.d;
    const dense = embed + head + a.layers * (attn + 2 * a.d + a.d * a.experts) + a.d;
    const perExpert = 3 * a.d * a.expertDim, experts = a.layers * a.experts * perExpert;
    // eyes, ears and voice (same formulas as moe_model.multimodal_params)
    let vision = 0, audioIn = 0, audioOut = 0;
    if (a.multimodal) {
      const blk = dim => 12 * dim * dim + 2 * dim, vd = a.visionDim, ad = a.audioDim, patches = Math.pow(a.imageSize / a.patchSize, 2);
      vision = 3 * a.patchSize * a.patchSize * vd + patches * vd + a.visionLayers * blk(vd) + vd + vd * a.d;
      audioIn = a.nMels * ad * 3 + ad * ad * 3 + a.audioLayers * blk(ad) + ad + ad * a.d;
      audioOut = 2 * a.codebooks * a.codebookSize * a.d;
    }
    const denseAll = dense + vision + audioIn + audioOut;
    return { total: denseAll + experts, active: denseAll + a.layers * a.topK * perExpert, dense: denseAll, experts, perExpert, attention: a.layers * attn, embedding: embed + head, headDim: hd, vision, audioIn, audioOut };
  }
  // a: architecture (see MOE_PRESETS) plus {tokensB, seqLen, microBatch, gpu, gpuCount, mfu, price}
  function estimateMoe(a) {
    const g = GPUS[a.gpu] || GPUS.h200, price = a.price > 0 ? a.price : g.price, usable = g.mem * 0.9;
    const p = moeParams(a), out = { params: p, gpu: g.name, price, notes: [] };
    const actLayer = a.microBatch * a.seqLen * (a.d * 34 + a.topK * a.expertDim * 6) * 2 / 1e9 / 4;               // rough, same rule as train_moe_scratch.py
    const actPerGpuGB = a.checkpointing ? actLayer * 2 + a.layers * a.microBatch * a.seqLen * a.d * 2 / 1e9 : actLayer * a.layers;
    out.actGB = actPerGpuGB;
    out.statesGB = p.total * 16 / GB;                                              // fp32 weights + gradients + two Adam moments, if everything were sharded perfectly
    out.minGpusIdeal = Math.max(1, Math.ceil((out.statesGB * 1.15 + actPerGpuGB) / usable));
    // Experts are always split across GPUs. The other weights are copied on every GPU unless shard_dense (FSDP) is on.
    const perGpu = n => ((a.shardDense ? p.dense / n : p.dense) + p.experts / n) * 16 / GB + actPerGpuGB;
    out.shippedPerGpuGB = perGpu;
    out.minGpusShipped = null;
    for (let n = 1; n <= a.experts; n *= 2) { if (a.experts % n === 0 && perGpu(n) <= usable) { out.minGpusShipped = n; break; } }
    out.denseStatesGB = p.dense * 16 / GB;
    out.flops = 6 * p.active * a.tokensB * 1e9;
    const n = Math.max(a.gpuCount || 0, out.minGpusShipped || out.minGpusIdeal);
    const mfu = a.mfu > 0 ? a.mfu : 0.35;                                          // sparse MoE with a Python expert loop is below dense-model utilisation
    out.gpuCount = n; out.mfu = mfu;
    out.gpuHours = out.flops / (g.tflops * 1e12 * mfu) / 3600;
    out.wallHours = out.gpuHours / n; out.cost = out.gpuHours * price;
    out.tokensPerParam = a.tokensB * 1e9 / p.active;
    if (!out.minGpusShipped) out.notes.push('With these settings this size does not fit on any number of ' + g.name + ' GPUs: ' + (a.shardDense ? '' : 'the copies of the attention, embedding and router weights take about ' + Math.round(out.denseStatesGB) + ' GB of training state on every GPU (turn on shard_dense), and ') + 'about ' + Math.round(actPerGpuGB) + ' GB goes to activations' + (a.checkpointing ? '.' : ' (turn on activation checkpointing).'));
    else if (out.minGpusShipped > out.minGpusIdeal * 1.5) out.notes.push('With these settings the code needs ' + out.minGpusShipped + ' GPUs where perfect sharding would need about ' + out.minGpusIdeal + (a.shardDense ? '.' : ': only the experts are split. Turn on shard_dense.'));
    out.notes.push('The speed assumption (' + Math.round(mfu * 100) + '% of peak) is NOT measured at this scale. The only measurement so far, a small proof model on one A100, reached about 4% of peak, so treat the time and cost as a lower bound that could be several times too low.');
    if (n > 64) out.notes.push('More than 64 GPUs is beyond a self-serve RunPod cluster; it needs a reserved cluster contract.');
    if (out.wallHours > 24 * 90) out.notes.push('Longer than 90 days of wall-clock time on this many GPUs.');
    if (out.tokensPerParam < 5) out.notes.push('Fewer than 5 training tokens per active parameter: expect an undertrained model. Large runs usually use 20 or more.');
    return out;
  }

  function human(n, unit) {
    if (!isFinite(n)) return 'n/a';
    const a = Math.abs(n);
    const s = a >= 1e12 ? (n / 1e12).toFixed(1) + ' T' : a >= 1e9 ? (n / 1e9).toFixed(1) + ' B' : a >= 1e6 ? (n / 1e6).toFixed(1) + ' M' : a >= 1e4 ? Math.round(n / 1e3) + ' K' : a >= 100 ? Math.round(n).toLocaleString() : a >= 1 ? n.toFixed(1) : n.toFixed(2);
    return s + (unit ? ' ' + unit : '');
  }
  function duration(hours) {
    if (hours < 1) return Math.round(hours * 60) + ' min';
    if (hours < 48) return hours.toFixed(1) + ' hours';
    const d = hours / 24; if (d < 365) return Math.round(d) + ' days';
    return (d / 365).toFixed(1) + ' years';
  }
  const api = { GPUS, PRESETS, BYTES, estimate, MOE_PRESETS, moeParams, estimateMoe, human, duration };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.ScaleCalc = api;
})(typeof window !== 'undefined' ? window : globalThis);
