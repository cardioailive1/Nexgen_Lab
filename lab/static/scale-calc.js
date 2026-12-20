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
    target: { name: 'Planned NexGen (1.8T MoE)',         totalB: 1800, activeB: 100, layers: 96, kvHeads: 8, headDim: 128, tokensB: 15000, note: 'Layers from the platform page. Active parameters and KV heads are ASSUMPTIONS: the page gives neither.' },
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
  const api = { GPUS, PRESETS, BYTES, estimate, human, duration };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.ScaleCalc = api;
})(typeof window !== 'undefined' ? window : globalThis);
