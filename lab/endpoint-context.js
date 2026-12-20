'use strict';
// Context stretching (YaRN) for hosted endpoints. When a model is served at more tokens than it was trained for,
// vLLM must be told to scale its rope. Returns null when no scaling is needed.
const MAX_FACTOR = 8;
function yarnOverrides(maxLen, nativeLen) {
  const max = Number(maxLen), native = Number(nativeLen);
  if (!native || native >= max) return null;
  const factor = Math.round((max / native) * 100) / 100;
  if (factor > MAX_FACTOR) return null;
  return JSON.stringify({ rope_scaling: { rope_type: 'yarn', factor, original_max_position_embeddings: native }, max_position_embeddings: max });
}
function checkNative(maxLen, nativeLen) {
  if (nativeLen == null || nativeLen === '' || Number(nativeLen) === 0) return { ok: true, native: null };
  const n = Number(nativeLen);
  if (![2048, 4096, 8192, 16384, 32768, 65536, 131072].includes(n)) return { ok: false, error: 'native_len must be one of 2048 to 131072.' };
  if (n >= maxLen) return { ok: false, error: 'native_len must be smaller than max_model_len (it is the length the model was trained for).' };
  if (maxLen / n > MAX_FACTOR) return { ok: false, error: `Stretching more than ${MAX_FACTOR}x is not supported; choose a longer native length or a shorter context.` };
  return { ok: true, native: n };
}
module.exports = { yarnOverrides, checkNative, MAX_FACTOR };
