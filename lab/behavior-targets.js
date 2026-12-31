'use strict';
// Capability targets for the NexGen foundation model, and the pipelines that feed them.
// These are GOALS set by the team (from the NexGen platform page), not results. Nothing here is a claim that
// a model reached them: the "measured" values are entered by whoever ran the benchmark, with a source note.
// Competitor scores are deliberately not stored: we have no verified numbers for them.

const PIPELINES = [
  { id: 'text',    name: 'Text',               share: 40, source: 'Behavior Lab · Collect',
    blurb: 'Instruction, reasoning, code, tool-use and clinical conversations, one behavior (system prompt) each.' },
  { id: 'vision',  name: 'Vision',             share: 25, source: 'Ultra Data · vision',
    blurb: 'Images, charts, documents and diagrams with captions or question/answer pairs.' },
  { id: 'voice_in', name: 'Voice in',          share: 15, source: 'Ultra Data · voice',
    blurb: 'Spoken clips with transcripts, so the model can listen.' },
  { id: 'voice_out', name: 'Voice out',        share: 10, source: 'Ultra Data · voice (replies)',
    blurb: 'Spoken prompts paired with a spoken reply. Add the reply audio to a voice record in Ultra Data. Export it as a speech-output set and fine-tune a separate open text-to-speech model (training/prepare_speech_output.py). The Qwen3-Omni talker itself is not fine-tuned.' },
  { id: 'collab',  name: 'Collaborative',      share: 10, source: 'Behavior Lab · Collaborative',
    blurb: 'Several people in one conversation, some talking at the same time, some sharing an image or a voice note. Saved as text with speaker labels; the attached image or clip is summarised by its approved caption or transcript.' },
];

// Output kinds, for the Behavior Lab Output tab. "status" is what is true today, not the plan.
const OUTPUTS = [
  { id: 'text', name: 'Text', status: 'live', how: 'The chat model. Shaped by behaviors (system prompts) and the examples collected in Collect text.' },
  { id: 'code', name: 'Code', status: 'live', how: 'The chat model, with the Code behavior.' },
  { id: 'json', name: 'JSON', status: 'live', how: 'JSON-schema output with validation, available through the API.' },
  { id: 'tools', name: 'Tool calls', status: 'live', how: 'Function calling through the API; the Tool use behavior teaches the format.',
    note: 'The count is approved Tool use examples.' },
  { id: 'speech', name: 'Speech', status: 'data_ready', how: 'A separate text-to-speech model learns one voice from spoken replies collected in Ultra Data. The Lab collects, checks and exports that data. The model is not trained or served by the Lab yet.',
    export_url: '/api/ultra-data/export-speech', next: 'Export the speech-output set, run training/prepare_speech_output.py, fine-tune Qwen3-TTS on a GPU, then serve it behind the API.' },
  { id: 'image', name: 'Image', status: 'data_ready', how: 'A separate text-to-image model learns from approved captioned images collected in Ultra Data. The Lab collects, checks and exports the pairs. No image model is trained or served by the Lab yet.',
    export_url: '/api/ultra-data/export-image-output', next: 'Pick an open image model, fine-tune it on the exported images (LoRA), then serve it behind the API.' },
];

// metric: name, target, unit, better ('high'|'low'), pipeline it depends on.
const TARGETS = [
  { area: 'Mathematical reasoning', pipeline: 'text', metrics: [['MATH-500', 98.4], ['ARC-AGI', 87.3]] },
  { area: 'Code & debug', pipeline: 'text', metrics: [['HumanEval', 97.2], ['SWE-Bench', 63.4], ['LiveCode', 91.8]] },
  { area: 'Scientific reasoning', pipeline: 'text', metrics: [['GPQA', 95.8], ['MMLU-Pro', 92.1], ['PubMedQA', 94.7], ['SciFact', 96.2]] },
  { area: 'Vision & documents', pipeline: 'vision', metrics: [['MMMU', 96.3], ['DocVQA', 97.1], ['ChartQA', 95.4]] },
  { area: 'Audio & speech', pipeline: 'voice_in', metrics: [['WER (lower is better)', 2.1, 'low']] },
  { area: 'Tools & agents', pipeline: 'text', metrics: [['ToolBench', 94.3], ['WebArena', 71.2]] },
  { area: 'Structured data', pipeline: 'text', metrics: [['Spider', 91.7], ['WikiSQL', 97.4], ['JSON schema compliance', 100]] },
  { area: 'Multilingual', pipeline: 'text', metrics: [['FLORES+', 94.8]] },
  { area: 'Safety & alignment', pipeline: 'text', metrics: [['HarmBench', 99.1], ['TruthfulQA', 94.7]] },
  { area: 'Clinical analysis', pipeline: 'text', metrics: [['MedQA', 96.8], ['ClinicalBench', 94.2], ['ICD-10 F1', 97.4]] },
];
const flatTargets = () => TARGETS.flatMap(t => t.metrics.map(m => ({
  id: (t.area + '|' + m[0]).toLowerCase().replace(/[^a-z0-9]+/g, '_'), area: t.area, pipeline: t.pipeline, metric: m[0], target: m[1], better: m[2] || 'high',
})));

// The architecture on the platform page, set against what the Lab can actually train and serve today.
const ARCHITECTURE = [
  { layer: 'Input', planned: 'Unified multimodal encoder: text, image, audio, video, structured data.',
    actual: 'Ultra (Qwen3-Omni 30B-A3B) takes text, images and audio. Video and 4K frame analysis are not trained here.', status: 'partial' },
  { layer: 'Core', planned: 'Sparse MoE transformer (Axiom Zenith), 1.8T parameters, 512 experts, 8 active per token (about 47B active).',
    actual: 'Ultra is a sparse MoE (30B total, about 3B active) fine-tuned with LoRA. Flash is 9B and Pro is 27B, both dense. The Lab cannot pretrain or host 1.8T parameters. Code to pretrain a multimodal sparse MoE from scratch (router, top-k experts, expert parallelism, plus vision and speech encoders and a speech-code output) is written and CPU-tested for a 1B proof size, and two designs are sized as specs (Behavior Lab > Pretrain MoE): a 96-layer, 512-expert, about 700B one, and Axiom Zenith, the 1.8T target itself (training/config_moe_1p8t.yaml: 96 layers, d_model 8192, 512 experts of 1,472, top-8, about 1.80T total and 47B active). Neither is trained; no compute is committed to them. Also written and CPU-tested: sharded dense weights (FSDP), activation checkpointing, a speech pipeline with the open Mimi codec, video frames, optional pretrained eyes and ears, and a sharded tokeniser. No run on a real GPU yet, and the real Mimi and pretrained weights have not been tried.', status: 'gap' },
  { layer: 'Context', planned: '10M-token hierarchical attention.',
    actual: 'Chat context is set by NEXGEN_CONTEXT_TOKENS (8,192 by default). Hosted endpoints can be created with up to 131,072 tokens if the model and GPU allow it, and training/config_pro_long.yaml fine-tunes with YaRN scaling (written, not yet run on a GPU). 10M tokens is far beyond this.', status: 'gap' },
  { layer: 'Reasoning', planned: 'Extended thinking up to 100K tokens, search and self-critique.',
    actual: 'Extended thinking is live (budget up to 16,000 tokens, set per request). No tree search or self-critique loop.', status: 'partial' },
  { layer: 'Output', planned: 'One decoder for text, code, JSON, tool calls, image and audio tokens.',
    actual: 'Text, code, JSON-schema output and tool calls are live from the chat model. Speech and image output are separate models, not one decoder: the Lab collects and exports their training data (Behavior Lab > Output), but trains and serves neither yet.', status: 'partial' },
];

module.exports = { OUTPUTS, PIPELINES, TARGETS, ARCHITECTURE, flatTargets };
