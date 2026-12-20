"""Prepare the Lab's speech-output export for fine-tuning an open TTS model (Qwen3-TTS).

The Lab does not train the Qwen3-Omni talker. Speech output is a SEPARATE text-to-speech model that learns one voice
from the spoken replies collected in Ultra Data. This script checks and converts the export; it never touches a GPU.

  1. In the Lab: Ultra Data > export speech output (GET /api/ultra-data/export-speech) and unzip it.
  2. python prepare_speech_output.py --data speech-output-export --out tts_data
  3. Run the printed commands on a GPU machine (Qwen3-TTS repo, finetuning/ folder). 16 GB+ GPU for the 1.7B base.

The Qwen3-TTS fine-tuning recipe trains ONE speaker: every reply must be the same voice. STATUS: the file checks and the
resampling are tested here; the Qwen3-TTS commands are taken from its public fine-tuning guide and not yet run by us.
"""
import argparse, json, os, subprocess, sys, wave

TARGET_SR = 24000
MIN_CLIPS_WARN = 50      # a voice needs far more than this; below it the run is only a smoke test
MIN_SECONDS, MAX_SECONDS = 1.0, 30.0


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def resample(src, dst, ffmpeg="ffmpeg"):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    r = subprocess.run([ffmpeg, "-v", "error", "-y", "-i", src, "-ac", "1", "-ar", str(TARGET_SR), "-c:a", "pcm_s16le", dst],
                       capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(dst):
        raise RuntimeError(r.stderr.strip() or "ffmpeg failed")


def seconds(path):
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


def prepare(data_dir, out_dir, ffmpeg="ffmpeg"):
    rows = read_lines(os.path.join(data_dir, "train_raw.jsonl"))
    manifest_path = os.path.join(data_dir, "manifest.json")
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
    kept, problems, total = [], [], 0.0
    resample(os.path.join(data_dir, "ref.wav"), os.path.join(out_dir, "ref.wav"), ffmpeg)
    for i, r in enumerate(rows):
        text = (r.get("text") or "").strip()
        if not text:
            problems.append(f"line {i + 1}: no text"); continue
        try:
            dst = os.path.join(out_dir, r["audio"])
            resample(os.path.join(data_dir, r["audio"]), dst, ffmpeg)
            d = seconds(dst)
        except Exception as e:
            problems.append(f"line {i + 1}: {e}"); continue
        if not (MIN_SECONDS <= d <= MAX_SECONDS):
            problems.append(f"line {i + 1}: {d:.1f} s is outside {MIN_SECONDS:.0f}-{MAX_SECONDS:.0f} s"); continue
        kept.append({"audio": r["audio"], "text": text, "ref_audio": "ref.wav"}); total += d
    with open(os.path.join(out_dir, "train_raw.jsonl"), "w", encoding="utf-8") as f:
        for k in kept:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
    return {"clips": len(kept), "minutes": round(total / 60, 1), "problems": problems, "sample_rate": TARGET_SR,
            "single_speaker_required": bool(manifest.get("single_speaker_required", True))}


COMMANDS = """\
# On a GPU machine, from a clone of https://github.com/QwenLM/Qwen3-TTS (finetuning/ folder), with `pip install qwen-tts`:
python prepare_data.py --device cuda:0 --tokenizer_model_path Qwen/Qwen3-TTS-Tokenizer-12Hz \\
  --input_jsonl {out}/train_raw.jsonl --output_jsonl {out}/train_with_codes.jsonl
python sft_12hz.py --init_model_path Qwen/Qwen3-TTS-12Hz-1.7B-Base --output_model_path output \\
  --train_jsonl {out}/train_with_codes.jsonl --batch_size 2 --lr 2e-6 --num_epochs 10
# Flags and defaults can change between versions: check each script's --help first."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="unzipped speech-output export")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    a = ap.parse_args()
    rep = prepare(a.data, a.out, a.ffmpeg)
    print(json.dumps(rep, indent=2))
    if rep["clips"] == 0:
        sys.exit("No usable clips.")
    if rep["clips"] < MIN_CLIPS_WARN:
        print(f"WARNING: {rep['clips']} clips ({rep['minutes']} min) is a smoke test, not enough to learn a voice.")
    print("\n" + COMMANDS.format(out=a.out))


if __name__ == "__main__":
    main()
