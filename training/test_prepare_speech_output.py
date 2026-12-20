"""python test_prepare_speech_output.py  (needs ffmpeg on PATH)"""
import json, os, subprocess, tempfile, wave
import prepare_speech_output as p

def tone(path, sec):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency=300:duration={sec}", "-ac", "1", "-ar", "16000", path], check=True)

with tempfile.TemporaryDirectory() as d:
    src, out = os.path.join(d, "src"), os.path.join(d, "out"); os.makedirs(os.path.join(src, "audio"))
    tone(os.path.join(src, "ref.wav"), 8); tone(os.path.join(src, "audio/a.wav"), 2); tone(os.path.join(src, "audio/b.wav"), 0.3); tone(os.path.join(src, "audio/c.wav"), 3)
    rows = [{"audio": "audio/a.wav", "text": "Hello there."}, {"audio": "audio/b.wav", "text": "Too short."}, {"audio": "audio/c.wav", "text": " "}, {"audio": "audio/missing.wav", "text": "Gone."}]
    open(os.path.join(src, "train_raw.jsonl"), "w").write("\n".join(json.dumps(r) for r in rows))
    rep = p.prepare(src, out)
    assert rep["clips"] == 1 and len(rep["problems"]) == 3, rep
    assert any("no text" in x for x in rep["problems"]) and any("outside" in x for x in rep["problems"])
    with wave.open(os.path.join(out, "audio/a.wav")) as w: assert w.getframerate() == 24000 and w.getnchannels() == 1
    line = json.loads(open(os.path.join(out, "train_raw.jsonl")).read().strip()); assert line == {"audio": "audio/a.wav", "text": "Hello there.", "ref_audio": "ref.wav"}
print("speech output prep tests passed")
