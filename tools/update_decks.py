#!/usr/bin/env python3
"""영단어 카드에서 새로 만들거나 고친 DAY를 이 저장소에 반영한다.

쓰는 법: python3 tools/update_decks.py <db_list 결과 파일>
파일에는 {"data":{"day":46,"words":[{"en":..,"ko":[[품사,뜻],..]},..]},"id":"day46"} 같은 JSON 줄이 들어 있다.
내용이 달라진 DAY만 발음을 만들어 decks/day번호.json에 쓰고 index.html의 DAYS에 번호를 더한다.
마지막 줄에 RESULT {"changed":[46],"no_audio":[]} 를 출력한다. 커밋과 푸시는 하지 않는다.
"""
import base64, json, os, re, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(tempfile.gettempdir(), "word-cards-voice")
REL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
TTS, ASR = "kokoro-en-v0_19", "sherpa-onnx-whisper-base.en"


def read_docs(path):
    decks = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip().rstrip(",")
        if not line.startswith("{"):
            continue
        try:
            data = json.loads(line).get("data") or {}
        except (ValueError, AttributeError):
            continue
        day = data.get("day")
        if not isinstance(day, int) or not 0 < day < 1000 or not isinstance(data.get("words"), list):
            continue
        words = []
        for w in data["words"][:200]:
            en = str(w.get("en", "")).strip()[:80]
            ko = [[str(p)[:12], str(t)[:200]] for p, t in w.get("ko", [])]
            if en and ko:
                words.append({"en": en, "ko": ko})
        if words:
            decks[day] = words
    return decks


def load_voice():
    subprocess.run([sys.executable, "-m", "pip", "install", "--break-system-packages", "-q",
                    "sherpa-onnx==1.12.40", "soundfile", "numpy"], check=True)
    os.makedirs(WORK, exist_ok=True)
    for name, group in ((TTS, "tts-models"), (ASR, "asr-models")):
        if not os.path.isdir(f"{WORK}/{name}"):
            subprocess.run(["curl", "-sSLf", "-m", "500", "-o", f"{WORK}/m.tar.bz2", f"{REL}{group}/{name}.tar.bz2"], check=True)
            subprocess.run(["tar", "xjf", f"{WORK}/m.tar.bz2", "-C", WORK], check=True)
    import sherpa_onnx as s
    m, w = f"{WORK}/{TTS}/", f"{WORK}/{ASR}/base.en-"
    tts = s.OfflineTts(s.OfflineTtsConfig(model=s.OfflineTtsModelConfig(
        kokoro=s.OfflineTtsKokoroModelConfig(model=m + "model.onnx", voices=m + "voices.bin",
                                             tokens=m + "tokens.txt", data_dir=m + "espeak-ng-data"), num_threads=2)))
    asr = s.OfflineRecognizer.from_whisper(encoder=w + "encoder.int8.onnx", decoder=w + "decoder.int8.onnx",
                                           tokens=w + "tokens.txt", tail_paddings=300)
    return tts, asr


def speak(voice, en):
    import numpy as np, soundfile as sf
    tts, asr = voice
    norm = lambda x: re.sub(r"[^a-z ]", "", x.lower()).split()
    say = re.sub(r"[~…]", " ", re.sub(r" to ?[-~] ?v$", " to", en, flags=re.I)).strip()
    want, first, best = norm(say), None, None
    for sid, speed in ((1, .85), (1, .75), (3, .85), (3, 1), (6, .85), (2, .85)):
        a = tts.generate(say + ".", sid=sid, speed=speed)
        y, sr = np.array(a.samples), a.sample_rate
        k = np.where(abs(y) > .004)[0]
        if not len(k):
            continue
        y = y[max(0, k[0] - int(.12 * sr)):k[-1] + int(.2 * sr)]
        y = np.concatenate([np.zeros(int(.1 * sr)), y / abs(y).max() * .9, np.zeros(int(.1 * sr))])
        first = y if first is None else first
        q = asr.create_stream()
        q.accept_waveform(sr, np.concatenate([np.zeros(sr // 2), y, np.zeros(sr)]).astype("float32"))
        asr.decode_stream(q)
        got = norm(q.result.text)
        if got[:len(want)] == want:  # 다시 들어 봐서 같은 단어로 들리면 쓴다
            best = y
            break
    if first is None:
        return None
    sf.write(f"{WORK}/w.wav", first if best is None else best, sr)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", f"{WORK}/w.wav", "-ac", "1", "-b:a", "64k", f"{WORK}/w.mp3"], check=True)
    return "data:audio/mpeg;base64," + base64.b64encode(open(f"{WORK}/w.mp3", "rb").read()).decode()


def main():
    decks, voice, changed, no_audio = read_docs(sys.argv[1]), None, [], []
    page = os.path.join(ROOT, "index.html")
    for day, words in sorted(decks.items()):
        path = os.path.join(ROOT, "decks", f"day{day}.json")
        old = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else []
        if [(w["en"], w["ko"]) for w in old] == [(w["en"], w["ko"]) for w in words]:
            continue
        audio = {w["en"]: w["audio"] for w in old if w.get("audio")}
        try:
            for w in words:
                if w["en"] not in audio:
                    voice = voice or load_voice()
                    audio[w["en"]] = speak(voice, w["en"])
        except Exception as e:  # 발음을 못 만들어도 카드는 올린다. 그때는 기기의 음성으로 읽는다.
            print("발음을 만들지 못했습니다:", e, file=sys.stderr)
        rows = [{**w, **({"audio": audio[w["en"]]} if audio.get(w["en"]) else {})} for w in words]
        if any("audio" not in r for r in rows):
            no_audio.append(day)
        with open(path, "w", encoding="utf-8") as f:
            f.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]")
        changed.append(day)
    if changed:
        html = open(page, encoding="utf-8").read()
        m = re.search(r"const DAYS=\[([\d,]*)\];", html)
        days = sorted({int(x) for x in m[1].split(",") if x} | set(changed))
        open(page, "w", encoding="utf-8").write(html[:m.start()] + f"const DAYS=[{','.join(map(str, days))}];" + html[m.end():])
    print("RESULT", json.dumps({"changed": changed, "no_audio": no_audio}))


main()
