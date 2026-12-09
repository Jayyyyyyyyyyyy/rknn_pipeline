#!/usr/bin/env python3
# 生成导航提示音到 assets/alerts/(48kHz S16)。
# - stop.wav: 优先由 assets/alerts/stop.mp3(用户提供)转码;源缺失时回退合成
#   特斯拉式急促三连警示音
# - 其余四条: macOS 中文女声 TTS(say Voice=Meijia, afconvert 转 WAV, ffmpeg 去首尾静音)
# 只在 macOS 上重生成;板上只需 rsync 现成 WAV,不做 TTS。p.s. aplay 只认 PCM WAV,mp3 需转码
import math
import os
import shutil
import struct
import subprocess
import tempfile
import wave

SR = 48000
VOICE = "Meijia"  # 美佳,zh_TW 女声
SPEECH_RATE = 180  # 词/分钟,略快些更利落


def _fade_gain(i, n, nf):
    if i < nf:
        return i / nf
    if i >= n - nf:
        return (n - 1 - i) / nf
    return 1.0


def tone(freq, dur, amp):
    n = int(SR * dur)
    nf = max(1, int(SR * 0.005))
    return [int(amp * 32767 * math.sin(2 * math.pi * freq * i / SR) * _fade_gain(i, n, nf))
            for i in range(n)]


def silence(dur):
    return [0] * int(SR * dur)


def write(path, samples, ch=1):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "w") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(SR)
        frames = bytearray()
        for s in samples:
            frames += struct.pack("<h", s) * ch
        w.writeframes(frames)
    print(f"{os.path.basename(path)}: {len(samples) / SR:.2f}s")


def tesla_alarm(path):
    # 前向碰撞警示风格:2.7kHz 三连急响,间隔一小组,紧迫但短(~0.9s)
    beep, gap, group_gap = tone(2700, 0.09, 0.75), silence(0.05), silence(0.18)
    samples = (beep + gap + beep + gap + beep + group_gap
               + beep + gap + beep + gap + beep)
    write(path, samples)


def stop_alert(path):
    src = os.path.join(os.path.dirname(path), "stop.mp3")
    if os.path.exists(src):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                        "-ar", str(SR), "-c:a", "pcm_s16le", path], check=True)
        with wave.open(path, "rb") as w:
            print(f"{os.path.basename(path)}: {w.getnframes() / w.getframerate():.2f}s (stop.mp3 转码)")
        return
    tesla_alarm(path)


def tts(path, text, tmpdir):
    stem = os.path.splitext(os.path.basename(path))[0]
    aiff = os.path.join(tmpdir, stem + ".aiff")
    raw = os.path.join(tmpdir, stem + "_raw.wav")
    subprocess.run(["say", "-v", VOICE, "-r", str(SPEECH_RATE), "-o", aiff, "--", text],
                   check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", f"LEI16@{SR}", "-c", "1", aiff, raw],
                   check=True)
    # 去首尾静音,避免播放尾部空等
    trim = ("silenceremove=start_periods=1:start_threshold=-45dB,"
            "areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw,
                    "-af", trim, "-c:a", "pcm_s16le", "-ar", str(SR), "-ac", "1", path],
                   check=True)
    with wave.open(path, "rb") as w:
        print(f"{os.path.basename(path)}: {w.getnframes() / w.getframerate():.2f}s")


def main():
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "alerts")
    stop_alert(os.path.join(root, "stop.wav"))
    if not shutil.which("say"):
        print("跳过语音四条: 当前平台无 macOS say(TTS 仅在 mac 上重生成,板上只播放)")
        return
    phrases = {
        "veer_left.wav": "向左前方",
        "veer_right.wav": "向右前方",
        "lost.wav": "盲道丢失，请注意",
        "sensor_warn.wav": "感知异常，请小心",
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in phrases.items():
            tts(os.path.join(root, name), text, tmp)


if __name__ == "__main__":
    main()
