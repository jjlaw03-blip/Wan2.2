#!/usr/bin/env python3
"""Cut the Wan2.2 clips, narration and titles into the final ~2 minute video.

Inputs (all optional, so a timing preview can be built before anything is rendered):
  clips/shot_XX.mp4            Wan2.2 clips from generate_clips.py (or any 5 s clip)
  narration/<section_id>.wav   one voice-over file per section (wav/mp3/m4a/flac),
                               section ids are in shots.json
  music/bed.mp3                optional background music, looped and ducked low

Missing clips become labelled placeholder cards; missing narration becomes
silence timed at about 150 words per minute.

    python projects/capitalism_vs_socialism/assemble.py
    -> projects/capitalism_vs_socialism/capitalism_vs_socialism.mp4
"""
import argparse
import json
import shutil
import subprocess
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
W, H, FPS = 1280, 720, 24
LEAD, TAIL = 0.4, 0.8          # silence before/after each section's narration
WPM = 150                      # narration speed used when no audio file exists
AUDIO_EXT = (".wav", ".mp3", ".m4a", ".flac", ".ogg")

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True).stdout.strip()
    return float(out)


def find(folder, stem, exts):
    for ext in exts:
        f = folder / f"{stem}{ext}"
        if f.exists():
            return f
    return None


def font():
    for f in FONT_CANDIDATES:
        if Path(f).exists():
            return f
    found = shutil.which("fc-match") and subprocess.run(
        ["fc-match", "-f", "%{file}", "sans:bold"], capture_output=True, text=True).stdout
    return found or None


def drawtext(textfile, size, fontfile, y, box=True, alpha=None):
    parts = [f"textfile={textfile}", "expansion=none", f"fontsize={size}", "fontcolor=white",
             "x=(w-text_w)/2", f"y={y}", "line_spacing=8"]
    if fontfile:
        parts.append(f"fontfile={fontfile}")
    if box:
        parts += ["box=1", "boxcolor=black@0.45", "boxborderw=24"]
    if alpha:
        parts.append(f"alpha='{alpha}'")
    return "drawtext=" + ":".join(parts)


def render_shot(shot, target, build, fontfile):
    out = build / f"shot_{shot['id']}.mp4"
    clip = HERE / "clips" / f"shot_{shot['id']}.mp4"
    norm = f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    enc = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS), "-an"]
    if clip.exists():
        factor = target / duration(clip)   # >1 slows the clip down, <1 speeds it up
        vf = f"{norm},setpts=PTS*{factor:.5f},fps={FPS}"
        run(["ffmpeg", "-y", "-i", str(clip), "-vf", vf, "-t", f"{target:.3f}"] + enc + [str(out)])
        return out, True
    label = build / f"shot_{shot['id']}.txt"
    label.write_text(f"SHOT {shot['id']}  (Wan2.2 clip not rendered yet)\n\n"
                     + "\n".join(textwrap.wrap(shot["prompt"], 58)))
    vf = drawtext(label, 26, fontfile, "(h-text_h)/2", box=False)
    run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c=0x1c2230:s={W}x{H}:d={target:.3f}:r={FPS}",
         "-vf", vf] + enc + [str(out)])
    return out, False


def build_section(i, sec, plan, build, fontfile):
    shots = sec["shots"]
    narr = find(HERE / "narration", sec["id"], AUDIO_EXT)
    words = len(sec["narration"].split())
    narr_len = duration(narr) if narr else words * 60.0 / WPM
    native = plan.get("clip_seconds", 5.0625)
    total = max(narr_len + LEAD + TAIL, native * len(shots))
    per_shot = total / len(shots)

    parts, real = [], 0
    for shot in shots:
        path, ok = render_shot(shot, per_shot, build, fontfile)
        parts.append(path)
        real += ok
    listfile = build / f"section_{sec['id']}.txt"
    listfile.write_text("".join(f"file '{p.name}'\n" for p in parts))

    vf = "null"
    if sec.get("title"):
        tfile = build / f"title_{sec['id']}.txt"
        tfile.write_text(sec["title"])
        fade = "if(lt(t,0.3),0,if(lt(t,0.8),(t-0.3)/0.5,if(lt(t,2.8),1,if(lt(t,3.3),(3.3-t)/0.5,0))))"
        big = i == 0
        vf = drawtext(tfile, 72 if big else 54, fontfile, "(h-text_h)/2" if big else "h-text_h-90",
                      alpha=fade)

    out = build / f"section_{i:02d}_{sec['id']}.mp4"
    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listfile)]
    if narr:
        cmd += ["-i", str(narr)]
        af = f"[1:a]aresample=48000,aformat=channel_layouts=stereo,adelay={int(LEAD * 1000)}:all=1,apad[a]"
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        af = "[1:a]anull[a]"
    cmd += ["-filter_complex", f"[0:v]{vf}[v];{af}", "-map", "[v]", "-map", "[a]",
            "-t", f"{total:.3f}", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-r", str(FPS), "-c:a", "aac", "-b:a", "192k", str(out)]
    run(cmd)
    status = f"{real}/{len(shots)} clips, narration {'file' if narr else 'estimated'} {narr_len:.1f}s"
    print(f"  {sec['id']:<18} {total:5.1f}s  ({status})")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(HERE / "capitalism_vs_socialism.mp4"))
    p.add_argument("--music_volume", type=float, default=0.12)
    args = p.parse_args()

    plan = json.loads((HERE / "shots.json").read_text())
    build = HERE / "build"
    build.mkdir(exist_ok=True)
    fontfile = font()

    print(f"Assembling '{plan['title']}'")
    sections = [build_section(i, s, plan, build, fontfile) for i, s in enumerate(plan["sections"])]

    joined = build / "joined.mp4"
    (build / "sections.txt").write_text("".join(f"file '{s.name}'\n" for s in sections))
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(build / "sections.txt"),
         "-c", "copy", str(joined)])
    total = duration(joined)

    vf = f"fade=t=in:st=0:d=0.8,fade=t=out:st={total - 1.2:.3f}:d=1.2"
    music = find(HERE / "music", "bed", AUDIO_EXT)
    cmd = ["ffmpeg", "-y", "-i", str(joined)]
    if music:
        cmd += ["-stream_loop", "-1", "-i", str(music)]
        fc = (f"[0:v]{vf}[v];[1:a]aresample=48000,aformat=channel_layouts=stereo,"
              f"volume={args.music_volume}[m];[0:a][m]amix=inputs=2:duration=first:normalize=0,"
              f"afade=t=out:st={total - 2:.3f}:d=2[a]")
    else:
        fc = f"[0:v]{vf}[v];[0:a]afade=t=out:st={total - 1.2:.3f}:d=1.2[a]"
    cmd += ["-filter_complex", fc, "-map", "[v]", "-map", "[a]", "-t", f"{total:.3f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", args.out]
    run(cmd)
    print(f"Done: {args.out}  ({total:.1f}s)")


if __name__ == "__main__":
    main()
