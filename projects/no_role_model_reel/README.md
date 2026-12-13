# "No Role Model" claymation reel

A 60-second vertical (1080x1920, 30 fps) claymation-style animation, made as a
visual for J. Cole's "No Role Model" in the style of the hand-made clay music
reels on Instagram. It tells an original story that follows the song's theme,
not its lyrics: a kid growing up with nobody to look up to, chasing the shine,
then coming home to be the role model he never had.

The video has a **silent** audio track. Add the song yourself when you post it
(Instagram: *Add audio* → search "No Role Model"; CapCut: *Audio* → *Sounds*),
so the platform handles the music licence.

## Shots (5 s each)

| # | Time | Scene | Motion |
|---|------|-------|--------|
| 0 | 0:00 | Boy alone on the porch at dusk, empty driveway | push-in, street lamp flickers on, title pops in |
| 1 | 0:05 | Watching flashy celebrities on TV; mom heads to a night shift | TV-light flicker |
| 2 | 0:10 | Tiny kid under a giant billboard of chains and cars | tilt up, neon pulse |
| 3 | 0:15 | Teen walking a brick street at night | pull-back, steam, lamp stutter |
| 4 | 0:20 | Writing rhymes under the desk lamp | push-in, dust in the lamp light |
| 5 | 0:25 | First show under a single spotlight | flash cut, haze, parallax past the crowd |
| 6 | 0:30 | Club: she's all selfies, he's at the bar | pan, phone-flash strobes |
| 7 | 0:35 | He reaches out; she goes to the cameras | flash cut, paparazzi strobes |
| 8 | 0:40 | Alone in the penthouse with the likes | push-in, hearts float up |
| 9 | 0:45 | On the car hood over the town lights | pull-out, stars, fireflies |
| 10 | 0:50 | Teaching a kid to shoot on the old court | push-in, golden dust |
| 11 | 0:55 | Back on the same porch, together | pull-out, fireflies, fade out |

## How it is made

1. **Keyframes** (`keys/`): 12 stills generated on Higgsfield with the
   `z_image` model at 9:16 (prompts in `prompts.json`, about 0.15 credits each).
2. **Depth**: `make_reel.py` runs Depth Anything V2 small (ONNX, downloaded
   from Hugging Face on first run) on each keyframe.
3. **Animation**: each shot is warped on the CPU with a depth-driven parallax and
   dolly, so the clay figures move against the set. Light bloom, flicker and
   strobes, particles (steam, motes, fireflies, hearts, stars, haze), film grain,
   vignette, dissolves/flash cuts and the title are added per frame, then piped
   to ffmpeg.

```bash
pip install numpy pillow opencv-python-headless onnxruntime
python make_reel.py                    # -> no_role_model_reel.mp4 (~2-3 min on 4 cores)
python make_reel.py --preview 2.5,13   # -> build/preview_*.png
```

Edit `SHOTS` in `make_reel.py` to change camera moves, effects or cut types, and
`TITLE_TOP` / `TITLE_MAIN` for the title.

## Credits

- Title font: Luckiest Guy (Apache-2.0), `fonts/`.
- Depth model: Depth Anything V2 small (Apache-2.0), via onnx-community.
