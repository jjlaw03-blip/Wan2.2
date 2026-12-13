# Capitalism vs. Socialism: a 2-minute explainer made with Wan2.2

A balanced, neutral explainer built from 24 short clips generated with
**Wan2.2 T2V-A14B**, cut together with a voice-over, section titles and
optional music.

```
shots.json          narration + 24 shot prompts (edit this to change the film)
generate_clips.py   renders every shot with this repo's generate.py  -> clips/
assemble.py         cuts clips + narration + titles + music          -> capitalism_vs_socialism.mp4
clips/              shot_01.mp4 … shot_24.mp4 (Wan2.2 output)
narration/          intro.wav, capitalism.wav, … (one voice-over file per section)
music/              bed.mp3 (optional background music)
```

## How to make the video

1. **Render the clips (needs a GPU).** Wan2.2 T2V-A14B needs an 80 GB GPU
   (A100/H100/H200), or several smaller GPUs with `--nproc`.

   ```bash
   pip install -r requirements.txt
   huggingface-cli download Wan-AI/Wan2.2-T2V-A14B --local-dir ./Wan2.2-T2V-A14B
   python projects/capitalism_vs_socialism/generate_clips.py --ckpt_dir ./Wan2.2-T2V-A14B
   # 8 GPUs:            add --nproc 8
   # cheaper 480p draft: add --size 832*480
   # a few shots only:   add --only 01 02 03
   ```

   Each run makes one 81-frame, 16 fps clip (~5 s). Finished clips are skipped
   on re-runs, so the job can be stopped and resumed. To redo a shot you don't
   like, delete its file or pass `--only XX --force` with a different `--seed`.

   *Without your own GPU:* the same prompts work on any hosted Wan2.2 endpoint
   (for example Higgsfield's rented-GPU catalog lists `Wan-AI/Wan2.2-T2V-A14B`).
   Save each result as `clips/shot_XX.mp4`.

2. **Record or generate the narration.** One file per section, named after the
   section id below (`narration/intro.wav`, `narration/capitalism.wav`, …). Any TTS
   or a real voice works. Sections stretch to fit longer reads.

3. **Assemble** (CPU only, under a minute):

   ```bash
   python projects/capitalism_vs_socialism/assemble.py
   ```

   Missing clips appear as labelled placeholder cards and missing narration
   as timed silence, so you can preview the edit at any stage.

## Cartoon version (no GPU, no credits)

`make_cartoon.py` is the fun one: Professor Lemon, a talking lemon in a graduation
cap, explains both systems through two rival lemonade stands, a lemon grove
everyone owns, a boom-and-bust roller coaster and more. Cartoon characters
blink, bounce and lip-sync to the Piper narration, with synthesized pops,
boings, dings and a marimba music bed. Fonts in `fonts/` are Luckiest Guy
(Apache 2.0) and Fredoka (OFL 1.1).

```bash
pip install piper-tts pillow numpy
python projects/capitalism_vs_socialism/make_cartoon.py         # -> capitalism_vs_socialism_cartoon.mp4
python projects/capitalism_vs_socialism/make_cartoon.py --preview 25 47 92   # still frames only
```

## Free version (no GPU, no credits)

`make_free_video.py` makes the same 2-minute explainer without Wan2.2: animated
motion graphics drawn with Pillow, narration from the offline Piper voice
`en_US-ryan-high`, on-screen subtitles and a soft synthesized music bed. It runs
on a plain CPU in a few minutes.

```bash
pip install piper-tts pillow numpy
python projects/capitalism_vs_socialism/make_free_video.py      # -> capitalism_vs_socialism_free.mp4
python projects/capitalism_vs_socialism/make_free_video.py --preview 13 31 62   # still frames only
```

## Narration script

**intro** (`narration/intro.wav`, shots 01–03)  
> Two ideas have shaped the modern world more than almost any others: capitalism and socialism. Both promise prosperity. They just disagree on who should hold the keys.

**capitalism** (`narration/capitalism.wav`, shots 04–07)  
> Under capitalism, businesses and property are mostly privately owned. Prices are set by supply and demand, and people compete to build, sell, and earn. Profit is both the signal and the reward that tells resources where to go.

**capitalism_debate** (`narration/capitalism_debate.wav`, shots 08–11)  
> Supporters point to its track record: rapid innovation, consumer choice, and economic growth that has lifted billions out of poverty. Critics point to its downsides: inequality, boom and bust cycles, and markets that can ignore costs like pollution.

**socialism** (`narration/socialism.wav`, shots 12–15)  
> Socialism starts from a different question. What if the major means of production, like factories, land, and key industries, were owned collectively, by workers or the state? The goal is to share wealth more evenly and guarantee basics like healthcare, housing, and education.

**socialism_debate** (`narration/socialism_debate.wav`, shots 16–19)  
> Supporters say it puts people before profit and reduces poverty and insecurity. Critics argue that central planning struggles to set prices, weakens incentives to innovate, and in its most authoritarian forms has concentrated power and limited freedom.

**mixed** (`narration/mixed.wav`, shots 20–22)  
> In practice, almost no country is purely one or the other. Most are mixed economies: private markets alongside public services, safety nets, and regulation. The real debate is about the balance.

**outro** (`narration/outro.wav`, shots 23–24)  
> So how much should the market decide, and how much should we decide together? That debate is far from over. Where would you draw the line?

_240 words, about 1:36 read aloud at 150 wpm. The 24 five-second shots set the pace, so the finished cut runs about 2:00–2:10._

## Shot list (24 × ~5 s Wan2.2 T2V-A14B clips)

| Shot | Section | Prompt |
|---|---|---|
| 01 | intro | Aerial drone shot at sunrise over a vast modern city of glass skyscrapers, morning mist drifting between the towers, the camera slowly pushes forward as golden light spreads across the rooftops |
| 02 | intro | Close-up of an old brass key resting on a weathered wooden table, two hands slowly reach toward it from opposite sides of the frame, dramatic warm side lighting, dust floating in the air |
| 03 | intro | A giant antique brass balance scale stands in a vast marble hall, one pan holds a pile of gold coins and the other holds a small wooden model house, the scale gently tips back and forth, beams of light fall through tall windows, slow orbiting camera |
| 04 | capitalism | A small bakery owner unlocks the glass front door of their shop at dawn and sets trays of fresh golden bread in the window display, warm interior light spilling onto a quiet street, gentle handheld camera |
| 05 | capitalism | A busy stock exchange trading floor, traders in suits talk on phones and gesture at walls of glowing screens showing abstract colorful line charts, the camera glides slowly through the crowd |
| 06 | capitalism | Aerial shot of a huge shipping port, towering cranes lift colorful containers onto a massive cargo ship, trucks moving in lines below, bright midday sun, the camera slowly tracks sideways |
| 07 | capitalism | A lively shopping street full of people browsing storefronts and carrying shopping bags, street vendors selling fruit, a slow tracking shot moving down the sidewalk in warm afternoon light |
| 08 | capitalism_debate | A young inventor in a cluttered garage workshop solders a circuit board under a desk lamp, tiny sparks and smoke curling up, then looks up with a satisfied smile, close-up, warm moody light |
| 09 | capitalism_debate | Night aerial view of a sprawling megacity, district after district of lights switching on across the landscape, highways glowing with streams of traffic, the camera slowly pulls back to reveal the scale |
| 10 | capitalism_debate | Slow vertical tilt from a luxury rooftop terrace with an infinity pool down to a dense crowded neighborhood of small tin-roofed houses directly below, late afternoon haze, strong visual contrast |
| 11 | capitalism_debate | Industrial factory smokestacks pour thick gray smoke into an orange evening sky above a polluted river, silhouetted power lines, slow panning camera, somber muted atmosphere |
| 12 | socialism | Inside a large factory hall, a group of workers in blue overalls stand around a long table and raise their hands together to vote, machinery in the background, warm light through high windows, slow push in |
| 13 | socialism | Wide shot of endless golden wheat fields at sunset, a group of farmers harvest side by side while combine harvesters move in the distance, the camera slowly cranes upward |
| 14 | socialism | A clean bright modern public hospital corridor, nurses and doctors in scrubs walk past, a nurse gently helps an elderly patient in a wheelchair, soft daylight, smooth dolly shot |
| 15 | socialism | A bright public school classroom full of children eagerly raising their hands, a teacher points at simple drawings on a chalkboard, sunlight through large windows, gentle camera move across the desks |
| 16 | socialism_debate | Volunteers in aprons serve hot meals to a line of smiling people in a warm community hall, steam rising from large pots, string lights overhead, hopeful mood, slow tracking shot |
| 17 | socialism_debate | A vast gray government office with endless rows of identical desks, clerks stamping tall stacks of paper forms under flickering fluorescent lights, slow dolly down the aisle, cold desaturated colors |
| 18 | socialism_debate | A long queue of people in heavy winter coats waits outside a shop on a snowy overcast day, through the window the shelves are nearly empty, muted colors, static wide shot with falling snow |
| 19 | socialism_debate | Low angle shot of a massive brutalist concrete government building with an enormous staircase, a single small figure slowly climbs the steps, gray overcast sky, imposing and cold atmosphere |
| 20 | mixed | A modern public tram glides down a sunny city street lined with busy private cafes and shops, cyclists and pedestrians crossing, vibrant everyday life, the camera slowly pans with the tram |
| 21 | mixed | A sunny public park where families picnic on the grass while food truck vendors serve customers along the path, children playing near a fountain, relaxed atmosphere, slow wide pan |
| 22 | mixed | A giant antique brass balance scale in a vast marble hall, one pan holds gold coins and the other a small wooden model house, the scale settles perfectly level and still, warm light beams fall through tall windows, slow push in |
| 23 | outro | A family of different generations sits around a kitchen table at dinner, having an animated friendly discussion, gesturing and laughing, warm lamp light, cozy home, slow push in |
| 24 | outro | Aerial drone shot at dusk over a vast modern city of glass skyscrapers, the city lights flicker on one by one as the sky turns deep blue, the camera slowly pulls back and rises into the clouds |

Every prompt gets this style suffix: _cinematic documentary footage, 35mm film look, natural soft lighting, shallow depth of field, smooth steady camera movement, rich but realistic colors, high detail, no text, no logos_
