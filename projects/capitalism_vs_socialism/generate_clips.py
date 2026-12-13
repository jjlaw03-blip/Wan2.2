#!/usr/bin/env python3
"""Render every shot in shots.json with Wan2.2 T2V-A14B (this repo's generate.py).

Needs a CUDA GPU (80 GB for a single-GPU run, or several smaller GPUs with
--nproc) and the Wan2.2-T2V-A14B weights, e.g.:

    huggingface-cli download Wan-AI/Wan2.2-T2V-A14B --local-dir ./Wan2.2-T2V-A14B

Examples (run from anywhere):

    # single GPU, 720p, model offloading to fit in 80 GB
    python projects/capitalism_vs_socialism/generate_clips.py --ckpt_dir ./Wan2.2-T2V-A14B

    # 8 GPUs, faster
    python projects/capitalism_vs_socialism/generate_clips.py --ckpt_dir ./Wan2.2-T2V-A14B --nproc 8

    # cheaper/faster draft at 480p, only shots 01-03
    python projects/capitalism_vs_socialism/generate_clips.py --ckpt_dir ./Wan2.2-T2V-A14B --size 832*480 --only 01 02 03

Finished clips land in clips/shot_XX.mp4. Existing clips are skipped, so the
script can be stopped and restarted.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt_dir", required=True, help="Path to the Wan2.2-T2V-A14B weights")
    p.add_argument("--size", default="1280*720", choices=["1280*720", "832*480", "720*1280", "480*832"])
    p.add_argument("--nproc", type=int, default=1, help="GPUs to use (torchrun + FSDP + Ulysses when > 1)")
    p.add_argument("--seed", type=int, default=2026, help="Base seed; shot N uses seed + N")
    p.add_argument("--only", nargs="*", help="Shot ids to render, e.g. 01 05 12")
    p.add_argument("--force", action="store_true", help="Re-render clips that already exist")
    p.add_argument("--dry_run", action="store_true", help="Print the commands without running them")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="Extra args after -- go straight to generate.py")
    args = p.parse_args()

    plan = json.loads((HERE / "shots.json").read_text())
    style = plan["style_suffix"]
    clips_dir = HERE / "clips"
    clips_dir.mkdir(exist_ok=True)
    ckpt = str(Path(args.ckpt_dir).resolve())
    extra = [a for a in (args.extra or []) if a != "--"]

    shots = [s for sec in plan["sections"] for s in sec["shots"]]
    if args.only:
        shots = [s for s in shots if s["id"] in set(args.only)]

    for shot in shots:
        out = clips_dir / f"shot_{shot['id']}.mp4"
        if out.exists() and not args.force:
            print(f"[skip] {out.name} exists")
            continue
        prompt = f"{shot['prompt']}, {style}"
        if args.nproc > 1:
            launcher = ["torchrun", f"--nproc_per_node={args.nproc}", "generate.py",
                        "--dit_fsdp", "--t5_fsdp", f"--ulysses_size={args.nproc}"]
        else:
            launcher = [sys.executable, "generate.py", "--offload_model", "True",
                        "--convert_model_dtype", "--t5_cpu"]
        cmd = launcher + [
            "--task", "t2v-A14B",
            "--size", args.size,
            "--ckpt_dir", ckpt,
            "--base_seed", str(args.seed + int(shot["id"])),
            "--save_file", str(out),
            "--prompt", prompt,
        ] + extra
        print(f"[render] shot {shot['id']}: {shot['prompt'][:70]}...")
        if args.dry_run:
            print("   ", " ".join(repr(c) if " " in c else c for c in cmd))
            continue
        subprocess.run(cmd, cwd=REPO, check=True)

    print("Done. Next: python projects/capitalism_vs_socialism/assemble.py")


if __name__ == "__main__":
    main()
