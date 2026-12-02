"""Optional local FLUX inference; not a preference-adapter training implementation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from gdtaid.m3_content import validate_scene
from gdtaid.m4_safety import SafetyGuard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, help="local JSON scene spec")
    parser.add_argument("--model", required=True, help="authorized local FLUX.1-dev weights")
    parser.add_argument("--output", default="artifacts/assets/candidate.png")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--adapter", help="optional already-trained local LoRA weights")
    args = parser.parse_args()
    scene = validate_scene(json.loads(Path(args.scene).read_text(encoding="utf-8")))
    if args.steps <= 0:
        parser.error("steps must be positive")
    decision = SafetyGuard().check(scene["asset_prompt"])
    if not decision.allowed:
        parser.error("asset prompt requires review")
    import torch
    from diffusers import FluxPipeline
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    pipe = FluxPipeline.from_pretrained(args.model, torch_dtype=dtype, local_files_only=True)
    if args.adapter:
        pipe.load_lora_weights(args.adapter, local_files_only=True)
    pipe.to(args.device)
    result = pipe(scene["asset_prompt"], num_inference_steps=args.steps, guidance_scale=3.5,
                  height=512, width=512, generator=torch.Generator(device=args.device).manual_seed(args.seed))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(output)
    output.with_suffix(".review.json").write_text(json.dumps({"research_only": True, "review_required": True,
        "visual_safety_verified": False, "seed": args.seed, "steps": args.steps}, indent=2), encoding="utf-8")
    print("Image candidate saved; independent visual review required.")


if __name__ == "__main__":
    main()
