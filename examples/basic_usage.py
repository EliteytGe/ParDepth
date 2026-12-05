"""Run from the project root with python -m examples.basic_usage."""

import argparse

import torch

from pardepth import ParallelDepthDecoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true", help="use the BF16 CUDA path")
    args = parser.parse_args()

    device = "cuda" if args.cuda else "cpu"
    model = ParallelDepthDecoder(width=96, depth=4, heads=2, head_dim=32, intermediate=256).to(device)
    shape = (2, 16, 4, 96)
    dtype = torch.bfloat16 if args.cuda else torch.float32
    states = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    if args.cuda:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(states)
    else:
        output = model.reference(states)
    output.float().square().mean().backward()
    print(f"{tuple(states.shape)} -> {tuple(output.shape)}")
    print(f"Finite input gradient: {bool(states.grad.isfinite().all())}")


if __name__ == "__main__":
    main()
