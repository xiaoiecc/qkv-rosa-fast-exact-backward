"""Run one CPU training step after installing the package with pip install ."""

import torch

from qkv_rosa import SubsetQKVRosa, SubsetStep


def main():
    torch.manual_seed(42)
    model = SubsetQKVRosa(channels=32, n_bits=8)
    qkv = SubsetStep(model)
    other = torch.optim.AdamW(qkv.other_parameters(model), lr=0.003)
    x, target = torch.randn(2, 3, 64, 32)
    before = model.q_proj.weight.detach().clone()

    qkv.zero_grad()
    other.zero_grad(set_to_none=True)
    loss = (model(x) - target).square().mean()
    loss.backward()
    other.step()
    qkv.step()

    delta = (model.q_proj.weight.detach() - before).norm()
    if not torch.isfinite(loss) or not torch.isfinite(delta) or delta == 0:
        raise RuntimeError("Expected a finite loss and a nonzero Q update")
    print(f"loss={loss.item():.6f}  Q update norm={delta.item():.6f}")


if __name__ == "__main__":
    main()
