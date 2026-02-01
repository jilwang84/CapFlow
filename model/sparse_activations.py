
import torch


def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    z_sorted, _ = torch.sort(logits, dim=dim, descending=True)
    z_cumsum = torch.cumsum(z_sorted, dim=dim)
    k_range = torch.arange(1, logits.size(dim)+1, device=logits.device, dtype=logits.dtype).view(
        *([1]* (logits.dim()-1)), -1
    )
    cond = 1 + k_range * z_sorted > z_cumsum
    k_z = cond.sum(dim=dim, keepdim=True)
    tau = (z_cumsum.gather(dim, k_z - 1) - 1) / k_z.clamp_min(1)
    p = torch.clamp(logits - tau, min=0.0)
    return p / p.sum(dim=dim, keepdim=True).clamp_min(1e-12)

def soft_or_sparsemax(logits: torch.Tensor, use_sparse: bool, dim: int = -1, temperature: float = 1.0) -> torch.Tensor:
    if temperature != 1.0:
        logits = logits / max(1e-6, temperature)
    if use_sparse:
        return sparsemax(logits, dim=dim)
    return torch.softmax(logits, dim=dim)

