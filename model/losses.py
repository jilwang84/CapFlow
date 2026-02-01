
from typing import List
from collections import defaultdict
import torch
import torch.nn.functional as F
from .mblora import MBLoraLinear


def token_logp_from_logits(
    logits: torch.Tensor,   # [B, T, V]
    labels: torch.Tensor,   # [B, T], -100 = ignore
    ignore_index: int = -100,
) -> torch.Tensor:
    B, T, V = logits.shape
    # CE returns per-token NLL in [B*T]; reshape back to [B,T]
    loss_tok = F.cross_entropy(
        logits.reshape(-1, V),
        labels.reshape(-1),
        ignore_index=ignore_index,
        reduction="none",
    ).view(B, T)
    mask = (labels != ignore_index)
    # sequence log-prob = - sum of token NLL over non-ignored positions
    return -(loss_tok * mask).sum(dim=1)  # [B]

def groupnce_loss(seq_logp: torch.Tensor, by_tid: defaultdict, pos_mask_cpu: List[bool], temperature: float = 0.7) -> torch.Tensor:
    losses = []
    for tid, idxs in by_tid.items():
        pos = [i for i in idxs if pos_mask_cpu[i]]
        neg = [i for i in idxs if not pos_mask_cpu[i]]
        if not pos or not neg:
            continue
        numer = torch.stack([seq_logp[i] for i in pos]) / temperature
        denom = torch.stack([seq_logp[i] for i in pos + neg]) / temperature
        # (1)
        l = -(numer - torch.logsumexp(denom, dim=0)).mean()
        losses.append(l)
    if not losses:
        return torch.tensor(0.0, device=seq_logp.device)
    return torch.stack(losses).mean()

def lobo_loss(
    alpha: torch.Tensor,              # [B,K], probs from controller (requires_grad)
    top_idx: torch.Tensor,            # [B,m], indices of selected bases
    seq_logp_main: torch.Tensor,      # [B], treat as reward source (no grad)
    seq_logp_minus_list: List[torch.Tensor],  # m tensors [B]
    scores: torch.Tensor,             # [B] in [0,1]
    dead_margin: float = 0.05,
    eps: float = 1e-8,
    dead_weight: float = 1.0
) -> torch.Tensor:
    m = top_idx.size(1)
    if m == 0:
        return torch.zeros((), device=alpha.device, dtype=alpha.dtype)
    
    # Optional: guard that inputs agree on m
    if len(seq_logp_minus_list) != m:
        raise ValueError(f"Mismatch: top_idx has m={m}, but got {len(seq_logp_minus_list)} minus tensors")

    # [B,m] deltas: effect of removing each selected basis
    deltas = seq_logp_main.unsqueeze(1) - torch.stack(seq_logp_minus_list, dim=1)  # [B,m]

    # Soft sign keeps calibration from scores
    sgn = (scores * 2.0 - 1.0).unsqueeze(1)  # [B,1]

    # Probabilities of each selected basis
    pk = alpha.gather(1, top_idx).clamp_min(eps)  # [B,m]
    log_pk = pk.log()

    # Variance reduction: center per example over m, and clip
    deltas_c = (deltas - deltas.mean(dim=1, keepdim=True)).clamp(-5.0, 5.0).detach()

    # Policy gradient term (REINFORCE)
    loss_pg = -(sgn * deltas_c * log_pk).mean()

    # Dead-basis penalty
    penalty = F.relu(dead_margin - deltas.abs().detach()) / max(dead_margin, 1e-8)  # [B,m] in [0,1]
    loss_dead = (penalty * pk).mean()

    return loss_pg + dead_weight * loss_dead

def orthogonality_loss_bases(adapted: list[tuple[str, MBLoraLinear]]) -> torch.Tensor:
    loss = torch.zeros((), device=adapted[0][1].U.device)
    for _, m in adapted:
        for W in (m.U, getattr(m, "V", None)):
            if W is None:
                continue
            K = W.shape[0]
            Wf = W.reshape(K, -1)                    # [K, D]
            G  = Wf @ Wf.T                           # [K, K]
            I  = torch.eye(K, device=G.device, dtype=G.dtype)
            loss = loss + (G - I).pow(2).mean()
    return loss

