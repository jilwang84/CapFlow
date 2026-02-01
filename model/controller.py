
import math
import torch
from torch import nn
import torch.nn.functional as F
from typing import Optional, List, Tuple
from transformers import AutoModel, AutoTokenizer
from contextlib import contextmanager


class TaskController(nn.Module):
    def __init__(self, dim_in: int, K: int, width: int = 512, layers: int = 2,
                 use_sparse: bool = False, temperature: Optional[float] = None):
        super().__init__()
        blocks = [nn.LayerNorm(dim_in)]
        hidden = dim_in
        for _ in range(layers):
            blocks += [nn.Linear(hidden, width), nn.GELU()]
            hidden = width
        self.backbone = nn.Sequential(*blocks)
        self.head_logits = nn.Linear(hidden, K)
        self.head_temp   = nn.Linear(hidden, 1)
        self.logT0 = nn.Parameter(torch.zeros(1))
        self.use_sparse = use_sparse
        self.temperature = temperature if temperature is not None else 2.0
    
    def forward(self, z):
        h = self.backbone(z)                  # [B, H]
        logits = self.head_logits(h)          # [B, K]

        # per-task log-temperature
        delta_t = self.head_temp(h)           # [B, 1], unconstrained
        delta_t = 0.1 * delta_t

        # (1)
        logT_base = math.log(self.temperature)
        logT = logT_base + delta_t          # [B,1]
        T = torch.exp(logT)                 # > 0

        logits_scaled = logits / T           # broadcast over K

        alpha = soft_or_sparsemax(
            logits_scaled,
            use_sparse=self.use_sparse,
            dim=-1,
            temperature=None,  # T already applied
        )

        # save for regularization / logging
        self._last_logT = logT.detach()

        return alpha, logits_scaled

def soft_or_sparsemax(logits: torch.Tensor, use_sparse: bool, dim: int = -1, temperature: Optional[float] = None) -> torch.Tensor:
    if temperature and temperature != 1.0:
        logits = logits / max(1e-6, temperature)
    if use_sparse:
        return sparsemax(logits, dim=dim)
    return torch.softmax(logits, dim=dim)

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


@contextmanager
def adapters_disabled(model: nn.Module):
    stash = []
    for _, m in model.named_modules():
        if hasattr(m, "set_alpha"):
            prev = getattr(m, "_alpha", None)
            stash.append((m, prev))
            m.set_alpha(None)
    try:
        yield
    finally:
        for m, prev in stash:
            m.set_alpha(prev)

class TaskEmbedder:
    def __init__(self,
                 kind: str,                                     # "hf" or "llm"
                 tok_llm,                                       # Tokenizer used for LLM (pass even if kind="hf")
                 model_llm: Optional[nn.Module] = None,         # Pass when kind="llm"
                 encoder_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 max_len: int = 256,
                 normalize: bool = True):
        """
        - kind="hf": loads a small encoder with AutoModel + mean pooling (CPU)
        - kind="llm": reuses the same LLM for embeddings (GPU), with adapters disabled
        """
        self.kind = kind
        self.tok_llm = tok_llm
        self.max_len = max_len
        self.normalize = normalize
        self.cache = {}

        if kind == "hf":
            # Small encoder on CPU; mean pool last hidden state with attention mask
            self.enc_tok = AutoTokenizer.from_pretrained(encoder_name)
            self.enc = AutoModel.from_pretrained(encoder_name)
            self.enc.eval().to("cpu")
            self.dim = int(self.enc.config.hidden_size)
        elif kind == "llm":
            assert model_llm is not None, "TaskEmbedder(kind='llm') requires model_llm"
            self.model = model_llm
            self.dim = int(self.model.config.hidden_size)
        else:
            raise ValueError("TaskEmbedder.kind must be 'hf' or 'llm'")

    @torch.no_grad()
    def _mean_pool(self, last_hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # Last_hidden: [B,T,H], attn_mask: [B,T]
        mask = attn_mask.float().unsqueeze(-1)          # [B, T, 1]
        summed = (last_hidden * mask).sum(dim=1)        # [B, H]
        denom = mask.sum(dim=1).clamp_min(1e-6)         # [B, 1]
        z = summed / denom
        if self.normalize:
            z = F.normalize(z, p=2, dim=-1)
        return z

    @torch.no_grad()
    def encode(self, questions: List[str], device: Optional[str] = None) -> torch.Tensor:
        """
        Returns embeddings on CPU by default; pass device to move to GPU for the controller.
        Uses a small HF encoder (CPU) or the same LLM (GPU, adapters disabled) based on `kind`.
        Caches by exact question string.
        """
        # 0) Pull cached hits
        outs = [self.cache[q] if q in self.cache else None for q in questions]

        # 1) Build order-preserving list of unique misses
        uniq, where = [], {}
        for q in questions:
            if q not in self.cache and q not in where:
                where[q] = len(uniq)
                uniq.append(q)

        # 2) Encode unique misses once
        if uniq:
            if self.kind == "hf":
                toks = self.enc_tok(
                    uniq, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt"
                )  # CPU
                res = self.enc(**toks)                              # CPU forward
                H = res.last_hidden_state                           # [B,T,H] (AutoModel always returns this)
                z = self._mean_pool(H, toks["attention_mask"])      # CPU
            else:  # "llm"
                # Run on same device as the training model
                dev = next(self.model.parameters()).device
                toks = self.tok_llm(
                    uniq, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt"
                )
                toks = {k: v.to(dev) for k, v in toks.items()}
                was_training = self.model.training
                self.model.eval()
                with adapters_disabled(self.model):
                    res = self.model(**toks, output_hidden_states=True)
                if was_training:
                    self.model.train()
                H = res.hidden_states[-1]                           # [B,T,H]
                z = self._mean_pool(H, toks["attention_mask"])      # [B,H] on GPU
                z = z.to("cpu")                                     # Cache on CPU

            z = z.detach().float()

            # 3) Write into cache and scatter to all positions that need it
            for q, u in where.items():
                self.cache[q] = z[u]
            for i, q in enumerate(questions):
                if outs[i] is None:
                    outs[i] = self.cache[q]

        # 4) Stack and (optionally) move to device
        Z = torch.stack(outs, dim=0)        # CPU
        return Z.to(device, non_blocking=True) if device is not None else Z

