
from typing import Optional, List, Dict, Tuple
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class MBLoraLinear(nn.Module):
    def __init__(self, base_linear: nn.Module, in_features: int, out_features: int,
                 K: int = 16, r: int = 4, top_m: int = 3, stream_topm: bool = False):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        
        self.K, self.r, self.top_m = K, r, max(1, min(top_m, K))
        self._alpha: Optional[torch.Tensor] = None
        self.U = nn.Parameter(torch.zeros(K, out_features, r))
        self.V = nn.Parameter(torch.zeros(K, in_features,  r))
        nn.init.kaiming_uniform_(self.U, a=5**0.5)
        nn.init.kaiming_uniform_(self.V, a=5**0.5)
        self.s = nn.Parameter(torch.ones(K))
        self.stream_topm = stream_topm

    def set_alpha(self, alpha: torch.Tensor):
        self._alpha = alpha
    
    def _basis_update(self, x, Vi, Ui):
        # x: [B,T,in], Vi: [B,in,r], Ui: [B,out,r]
        xVi = torch.einsum('bti,bir->btr', x, Vi)
        up  = torch.einsum('btr,bor->bto', xVi, Ui)
        return up
    
    def forward(self, x: torch.Tensor):
        y = self.base(x)
        alpha = self._alpha
        if alpha is None:
            return y
        
        # Handle [B, in] -> [B,1,in]
        need_unsq = (x.dim() == 2)
        if need_unsq:
            x = x.unsqueeze(1)
            y = y.unsqueeze(1)
        
        B, T, _ = x.shape
        if isinstance(alpha, tuple):
            alpha, top_idx, top_vals = alpha
        else:
            top_vals, top_idx = torch.topk(alpha, k=min(self.top_m, alpha.size(-1)), dim=-1)    # [B, m] each

        if not self.stream_topm:
            # Vectorized path, but memory friendlier (no [B,m,T,out] allocation)
            # Gather U, V for the top-m bases
            U = self.U[top_idx]                                           # [B, m, out, r]
            V = self.V[top_idx]                                           # [B, m, in,  r]

            # Scale U in-place by basis scales s and routing weights top_vals
            U.mul_(self.s[top_idx].unsqueeze(-1).unsqueeze(-1))           # [B, m, out, r]
            U.mul_(top_vals.unsqueeze(-1).unsqueeze(-1))                  # [B, m, out, r]

            # First contraction: x @ V  -> [B, m, T, r]
            xV = torch.einsum('bti,bmir->bmtr', x, V.contiguous())

            # Second contraction reduces m inside the einsum:
            # (xV: [B,m,T,r]) * (U: [B,m,out,r]) -> [B,T,out]
            delta = torch.einsum('bmtr,bmor->bto', xV, U.contiguous())

            y = y + delta                                                 # [B, T, out]
        else:
            # Streamed path, low memory
            # Accumulate one basis at a time: y += coef * ((x @ V_i) @ U_i^T)
            m = min(self.top_m, alpha.size(-1))
            for i in range(m):
                idx = top_idx[:, i]                             # [B]
                coef = top_vals[:, i].view(B, 1, 1)             # [B,1,1]
                Vi = self.V[idx].contiguous()                   # [B,in,r]
                Ui = (self.U[idx] * self.s[idx].unsqueeze(-1).unsqueeze(-1)).contiguous()

                # Recompute on backward; saves memory
                use_ckpt = x.requires_grad or self.U.requires_grad or self.V.requires_grad
                if use_ckpt:
                    updi = checkpoint(self._basis_update, x, Vi, Ui, use_reentrant=False)
                else:
                    updi = self._basis_update(x, Vi, Ui)
                y.add_(coef * updi)

                del Vi, Ui, updi
        
        if need_unsq:
            y = y.squeeze(1)
        return y

def wrap_mblora(model: nn.Module, K: int, r: int, top_m: int, name_filter=None,
                stream_topm: bool = False) -> List[Tuple[str, MBLoraLinear]]:
    try:
        import bitsandbytes as bnb
        LinearLike = (nn.Linear, bnb.nn.Linear4bit, bnb.nn.Linear8bitLt)
    except Exception:
        LinearLike = (nn.Linear,)

    def should(name: str):
        return True if name_filter is None else any(s in name for s in name_filter)

    adapted = []
    for name, module in list(model.named_modules()):
        if isinstance(module, LinearLike) and should(name):
            parent = model
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            attr = parts[-1]
            in_f = module.in_features
            out_f = module.out_features
            repl = MBLoraLinear(module, in_features=in_f, out_features=out_f, K=K, r=r, top_m=top_m, stream_topm=stream_topm)
            setattr(parent, attr, repl)
            adapted.append((name, repl))
    
    return adapted

def extract_mblora_state(model) -> Dict[str, Dict[str, torch.Tensor]]:
    """Return a nested dict: {module_name: {'U':..., 'V':..., 's':...}}"""
    out = {}
    for name, mod in model.named_modules():
        if mod.__class__.__name__ == "MBLoraLinear":  # or isinstance(mod, MBLoraLinear)
            out[name] = {
                "U": mod.U.detach().cpu(),
                "V": mod.V.detach().cpu(),
                "s": mod.s.detach().cpu(),
                "K": mod.K,
                "r": mod.r,
                "top_m": mod.top_m,
            }
    return out

def load_mblora_state(model, payload: Dict[str, Dict[str, torch.Tensor]]):
    misses = []
    for name, state in payload.items():
        mod = dict(model.named_modules()).get(name, None)
        if mod is None or mod.__class__.__name__ != "MBLoraLinear":
            misses.append(name); continue
        assert mod.K == state["K"] and mod.r == state["r"], f"Shape mismatch at {name}"
        with torch.no_grad():
            mod.U.copy_(state["U"])
            mod.V.copy_(state["V"])
            mod.s.copy_(state["s"])
    return misses

