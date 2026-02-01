
from __future__ import annotations

import os
import json
import math
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Literal


def _list_default_modules() -> List[str]:
    # Standard Llama targets: attention (q/k/v/o) + MLP (up/down/gate)
    return ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]


@dataclass
class TrainConfig:
    # ---------- Paths / IO ----------
    data_dir: str = "data/corpus"                      # folder with DROP.jsonl, GSM8K.jsonl, ...
    datasets: List[str] = field(default_factory=lambda: ["DROP", "HotpotQA", "MATH", "GSM8K", "MBPP", "HumanEval"])
    output_dir: str = "outputs/mblora"
    model_name: str = "meta-llama/Llama-3.2-3B-Instruct"
    model_cache: Optional[str] = None                  # HF cache dir (optional)

    # ---------- Device / Precision ----------
    device: str = "cuda"                               # "cuda", "cuda:3", or "cpu"
    use_checkpointing: bool = False                    # gradient checkpointing in base LM

    # ---------- MB-LoRA ----------
    K: int = 8                                         # number of bases
    rank: int = 4                                      # rank per basis (r)
    top_m: int = 3                                     # active bases per example
    target_modules: List[str] = field(default_factory=_list_default_modules)
    stream_topm: bool = False                          # low-memory streaming path in MBLoraLinear

    # ---------- Controller ----------
    controller_width: int = 512
    controller_layers: int = 2
    use_sparse: bool = False                           # if True, use sparsemax; else softmax

    # ---------- Task Embedder (Transformers-only) ----------
    # "hf": small encoder via AutoModel; "llm": reuse the same causal LM (adapters disabled)
    embedder: Literal["hf", "llm"] = "llm"
    embedder_model: str = "sentence-transformers/all-MiniLM-L6-v2"  # only used when embedder="hf"
    embedder_max_len: int = 256

    # ---------- Tokenization / Packing ----------
    max_len_prompt: int = 2048
    max_len_target: int = 2048

    # ---------- Sampler / Batching (single task per batch) ----------
    batch_size: int = 4                                # total samples per task-batch
    target_pos_frac: float = 0.25                      # adaptive positive ratio
    pos_min: int = 1
    neg_min: int = 1
    pos_cap: Optional[int] = None
    neg_cap: Optional[int] = None
    shuffle: bool = False
    num_workers: int = 4
    seed: int = 42

    # ---------- Optimizer ----------
    lr_uv: float = 2e-4                                # adapters (U,V,s)
    lr_ctrl: float = 3e-4                              # controller
    weight_decay: float = 0.01
    weight_decay_ctrl: float = 0.0
    epochs: int = 5
    grad_accum: int = 4
    clip_norm: float = 1.0

    # ---------- Scheduler ----------
    warmup_frac_adapt: float = 0.05
    warmup_frac_ctrl: float = 0.12

    # ---------- Loss weights & temps ----------
    lambda_ce: float = 1.0                             # CE for fluency only (teacher forcing)
    lambda_nce: float = 0.5                            # GroupNCE (controller grads)
    lambda_lobo: float = 0.5                           # LOBO (controller grads)
    lambda_ortho: float = 1e-4                         # basis orthogonality regularizer
    lambda_l1_alpha: float = 0.0                       # sparsity on mixture weights
    nce_temperature: float = 0.5
    lobo_every: int = 1                                # apply LOBO every N optimizer steps
    lobo_subset: float = 1.0                           # fraction of batch to apply LOBO to (0<..<=1)
    dead_margin: float = 0.05                          # small margin for dead-basis penalty
    lambda_dead: float = 0.1
    basis_dropout: float = 0.2                         # basis dropout rate (0.0 = no dropout)

    def validate(self) -> None:
        if self.embedder not in ("hf", "llm"):
            raise ValueError("embedder must be 'hf' or 'llm'")
        if not (0.0 < self.lobo_subset <= 1.0):
            raise ValueError("lobo_subset must be in (0,1]")
        if self.top_m < 1 or self.top_m > self.K:
            raise ValueError("top_m must be in [1, K]")
        if self.batch_size < (self.pos_min + self.neg_min):
            raise ValueError("batch_size must be >= pos_min + neg_min")
    
    # ---------- Argparse wiring ----------
    @classmethod
    def add_argparse_args(cls, p) -> None:
        # Paths
        p.add_argument("--data_dir", type=str, default=cls.data_dir)
        p.add_argument("--datasets", type=str, default=",".join(cls().datasets),
                       help="Comma-separated dataset names (e.g., GSM8K,MATH,MBPP)")
        p.add_argument("--output_dir", type=str, default=cls.output_dir)
        p.add_argument("--model_name", type=str, default=cls.model_name)
        p.add_argument("--model_cache", type=str, default=cls.model_cache)

        # Device / precision
        p.add_argument("--device", type=str, default=cls.device)
        p.add_argument("--use_checkpointing", action="store_true", default=cls.use_checkpointing)

        # MB-LoRA
        p.add_argument("--K", type=int, default=cls.K)
        p.add_argument("--rank", type=int, default=cls.rank)
        p.add_argument("--top_m", type=int, default=cls.top_m)
        p.add_argument("--target_modules", type=str, default=",".join(_list_default_modules()))
        p.add_argument("--stream_topm", action="store_true", default=cls.stream_topm)

        # Controller
        p.add_argument("--controller_width", type=int, default=cls.controller_width)
        p.add_argument("--controller_layers", type=int, default=cls.controller_layers)
        p.add_argument("--use_sparse", action="store_true", default=cls.use_sparse)

        # Embedder
        p.add_argument("--embedder", type=str, choices=["hf", "llm"], default=cls.embedder)
        p.add_argument("--embedder_model", type=str, default=cls.embedder_model)
        p.add_argument("--embedder_max_len", type=int, default=cls.embedder_max_len)

        # Tokenization
        p.add_argument("--max_len_prompt", type=int, default=cls.max_len_prompt)
        p.add_argument("--max_len_target", type=int, default=cls.max_len_target)

        # Sampler / batching
        p.add_argument("--batch_size", type=int, default=cls.batch_size)
        p.add_argument("--target_pos_frac", type=float, default=cls.target_pos_frac)
        p.add_argument("--pos_min", type=int, default=cls.pos_min)
        p.add_argument("--neg_min", type=int, default=cls.neg_min)
        p.add_argument("--pos_cap", type=int, default=None)
        p.add_argument("--neg_cap", type=int, default=None)
        p.add_argument("--shuffle", action="store_true", default=cls.shuffle)
        p.add_argument("--num_workers", type=int, default=cls.num_workers)
        p.add_argument("--seed", type=int, default=cls.seed)

        # Optimizer
        p.add_argument("--lr_uv", type=float, default=cls.lr_uv)
        p.add_argument("--lr_ctrl", type=float, default=cls.lr_ctrl)
        p.add_argument("--weight_decay", type=float, default=cls.weight_decay)
        p.add_argument("--epochs", type=int, default=cls.epochs)
        p.add_argument("--grad_accum", type=int, default=cls.grad_accum)
        p.add_argument("--clip_norm", type=float, default=cls.clip_norm)

        # Scheduler
        p.add_argument("--warmup_frac_adapt", type=float, default=cls.warmup_frac_adapt)
        p.add_argument("--warmup_frac_ctrl", type=float, default=cls.warmup_frac_ctrl)

        # Loss weights
        p.add_argument("--lambda_ce", type=float, default=cls.lambda_ce)
        p.add_argument("--lambda_nce", type=float, default=cls.lambda_nce)
        p.add_argument("--lambda_lobo", type=float, default=cls.lambda_lobo)
        p.add_argument("--lambda_ortho", type=float, default=cls.lambda_ortho)
        p.add_argument("--lambda_l1_alpha", type=float, default=cls.lambda_l1_alpha)
        p.add_argument("--nce_temperature", type=float, default=cls.nce_temperature)
        p.add_argument("--lobo_every", type=int, default=cls.lobo_every)
        p.add_argument("--lobo_subset", type=float, default=cls.lobo_subset)
        p.add_argument("--dead_margin", type=float, default=cls.dead_margin)
        p.add_argument("--lambda_dead", type=float, default=cls.lambda_dead)
        p.add_argument("--basis_dropout", type=float, default=cls.basis_dropout)

    @classmethod
    def from_parsed_args(cls, args) -> "TrainConfig":
        # turn comma-lists into lists
        datasets = [s for s in (getattr(args, "datasets", "") or "").split(",") if s] or cls().datasets
        target_modules = [s for s in (getattr(args, "target_modules", "") or "").split(",") if s] or _list_default_modules()

        cfg = cls(
            data_dir=args.data_dir,
            datasets=datasets,
            output_dir=args.output_dir,
            model_name=args.model_name,
            model_cache=args.model_cache,

            device=args.device,
            use_checkpointing=args.use_checkpointing,

            K=args.K,
            rank=args.rank,
            top_m=args.top_m,
            target_modules=target_modules,
            stream_topm=args.stream_topm,

            controller_width=args.controller_width,
            controller_layers=args.controller_layers,
            use_sparse=args.use_sparse,

            embedder=args.embedder,
            embedder_model=args.embedder_model,
            embedder_max_len=args.embedder_max_len,

            max_len_prompt=args.max_len_prompt,
            max_len_target=args.max_len_target,

            batch_size=args.batch_size,
            target_pos_frac=args.target_pos_frac,
            pos_min=args.pos_min,
            neg_min=args.neg_min,
            pos_cap=args.pos_cap if args.pos_cap is not None else None,
            neg_cap=args.neg_cap if args.neg_cap is not None else None,
            shuffle=args.shuffle,
            num_workers=args.num_workers,
            seed=args.seed,

            lr_uv=args.lr_uv,
            lr_ctrl=args.lr_ctrl,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
            grad_accum=args.grad_accum,
            clip_norm=args.clip_norm,

            warmup_frac_adapt=args.warmup_frac_adapt,
            warmup_frac_ctrl=args.warmup_frac_ctrl,

            lambda_ce=args.lambda_ce,
            lambda_nce=args.lambda_nce,
            lambda_lobo=args.lambda_lobo,
            lambda_ortho=args.lambda_ortho,
            lambda_l1_alpha=args.lambda_l1_alpha,
            nce_temperature=args.nce_temperature,
            lobo_every=args.lobo_every,
            lobo_subset=args.lobo_subset,
            dead_margin=args.dead_margin,
            lambda_dead=args.lambda_dead,
            basis_dropout=args.basis_dropout
        )
        cfg.validate()
        return cfg

