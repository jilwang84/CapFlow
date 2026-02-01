
import re
import os
import json
import math
import random
from tqdm.auto import tqdm
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from contextlib import nullcontext, contextmanager

from .configs import TrainConfig
from .data import load_corpus, CodePairs, collate, TaskBatchSampler
from .mblora import wrap_mblora, extract_mblora_state
from .controller import TaskController, TaskEmbedder
from .losses import groupnce_loss, lobo_loss, orthogonality_loss_bases, token_logp_from_logits


def set_seed(seed: int):
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def pin_visible_device(device_arg: str):
    """
    If device_arg looks like 'cuda:3', set CUDA_VISIBLE_DEVICES to '3'
    and return 'cuda'. Otherwise return 'cpu' or the original string.
    """
    # Interpret cuda:PHYS_IDX as a *physical* index; make it the only visible device
    m = re.match(r"cuda:(\d+)$", str(device_arg).lower())
    if m:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = m.group(1)
        return "cuda"
    return "cuda" if torch.cuda.is_available() and str(device_arg).lower().startswith("cuda") else "cpu"

@contextmanager
def temporarily_eval(model):
    was_training = model.training
    try:
        model.eval()
        yield
    finally:
        if was_training:
            model.train()

def train_mblora(cfg: TrainConfig):
    set_seed(cfg.seed)
    device = pin_visible_device(cfg.device)
    out = Path(cfg.output_dir); out.mkdir(parents=True, exist_ok=True)

    # NEW: temperature log file (overwrite if exists)
    temp_log_file = out / "temperature_log.jsonl"
    if temp_log_file.exists():
        temp_log_file.unlink()

    # --- Tokenizer ---
    tok = AutoTokenizer.from_pretrained(cfg.model_name, cache_dir=cfg.model_cache, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # --- Model ---
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        raise NotImplementedError(f"Unsupported device type: {device}")
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        cache_dir=cfg.model_cache,
        dtype=dtype,
        attn_implementation="flash_attention_2",
        low_cpu_mem_usage=True,
        device_map={"": 0}
    )
    amp_ctx = torch.autocast(device_type=device, dtype=dtype)

    # Memory-savers for training
    model.config.use_cache = False                  # Always off during training
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if getattr(cfg, "use_checkpointing", False):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
    for p in model.parameters():
        p.requires_grad = False
    model.train()

    # --- Adapters ---
    names = cfg.target_modules or ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
    adapted = wrap_mblora(model, K=cfg.K, r=cfg.rank, top_m=cfg.top_m,
                          name_filter=names, stream_topm=cfg.stream_topm)
    assert adapted, "No adapted Linear layers were wrapped."
    
    # Co-locate adapters
    dev = next(model.parameters()).device
    mdty = next(model.parameters()).dtype
    for _, mbl in adapted:
        mbl.to(dev, dtype=mdty)

    # --- Controller & embedder ---
    emb = TaskEmbedder(
        kind=cfg.embedder,                  # "hf" or "llm"
        tok_llm=tok,
        model_llm=(model if cfg.embedder == "llm" else None),
        encoder_name=cfg.embedder_model,
        max_len=cfg.embedder_max_len,
        normalize=True
    )

    ctrl = TaskController(dim_in=emb.dim, K=cfg.K, width=cfg.controller_width,
                          layers=cfg.controller_layers, use_sparse=cfg.use_sparse).to(dev, dtype=mdty)
    
    # --- Data ---
    items = load_corpus(cfg.data_dir, ",".join(cfg.datasets))
    ds = CodePairs(items, tok, cfg.max_len_prompt, cfg.max_len_target)

    sampler = TaskBatchSampler(
        items,
        batch_size=cfg.batch_size,      # total samples per task/batch
        target_pos_frac=cfg.target_pos_frac,
        pos_min=cfg.pos_min,
        neg_min=cfg.neg_min,
        pos_cap=cfg.pos_cap,
        neg_cap=cfg.neg_cap,
        shuffle=cfg.shuffle,
        seed=cfg.seed
    )

    num_workers = getattr(cfg, "num_workers", 4)
    dl = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        **({"prefetch_factor": 4} if num_workers > 0 else {}),
        collate_fn=lambda batch: collate(batch, tok.pad_token_id),
    )

    # Helper schedules  ---------------------------------------------
    def temp_schedule(frac: float) -> float:
        if frac <= 0.6:
            return 2.0 - (2.0 - 1.0) * (frac / 0.6)
        return 1.0

    def entropy_schedule(frac: float) -> float:
        if frac <= 0.6:
            return 5e-3
        return 5e-3 - (4e-3) * ((frac - 0.6) / 0.4)
    # -----------------------------------------------------------------

    update_step = 0
    global_step = 0
    for epoch in range(cfg.epochs):
        if epoch != 0:
            sampler.set_epoch(epoch)        # Reshuffle sampler each epoch
        steps_per_epoch = len(sampler)
        if steps_per_epoch == 0:
            raise RuntimeError("No batches were constructed. Check TaskBatchSampler thresholds/mins.")

        if epoch == 0:
            # --- Optim/sched ---
            mparams = [p for _, m in adapted for p in m.parameters() if p.requires_grad]
            cparams = list(ctrl.parameters())
            
            # --- Separate optimizers & schedulers ---------------------
            fused_ok = hasattr(torch.optim.AdamW, "fused")
            opt_adapt = torch.optim.AdamW(
                [{"params": mparams, "lr": cfg.lr_uv}],
                weight_decay=cfg.weight_decay,
                fused=fused_ok,
            )
            opt_ctrl = torch.optim.AdamW(
                [{"params": cparams, "lr": cfg.lr_ctrl}],
                weight_decay=cfg.weight_decay_ctrl,
                fused=fused_ok,
            )

            total_steps = cfg.epochs * steps_per_epoch
            total_opt_steps = math.ceil(total_steps / max(1, cfg.grad_accum))
            
            warmup_adapt = max(10, int(total_opt_steps * getattr(cfg, "warmup_frac_adapt", 0.05)))
            warmup_ctrl  = max(10, int(total_opt_steps * getattr(cfg, "warmup_frac_ctrl", 0.12)))

            sched_adapt = get_cosine_schedule_with_warmup(
                opt_adapt, num_warmup_steps=warmup_adapt, num_training_steps=total_opt_steps
            )
            sched_ctrl = get_cosine_schedule_with_warmup(
                opt_ctrl, num_warmup_steps=warmup_ctrl, num_training_steps=total_opt_steps
            )
            # -----------------------------------------------------------
        
        pbar = tqdm(dl, total=steps_per_epoch, desc=f"Epoch {epoch+1}/{cfg.epochs}")
        running = 0.0
        for step, batch in enumerate(pbar, start=1):
            inputs = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v)
                    for k, v in batch.items() if k in ("input_ids","attention_mask","labels")}
            B = inputs["labels"].size(0)
            task_ids = batch["task_id"]
            questions = batch["questions"]
            scores = batch["scores"].to(dev, non_blocking=True)

            # Single-task path is typical here
            tids_unique = list(dict.fromkeys(task_ids))
            if len(tids_unique) == 1:
                z = emb.encode([questions[0]])
                alpha_1, _ = ctrl(z.to(dev, dtype=mdty))            # [1,K]
                alpha_full = alpha_1.expand(B, -1)                  # [B,K], requires_grad=True
            else:
                first_idx = {tid: i for i, tid in enumerate(task_ids)}
                uniq_qs = [questions[first_idx[t]] for t in tids_unique]
                z_u = emb.encode(uniq_qs)
                alpha_u, _ = ctrl(z_u.to(dev, dtype=mdty))          # [U,K]
                map_u = {t:i for i,t in enumerate(tids_unique)}
                alpha_full = alpha_u[[map_u[t] for t in task_ids]]  # [B,K]

            # Basis dropout
            if cfg.basis_dropout > 0.0 and model.training:
                mask = (torch.rand_like(alpha_full) > cfg.basis_dropout).float()
                keep1 = alpha_full.argmax(dim=-1, keepdim=True)
                mask.scatter_(1, keep1, 1.0)
                alpha_full = alpha_full * mask
                alpha_full = alpha_full / alpha_full.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            # ----------------------------------------

            # Adapters should see a detached snapshot
            alpha_det = alpha_full.detach()

            top_vals, top_idx = torch.topk(alpha_det, k=min(cfg.top_m, alpha_det.size(-1)), dim=-1)
            for _, mbl in adapted:
                mbl.set_alpha((alpha_det, top_idx, top_vals))

            # --- Schedules each step ----------------------------------
            train_frac = min(1.0, (update_step + 1) / total_opt_steps)
            ctrl.temperature = temp_schedule(train_frac)
            lam_ent_dyn = entropy_schedule(train_frac)
            warm = 1.0 - min(train_frac / 0.2, 1.0)
            # -----------------------------------------------------------

            # --- Model forward ---
            with amp_ctx:
                outp = model(**inputs)
                logits_full = outp.logits
                labels = inputs["labels"]

                # Shift for causal LM consistency (HF shifts internally when it computes outp.loss)
                logits = logits_full[:, :-1, :].contiguous()
                labels_shift = labels[:, 1:].contiguous()

                # Per-example sequence log-prob:  log P(y|x) = sum_t log p(y_t | x,y_<t), masking -100
                seq_logp = token_logp_from_logits(logits, labels_shift, ignore_index=-100)      # [B]
                tok_counts = (labels_shift != -100).sum(dim=1).clamp(min=1)                     # [B], for optional length norm

            # --- Multi-reference CE over positives (per task):
            # Group by task id
            by_tid = {}
            for i, tid in enumerate(task_ids):
                by_tid.setdefault(tid, []).append(i)

            mr_terms = []
            pos_mask_cpu = (scores >= 0.5).cpu().tolist()
            # Use length-normalized scores to avoid bias toward short references.
            pos_score_vec = seq_logp / tok_counts
            for tid, idxs in by_tid.items():
                pos = [i for i in idxs if pos_mask_cpu[i]]
                if pos:
                    # (1) Length-normalized scores to avoid bias toward short references
                    mr_terms.append(-torch.logsumexp(pos_score_vec[pos].float(), dim=0))

            loss_ce = (
                cfg.lambda_ce * torch.stack(mr_terms).mean()
                if mr_terms else torch.zeros((), device=seq_logp.device, dtype=seq_logp.dtype)
            )

            # GroupNCE trains the adapter
            lengths = tok_counts.to(dtype=seq_logp.dtype, device=seq_logp.device)
            seq_logp = (seq_logp / lengths).float()
            loss_nce = cfg.lambda_nce * groupnce_loss(seq_logp, by_tid, pos_mask_cpu, temperature=cfg.nce_temperature)

            # logT from the controller (either re-compute or cache)
            logT = ctrl._last_logT  # shape [B,1]

            # Encourage deviations Δt(x) to stay small (zero-mean)
            logT_mean = logT.mean()
            loss_temp_var = ((logT - logT_mean) ** 2).mean()

            # Optionally keep global t0 near 0 (i.e., T ≈ 1 on average)
            loss_temp_center = (ctrl.logT0 ** 2)  # center at logT0 = 0 => T0 ≈ 1

            # --- LOBO: get top-m from alpha_full (grad path for controller):
            # For counterfactual forwards we pass detached copies to adapters
            loss_lobo = torch.zeros((), device=dev)
            loss_entropy = torch.zeros((), device=dev)
            loss_balance = torch.zeros((), device=dev)
            do_lobo = (cfg.lobo_every >= 1) and ((global_step + 1) % cfg.lobo_every == 0)
            if do_lobo:
                keep = torch.arange(B, device=dev)
                if cfg.lobo_subset < 1.0:
                    keep = torch.randperm(B, device=dev)[:max(1, int(B * cfg.lobo_subset))]

                # Slice everything we’ll feed to LOBO to the kept subset
                alpha_keep   = alpha_full[keep]             # [B_keep, K]
                # top_idx_keep = top_idx[keep]                # [B_keep, m]
                K_all = alpha_keep.size(-1)
                top_idx_keep = torch.arange(K_all, device=alpha_keep.device).unsqueeze(0).expand(alpha_keep.size(0), -1)  # [B_keep, K]
                scores_keep  = scores[keep]                 # [B_keep]
                main_keep    = seq_logp[keep]               # [B_keep]

                seq_minus_keep = []
                with torch.no_grad(), temporarily_eval(model), amp_ctx:
                    inputs_keep = {k: v[keep] if torch.is_tensor(v) else v for k, v in inputs.items()}
                    rows = torch.arange(alpha_keep.size(0), device=alpha_keep.device)
                    for j in range(top_idx_keep.size(1)):
                        alpha_minus_keep = alpha_keep.detach().clone()
                        alpha_minus_keep[rows, top_idx_keep[:, j]] = 0.0
                        alpha_minus_keep = alpha_minus_keep / alpha_minus_keep.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                        top_vals_m, top_idx_m = torch.topk(alpha_minus_keep, k=min(cfg.top_m, K_all), dim=-1)
                        for _, m in adapted:
                            m.set_alpha((alpha_minus_keep, top_idx_m, top_vals_m))
                        
                        out_cf = model(**inputs_keep, use_cache=False)
                        logits_cf = out_cf.logits[:, :-1, :].contiguous()
                        labels_cf = inputs_keep["labels"][:, 1:].contiguous()
                        seq_minus = token_logp_from_logits(logits_cf, labels_cf, ignore_index=-100)     # [B_keep]
                        lengths_keep = (labels_cf != -100).sum(dim=1).clamp_min(1)
                        seq_minus_keep.append(seq_minus / lengths_keep)

                # Now compute LOBO on the aligned slices
                loss_lobo = cfg.lambda_lobo * lobo_loss(
                    alpha_keep, top_idx_keep,
                    main_keep, seq_minus_keep,
                    scores_keep,
                    dead_margin=cfg.dead_margin,
                    dead_weight=cfg.lambda_dead
                )

                # Restore adapters to the original alpha before the next step
                for _, mbl in adapted:
                    mbl.set_alpha((alpha_det, top_idx, top_vals))
            
            # --- Controller losses --------------------------------
            loss_ctrl = 0.0
            if True:
                # regularization on routing and bases
                ent = -(alpha_full.clamp_min(1e-12) * torch.log(alpha_full.clamp_min(1e-12))).sum(dim=-1).mean()
                loss_entropy = -lam_ent_dyn * ent

                # --- Diversity: batch utilization balance (global coverage) ---
                lambda_balance = getattr(cfg, "lambda_balance", 1e-3)        # try 1e-3
                K = alpha_full.size(-1)

                # Batch-mean routing (probabilities) and uniform target
                p_mean = alpha_full.mean(dim=0)                               # [K], sums to 1
                u = torch.full_like(p_mean, 1.0 / K)

                # JS(mean || uniform) = 0.5 * KL(p_mean || m) + 0.5 * KL(u || m), m = 0.5*(p_mean + u)
                eps = 1e-12
                m = 0.5 * (p_mean + u)

                log_p = p_mean.clamp_min(eps).log()
                log_u = u.log()                    # = -log(K), constant
                log_m = m.clamp_min(eps).log()

                kl_p_m = (p_mean * (log_p - log_m)).sum()
                kl_u_m = (u * (log_u - log_m)).sum()
                loss_balance = lambda_balance * 0.5 * (kl_p_m + kl_u_m)
                # -----------------------------------------------------------------
                loss_ctrl = loss_lobo + loss_entropy + warm * loss_balance + 1e-3 * loss_temp_var + 1e-3 * loss_temp_center

            if adapted and cfg.lambda_ortho > 0:
                loss_ortho = cfg.lambda_ortho * orthogonality_loss_bases(adapted)
            else:
                loss_ortho = torch.zeros((), device=dev)

            loss_adapt = loss_ce + loss_nce + loss_ortho
            loss = loss_adapt + loss_ctrl
            (loss / cfg.grad_accum).backward()

            if (step % cfg.grad_accum) == 0:
                # Clip and step adapters every time
                torch.nn.utils.clip_grad_norm_(mparams, cfg.clip_norm)
                opt_adapt.step(); opt_adapt.zero_grad(set_to_none=True); sched_adapt.step()

                # Clip and step controller only when we created signal for it
                if True:
                    torch.nn.utils.clip_grad_norm_(cparams, getattr(cfg, "clip_norm_ctrl", 0.5))
                    opt_ctrl.step(); opt_ctrl.zero_grad(set_to_none=True); sched_ctrl.step()
                update_step += 1

            running += float(loss.item()); global_step += 1
            pbar.set_postfix({
                "loss": f"{running/max(1,step):.3f}",
                "ce": f"{loss_ce.item():.3f}",
                "nce": f"{loss_nce.item():.3f}",
                "lobo": f"{loss_lobo.item():.3f}",
                "ent": f"{loss_entropy.item():.3f}",
                "ortho": f"{loss_ortho.item():.3f}",
                "T": f"{ctrl.temperature:.2f}",
                "λ_ent": f"{lam_ent_dyn:.1e}",
                "lrA": f"{sched_adapt.get_last_lr()[0]:.2e}",
                "lrC": f"{sched_ctrl.get_last_lr()[0]:.2e}",
                "Mem(GB)": f"{torch.cuda.memory_allocated()/1e9:.2f}" if device=="cuda" else "0"
            })

        # Save epoch checkpoint
        if epoch > 0 and (epoch % 5) == 0:
            to_save = {
                "config": {
                    "model_name": cfg.model_name, "K": cfg.K,
                    "rank": cfg.rank, "top_m": cfg.top_m,
                    "target_modules": cfg.target_modules
                },
                "adapters": extract_mblora_state(model),
                "controller": ctrl.state_dict()
            }
            torch.save(to_save, out / f"mblora_epoch_{epoch}.pt")

            # NEW: log temperature info for this checkpoint
            temp_info = {
                "epoch": epoch,
                "global_step": global_step,
                "update_step": update_step,
                "temperature": float(getattr(ctrl, "temperature", 0.0)),
            }
            # if you later add learned log-temperature, you can also log its stats:
            if hasattr(ctrl, "logT0"):
                temp_info["logT0"] = float(ctrl.logT0.detach().cpu())
            if hasattr(ctrl, "_last_logT"):
                logT = ctrl._last_logT
                temp_info["logT_mean"] = float(logT.mean().item())
                temp_info["logT_std"] = float(logT.std().item())

            with temp_log_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(temp_info) + "\n")

    # Final save
    to_save = {
        "config": {
            "model_name": cfg.model_name, "K": cfg.K,
            "rank": cfg.rank, "top_m": cfg.top_m,
            "target_modules": cfg.target_modules
        },
        "adapters": extract_mblora_state(model),
        "controller": ctrl.state_dict()
    }
    torch.save(to_save, out / f"mblora_final.pt")

    # NEW: final temperature log entry
    temp_info = {
        "epoch": cfg.epochs,
        "global_step": global_step,
        "update_step": update_step,
        "temperature": float(getattr(ctrl, "temperature", 0.0)),
    }
    if hasattr(ctrl, "logT0"):
        temp_info["logT0"] = float(ctrl.logT0.detach().cpu())
    if hasattr(ctrl, "_last_logT"):
        logT = ctrl._last_logT
        temp_info["logT_mean"] = float(logT.mean().item())
        temp_info["logT_std"] = float(logT.std().item())
    with temp_log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(temp_info) + "\n")

