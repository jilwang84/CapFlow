
import json, random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Iterator, List, Dict, Tuple
from collections import defaultdict
import torch
from torch.utils.data import Dataset, Sampler

from .prompts.generation_prompt import GENERATION_USER_TEMPLATE, GENERATION_SYSTEM_PROMPT_CODE, GENERATION_SYSTEM_PROMPT_MATH, GENERATION_SYSTEM_PROMPT_QA, TARGET_TEMPLATE, load_operators_description


@dataclass
class CorpusItem:
    task_id: str
    task_question: str
    task_domain: str
    graph: str
    prompt: str
    score: float

def load_corpus(data_dir: str, datasets_csv: str = "") -> List[CorpusItem]:
    p = Path(data_dir)
    if not p.exists():
        raise FileNotFoundError(f"{data_dir} not found")
    
    names = [n.strip() for n in datasets_csv.split(",") if n.strip()] if datasets_csv else None
    items: List[CorpusItem] = []
    for f in sorted(p.glob("*.jsonl")):
        if names and f.stem not in names:
            continue

        with f.open("r", encoding="utf-8") as fin:
            for line in fin:
                rec = json.loads(line)
                items.append(CorpusItem(
                    task_id=str(rec["task_id"]),
                    task_question=rec["task_question"],
                    task_domain=rec["task_domain"],
                    graph=rec["workflow"]["graph"],
                    prompt=rec["workflow"]["prompt"],
                    score=float(rec.get("score", 0.0))
                ))
    
    if not items:
        raise RuntimeError(f"No items in {data_dir} (datasets={datasets_csv})")
    return items

class ExperimentConfig:
    def __init__(self, dataset: str, question_type: str, operators: List[str]):
        self.dataset = dataset
        self.question_type = question_type
        self.operators = operators

EXPERIMENT_CONFIGS: Dict[str, ExperimentConfig] = {
    "DROP": ExperimentConfig(
        dataset="DROP",
        question_type="qa",
        operators=["Custom", "AnswerGenerate", "Review", "ScEnsemble"],
    ),
    "HotpotQA": ExperimentConfig(
        dataset="HotpotQA",
        question_type="qa",
        operators=["Custom", "AnswerGenerate", "Review", "ScEnsemble"],
    ),
    "MATH": ExperimentConfig(
        dataset="MATH",
        question_type="math",
        operators=["Custom", "ScEnsemble", "Review", "Programmer"],
    ),
    "GSM8K": ExperimentConfig(
        dataset="GSM8K",
        question_type="math",
        operators=["Custom", "ScEnsemble", "Review", "Programmer"],
    ),
    "MBPP": ExperimentConfig(
        dataset="MBPP",
        question_type="code",
        operators=["Custom", "CustomCodeGenerate", "ScEnsemble", "Review", "Test"],
    ),
    "HumanEval": ExperimentConfig(
        dataset="HumanEval",
        question_type="code",
        operators=["Custom", "CustomCodeGenerate", "ScEnsemble", "Review", "Test"],
    )
}

def render_training_example(tokenizer, dataset: str, question: str, graph: str, prompt_py: str) -> Tuple[str, str]:
    """
    (1) Build a target workflow via fenced Python code blocks.
    (5) Build the prompt via Llama's chat template.
    """
    data_cfg = EXPERIMENT_CONFIGS.get(dataset)
    if data_cfg is None:
        raise KeyError(f"Unknown dataset '{dataset}'. Known: {list(EXPERIMENT_CONFIGS)}")
    operator_description = load_operators_description(dataset, data_cfg.operators)
    question_type = data_cfg.question_type

    if question_type == "code":
        system_content = GENERATION_SYSTEM_PROMPT_CODE.format(
            dataset=dataset
        )
    elif question_type == "math":
        system_content = GENERATION_SYSTEM_PROMPT_MATH.format(
            dataset=dataset
        )
    elif question_type == "qa":
        system_content = GENERATION_SYSTEM_PROMPT_QA.format(
            dataset=dataset
        )
    elif question_type == "science":
        system_content = GENERATION_SYSTEM_PROMPT_MATH.format(
            dataset=dataset
        )
    else:
        raise ValueError(f"Unknown question type '{question_type}'")

    user_content = GENERATION_USER_TEMPLATE.format(
        operator_description=operator_description,
        dataset=dataset,
        question=question,
        type=question_type
    )

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]
    instr = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    tgt = TARGET_TEMPLATE.format(
        graph=graph.strip(),
        prompt=prompt_py.strip()
    )
    return instr, tgt

class CodePairs(Dataset):
    def __init__(self, items: List[CorpusItem], tokenizer, max_len_prompt: int, max_len_target: int):
        self.items = items
        self.tok = tokenizer
        self.maxp = max_len_prompt
        self.maxt = max_len_target

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]

        # Pass tokenizer into render_training_example for chat formatting
        instr, tgt = render_training_example(self.tok, it.task_domain, it.task_question, it.graph, it.prompt)

        # Encode prompt without sample-level padding
        enc = self.tok(instr, return_tensors="pt", truncation=True, max_length=self.maxp, add_special_tokens=True)

        # Encode target without sample-level padding
        dec = self.tok(tgt, return_tensors="pt", truncation=True, max_length=self.maxt, add_special_tokens=False)
        dec_ids = dec["input_ids"][0]

        # Safely ensure EOS
        eos_id = self.tok.eos_token_id
        if eos_id is not None:
            if dec_ids.size(0) < self.maxt:
                if dec_ids[-1].item() != eos_id:
                    dec_ids = torch.cat([dec_ids, torch.tensor([eos_id], dtype=dec_ids.dtype)])
            else:
                if dec_ids[-1].item() != eos_id:
                    dec_ids = dec_ids.clone()
                    dec_ids[-1] = eos_id
        
        # Concatenate prompt + target (no padding yet)
        input_ids = torch.cat([enc["input_ids"][0], dec_ids], dim=0)

        # 1s over actual tokens; collate() will pad the batch and set masks properly
        attention_mask = torch.ones_like(input_ids)

        labels = input_ids.clone()
        labels[: enc["input_ids"].size(1)] = -100       # Mask prompt

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "task_id": it.task_id,
            "question": it.task_question,
            "score": torch.tensor(it.score, dtype=torch.float32),
        }

def collate(batch, pad_id):
    B = len(batch)
    maxL = max(x["input_ids"].size(0) for x in batch)
    in_ids = torch.full((B, maxL), pad_id, dtype=torch.long)    # [B, maxL], prefilled with PAD
    attn = torch.zeros((B, maxL), dtype=torch.long)             # [B, maxL], prefilled with 0
    labels = torch.full((B, maxL), -100, dtype=torch.long)      # [B, maxL], prefilled with -100

    task_ids, qs, scores = [], [], []
    for i, x in enumerate(batch):
        L = x["input_ids"].size(0)
        in_ids[i, :L] = x["input_ids"]                          # Right padding
        attn[i, :L] = x["attention_mask"]                       # Ones for real tokens, zeros on the right
        labels[i, :L] = x["labels"]                             # Keeps -100 on PAD region
        task_ids.append(x["task_id"]); qs.append(x["question"]); scores.append(x["score"])
    scores = torch.stack(scores, dim=0)

    return {"input_ids": in_ids, "attention_mask": attn, "labels": labels,
            "task_id": task_ids, "questions": qs, "scores": scores}


class TaskBatchSampler(Sampler[List[int]]):
    """
    Yields index lists (one task per batch) for a single epoch.
    Adaptive split guided by batch_size and target_pos_frac.
    Sampling is WITHOUT replacement within the epoch.
    Call set_epoch(epoch) before each epoch to reshuffle.
    """
    def __init__(
        self,
        items: List[CorpusItem],
        batch_size: int,
        target_pos_frac: float = 0.25,
        pos_min: int = 1,
        neg_min: int = 1,
        pos_cap: Optional[int] = None,
        neg_cap: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.items = items
        self.batch_size = batch_size
        self.target_pos_frac = target_pos_frac
        self.pos_min = pos_min
        self.neg_min = neg_min
        self.pos_cap = pos_cap
        self.neg_cap = neg_cap
        self.shuffle = shuffle
        self.base_seed = seed
        self._batches: List[List[int]] = []
        self.set_epoch(0)  # build first epoch

    def set_epoch(self, epoch: int):
        """
        Build single-task batches for one epoch, sampling WITHOUT replacement.
        Each batch pulls up to `batch_size` samples from a single task, with an
        adaptive pos/neg split guided by `target_pos_frac`, while guaranteeing at
        least {pos_min, neg_min} when available.
        """
        # Target split
        t_pos = max(self.pos_min, int(self.target_pos_frac * self.batch_size))
        t_neg = max(self.neg_min, self.batch_size - t_pos)
        if self.pos_cap is not None: t_pos = min(t_pos, self.pos_cap)
        if self.neg_cap is not None: t_neg = min(t_neg, self.neg_cap)
        if t_pos + t_neg != self.batch_size:
            raise ValueError(f"TaskBatchSampler: Target split {t_pos} positive + {t_neg} negative != batch_size {self.batch_size}")

        # Bucket indices by task & polarity
        pos_by_tid: Dict[str, List[int]] = defaultdict(list)
        neg_by_tid: Dict[str, List[int]] = defaultdict(list)
        for idx, it in enumerate(self.items):
            (pos_by_tid if it.score >= 0.5 else neg_by_tid)[it.task_id].append(idx)

        tids = list({it.task_id for it in self.items})
        rng = random.Random(self.base_seed + epoch)
        if self.shuffle:
            rng.shuffle(tids)
        
            # Shuffle within task
            for t in tids:
                rng.shuffle(pos_by_tid[t])
                rng.shuffle(neg_by_tid[t])

        batches: List[List[int]] = []
        # Build batches one task at a time, without replacement
        for tid in tids:
            p = pos_by_tid[tid]
            n = neg_by_tid[tid]
            if len(p) < self.pos_min or len(n) < self.neg_min:
                continue

            # Keep slicing batches until one pool is too small
            while len(p) >= self.pos_min and len(n) >= self.neg_min:
                pp = min(t_pos, len(p))
                nn = min(t_neg, len(n))
                if pp < self.pos_min or nn < self.neg_min:
                    break

                take_p = [p.pop() for _ in range(pp)]
                take_n = [n.pop() for _ in range(nn)]
                batch = take_p + take_n
                if self.shuffle:
                    rng.shuffle(batch)
                batches.append(batch)
        
        self._batches = batches

    def __iter__(self) -> Iterator[List[int]]:
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)

