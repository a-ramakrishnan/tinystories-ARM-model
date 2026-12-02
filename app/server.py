# Local web front end for training the model step by step.
# Run from the project folder:  python3 app/server.py   (then open http://127.0.0.1:8000)
#
# The server wraps the same modules full-model.py uses. Long-running work (downloading,
# tokenizing, training) runs in a background thread; the page polls /api/status for progress.
# Generation streams tokens to the page as newline-delimited JSON.

import argparse
import json
import math
import os
import platform
import random
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from dataclasses import asdict
from typing import List, Optional

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

import torch  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from catalog import DATASET_CATALOG  # noqa: E402
from data import (DEFAULT_CONFIG, DEFAULT_DATASET, BatchLoader, SubsetNeeded, dataset_paths, dataset_slug, get_dataset,  # noqa: E402
                  inspect_source, mix_paths, resolve_source, token_count)
from inference import (attention_maps, beam_search, benchmark_generation, contrastive_search,  # noqa: E402
                       device_memory, generate_batch, generate_stream, kv_bytes_per_token, load_model,
                       load_model_config, next_token_probs, sampling_distribution, save_model_config)
from model import GPT, GPTConfig, param_breakdown  # noqa: E402
from explain import explain_forward  # noqa: E402
import evaluate  # noqa: E402
import benchmarks  # noqa: E402
import textgen  # noqa: E402
from diffusion_models import model as diffusion_model  # noqa: E402
from diffusion_models.sample import diffusion_generate  # noqa: E402
from infra import remote  # noqa: E402
from sft import format_prompt  # noqa: E402
from diffusion_models.tokens import MASK_ID as DIFFUSION_MASK_ID  # noqa: E402
import registry  # noqa: E402
from pretrain import pretrain, read_state_meta  # noqa: E402
from tokenization import bin_files_exist, get_tokenizer, tokenize_and_save  # noqa: E402
from train_config import TrainConfig, setup_device  # noqa: E402

DATA_ROOT = os.path.join(PROJECT_DIR, "data")
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
BYTES_PER_PARAM_TRAINING = 16  # float32 weights + gradients + AdamW's two moment buffers


def chip_name():
    if sys.platform == "darwin":
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def system_memory():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.dev = setup_device()
        self.enc = get_tokenizer()
        self.chip = chip_name()
        self.memory = system_memory()
        self.datasets = {}             # root path -> {name, config_name, text_column, paths, ds, was_local}
        self.mix_mode = "size"         # how batches are drawn from several datasets: "size" or "equal"
        self.batch = {"block_size": 256, "batch_size": 32, "seed": 42}
        self.model_config = None
        self.model = None
        self.job = {"kind": None, "status": "idle", "message": "", "progress": None, "error": None}
        self.train = None              # live training progress
        self.lab = None                # live progress of a Lab training run
        self.stop_requested = False
        self.inference_cache = None    # (checkpoint path, mtime, model, config)
        self.active_model = registry.load_active()  # saved model (models/) to use instead of the datasets' model


S = State()
app = FastAPI(title="Tokens to Text")


# ---------- helpers ----------

def start_job(kind, fn):
    with S.lock:
        if S.job["status"] == "running":
            raise HTTPException(409, f"Please wait: {S.job['kind']} is still running.")
        S.job = {"kind": kind, "status": "running", "message": "Starting…", "progress": None,
                 "error": None, "started": time.time()}

    def run():
        try:
            fn()
            if S.job["status"] == "running":
                S.job.update(status="done", progress=1.0)
        except Exception as e:  # surface any failure to the page
            traceback.print_exc()
            S.job.update(status="error", error=str(e), message=str(e))

    threading.Thread(target=run, daemon=True).start()
    return {"ok": True}


def training_running():
    return S.job["kind"] == "train" and S.job["status"] == "running"


def require_idle(action):
    if S.job["status"] == "running":
        raise HTTPException(409, f"Can't {action} while {S.job['kind']} is running.")


def selected():
    return list(S.datasets.values())


def require_datasets():
    if not S.datasets:
        raise HTTPException(400, "Add at least one dataset first (step 1).")
    return selected()


def require_tokenized():
    ds = require_datasets()
    missing = [d["name"] for d in ds if not bin_files_exist(d["paths"].root)]
    if missing:
        raise HTTPException(400, f"Tokenize first (step 2): {', '.join(missing)}")
    return ds


def selection_paths():
    return mix_paths([d["paths"].root for d in selected()], DATA_ROOT) if S.datasets else None


def selection_loader(block_size, batch_size, device):
    return BatchLoader([d["paths"].root for d in selected()], block_size, batch_size, device, mix=S.mix_mode)


def tokens_of(ids):
    return [{"id": int(i), "text": S.enc.decode([int(i)])} for i in ids]


def checkpoint_info(paths):
    if paths is None or not (os.path.exists(paths.checkpoint) and os.path.exists(paths.model_config)):
        return None
    try:
        cfg, info = load_model_config(paths.model_config)
    except Exception:
        return None
    return {"model": asdict(cfg), "params": param_breakdown(cfg), "steps": info.get("steps"),
            "updates": info.get("updates"), "best_val": info.get("best_val"), "trained_at": info.get("trained_at"),
            "stopped_early": info.get("stopped_early", False), "datasets": info.get("datasets")}


def read_runs(paths, n=10):
    f = os.path.join(paths.root, "runs.jsonl") if paths else None
    if not f or not os.path.exists(f):
        return []
    with open(f) as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return rows[-n:][::-1]


def dataset_info(d):
    p = d["paths"]
    tokenized = bin_files_exist(p.root)
    return {
        "key": p.root, "name": d["name"], "config_name": d["config_name"], "text_column": d["text_column"],
        "path": os.path.relpath(p.root, PROJECT_DIR), "was_local": d["was_local"],
        "splits": {k: len(v) for k, v in d["ds"].items()}, "tokenized": tokenized,
        "tokens": {"train": token_count(p.train_bin), "validation": token_count(p.val_bin)} if tokenized else None,
    }


def _resume_info(paths):
    st = read_state_meta(paths.root) if paths else None
    if not st:
        return None
    return {k: st.get(k) for k in ("step", "max_iters", "best_val", "last_val", "lr", "eval_interval")} | \
        {"model": st.get("model_config"), "batch_size": st["train_config"]["batch_size"]}


def selection_info():
    if not S.datasets:
        return None
    infos = [dataset_info(d) for d in selected()]
    paths = selection_paths()
    tokenized = all(i["tokenized"] for i in infos)
    shares = None
    if tokenized:
        sizes = [i["tokens"]["train"] for i in infos]
        w = [1.0] * len(sizes) if S.mix_mode == "equal" else [float(s) for s in sizes]
        shares = [x / sum(w) for x in w]
    return {
        "count": len(infos), "path": os.path.relpath(paths.root, PROJECT_DIR), "mix_mode": S.mix_mode,
        "tokenized": tokenized, "shares": shares,
        "tokens": {k: sum(i["tokens"][k] for i in infos) for k in ("train", "validation")} if tokenized else None,
        "checkpoint": checkpoint_info(paths), "runs": read_runs(paths),
        "resume": _resume_info(paths),
    }


def _load_cached(weights, config_path):
    remote.fetch(weights)                    # weights kept on Hugging Face come down on first use
    mtime = os.path.getmtime(weights)
    if not (S.inference_cache and S.inference_cache[0] == weights and S.inference_cache[1] == mtime):
        S.inference_cache = None  # free the old model before loading the next one
        config, _ = load_model_config(config_path)
        S.inference_cache = (weights, mtime, load_model(config, weights, S.dev.device), config)
    return S.inference_cache[2]


def set_active(model_id):
    """Choose the saved model Generate uses (None: the datasets' own model), and remember it across restarts."""
    S.active_model = model_id
    registry.save_active(model_id)


def active_library_model():
    """The saved model chosen in the Models step, if it still exists."""
    if S.active_model:
        try:
            return registry.get_model(S.active_model)
        except (KeyError, ValueError):
            set_active(None)
    return None


def active_info():
    """The model Generate and Inside the transformer use: a saved model, or the datasets' own model."""
    meta = active_library_model()
    if meta:
        cfg = GPTConfig(**meta["model"])
        return {"source": "library", "id": meta["id"], "name": meta["name"], "model": meta["model"],
                "params": param_breakdown(cfg), "steps": meta.get("steps"), "updates": meta.get("updates"),
                "best_val": meta.get("best_val"), "trained_at": meta.get("trained_at"), "stopped_early": False,
                "datasets": meta.get("datasets"), "chip": meta.get("chip"), "platform": meta.get("platform"),
                "chat": bool(meta.get("chat")), "base_model": meta.get("base_model")}
    ck = checkpoint_info(selection_paths())
    return {"source": "datasets", **ck} if ck else None


def require_model():
    """Generation needs either a chosen saved model or datasets with a trained model."""
    if not active_library_model():
        require_datasets()


def inference_model(allow_untrained=False):
    """The model to run (cached): the chosen saved model, else the current datasets' trained model, else
    the built untrained model if allowed."""
    meta = active_library_model()
    if meta:
        return _load_cached(*registry.paths_of(meta["id"])), "trained"
    paths = selection_paths()
    if checkpoint_info(paths) is not None:
        return _load_cached(paths.checkpoint, paths.model_config), "trained"
    if allow_untrained and S.model is not None:
        return S.model, "untrained"
    raise HTTPException(400, "No trained model for these datasets yet. Train one in the Train step.")


# ---------- request bodies ----------

class DatasetReq(BaseModel):
    name: str = DEFAULT_DATASET
    config_name: Optional[str] = DEFAULT_CONFIG
    text_column: str = "text"


class KeyReq(BaseModel):
    key: str


class MixReq(BaseModel):
    mode: str = "size"


class TextReq(BaseModel):
    text: str


class TextsReq(BaseModel):
    texts: List[str]


class BatchReq(BaseModel):
    block_size: int = 256
    batch_size: int = 32
    seed: int = 42


class ModelReq(BaseModel):
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    pos_encoding: str = "learned"   # "learned" or "rope"
    norm: str = "layernorm"         # "layernorm" or "rmsnorm"
    mlp: str = "gelu"               # "gelu" or "swiglu"
    bias: bool = True               # bias terms in linear layers and LayerNorms
    qk_norm: bool = False           # normalize queries and keys per head before attention
    n_kv_head: int = 0              # key/value heads (grouped-query attention); 0 = one per query head
    block_repeat: int = 1           # layer sharing: apply each block this many times
    mtp_heads: int = 1              # multi-token prediction: heads predicting 1…n tokens ahead (training only)
    n_experts: int = 1              # mixture of experts: feed-forward experts per block (1 = dense)
    moe_top_k: int = 1              # experts per token
    rope_theta: float = 10000.0     # RoPE: base of the rotation frequencies
    moe_aux_weight: float = 0.01    # mixture of experts: weight of the load-balancing loss


class TrainReq(BaseModel):
    max_iters: int = 2000
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 200
    eval_interval: int = 250
    eval_iters: int = 50
    gradient_accumulation_steps: int = 1


class InspectReq(BaseModel):
    prompt: str = "The little cat sat on the"
    layer: int = 0


class SamplingReq(BaseModel):
    temperature: float = 0.8          # 0 = greedy (always the most likely token)
    top_k: int = 0                    # 0 = off
    top_p: float = 0.9                # 1 = off   (defaults: the Balanced preset: T 0.8, top-p 0.9, DRY 0.8)
    min_p: float = 0.0                # 0 = off
    repetition_penalty: float = 1.0   # 1 = off
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    typical_p: float = 1.0            # 1 = off
    dry_multiplier: float = 0.8       # 0 = off; DRY: penalize continuing a sequence already in the text

    def clean(self):
        """(temperature, top_k, extras for generate_stream), each clamped to a sensible range."""
        t = 0.0 if self.temperature <= 0.001 else max(0.05, min(self.temperature, 3.0))
        extras = {"top_p": max(0.01, min(self.top_p, 1.0)), "min_p": max(0.0, min(self.min_p, 1.0)),
                  "repetition_penalty": max(1.0, min(self.repetition_penalty, 3.0)),
                  "frequency_penalty": max(0.0, min(self.frequency_penalty, 2.0)),
                  "presence_penalty": max(0.0, min(self.presence_penalty, 2.0)),
                  "typical_p": max(0.05, min(self.typical_p, 1.0)),
                  "dry_multiplier": max(0.0, min(self.dry_multiplier, 3.0))}
        return t, (self.top_k if self.top_k > 0 else None), extras


class GenerateReq(SamplingReq):
    prompt: str = "Once upon a time"
    max_new_tokens: int = 200
    use_kv_cache: bool = True
    chat: bool = False                # an instruction-tuned model: the prompt is a question, wrapped as "User: …\n\nAssistant:"


class DistributionReq(SamplingReq):
    prompt: str = "The water cycle is the process by which"
    n: int = 24


class CompareReq(BaseModel):
    prompt: str = "The water cycle is the process by which"
    max_new_tokens: int = 120
    seed: int = 1234
    settings: List[SamplingReq]


class DecodeReq(BaseModel):
    prompt: str = "The water cycle is the process by which"
    method: str = "contrastive"       # "contrastive", "beam" or "batch"
    max_new_tokens: int = 120
    k: int = 4                        # contrastive search: candidates per step
    alpha: float = 0.6                # contrastive search: weight of the "don't repeat yourself" term
    beams: int = 4                    # beam search
    no_repeat_ngram: int = 3          # beam search: never repeat an n-gram (0 = off)
    n: int = 8                        # samples at once
    temperature: float = 0.8
    top_k: int = 0
    top_p: float = 0.9
    seed: int = 1234


class BenchmarkReq(BaseModel):
    prompt: str = "The water cycle is the process by which"
    n_tokens: int = 100
    length: Optional[str] = None   # "fill": exactly fill the context window; "past": go 80 tokens beyond it


# ---------- status & datasets ----------

@app.get("/api/status")
def status():
    return {
        "device": S.dev.device, "dtype": S.dev.dtype, "chip": S.chip, "memory": S.memory,
        "torch": torch.__version__, "default_dataset": DEFAULT_DATASET, "default_config": DEFAULT_CONFIG,
        "datasets": [dataset_info(d) for d in selected()],
        "selection": selection_info(),
        "active": active_info(),
        "library_count": len(registry.list_models()),
        "batch": S.batch,
        "model": {"config": asdict(S.model_config), "params": sum(p.numel() for p in S.model.parameters()),
                  "breakdown": param_breakdown(S.model_config)} if S.model is not None else None,
        "job": S.job,
        "train": S.train,
        "lab": S.lab,
    }


@app.get("/api/catalog")
def catalog():
    """Public text datasets known to work, with whether each is already downloaded, tokenized, trained or selected."""
    out = []
    for item in DATASET_CATALOG:
        p = dataset_paths(item["dataset"], item["config"], DATA_ROOT)
        out.append({**item, "key": p.root, "downloaded": os.path.isdir(p.hf_dir), "tokenized": bin_files_exist(p.root),
                    "trained": checkpoint_info(p) is not None, "selected": p.root in S.datasets})
    return out


def _clean_request(req):
    name = req.name.strip()
    config_name = (req.config_name or "").strip() or None
    if not name:
        name, config_name = DEFAULT_DATASET, config_name or DEFAULT_CONFIG
    text_column = req.text_column.strip() or "text"
    try:
        src = resolve_source(name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if src["kind"] == "url" and src["builder"] == "text":
        text_column = "text"  # plain text files have a single 'text' column
    return name, config_name, text_column


@app.post("/api/dataset/check")
def check_dataset(req: DatasetReq):
    """Validate a dataset (name or link) without downloading it."""
    name, config_name, text_column = _clean_request(req)
    try:
        info = inspect_source(name, config_name, text_column)
    except SubsetNeeded as e:
        return {"ok": False, "error": str(e), "configs": e.configs}
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    p = dataset_paths(name, config_name, DATA_ROOT)
    return {"ok": True, **info, "downloaded": os.path.isdir(p.hf_dir), "selected": p.root in S.datasets,
            "path": os.path.relpath(p.root, PROJECT_DIR)}


@app.post("/api/dataset")
def add_dataset(req: DatasetReq):
    """Add a dataset to the training data (downloading it the first time)."""
    name, config_name, text_column = _clean_request(req)
    paths = dataset_paths(name, config_name, DATA_ROOT)

    def job():
        was_local = os.path.isdir(paths.hf_dir)
        S.job["message"] = "Loading the local copy…" if was_local else f"Downloading {name} (first time only)…"
        ds = get_dataset(paths.hf_dir, name, config_name=config_name, text_column=text_column)
        S.datasets[paths.root] = {"name": name, "config_name": config_name, "text_column": text_column,
                                  "paths": paths, "ds": ds, "was_local": was_local}
        S.train, S.inference_cache = None, None
        S.job["message"] = f"Added {name}."

    return start_job("dataset", job)


@app.post("/api/dataset/remove")
def remove_dataset(req: KeyReq):
    require_idle("change the datasets")
    S.datasets.pop(req.key, None)
    S.train, S.inference_cache = None, None
    return {"ok": True}


@app.post("/api/mix")
def set_mix(req: MixReq):
    require_idle("change the mix")
    if req.mode not in ("size", "equal"):
        raise HTTPException(400, "mode must be 'size' or 'equal'.")
    S.mix_mode = req.mode
    return {"ok": True}


@app.get("/api/dataset/sample")
def dataset_sample(key: str = "", split: str = "train", index: int = -1):
    ds = require_datasets()
    d = S.datasets.get(key) or ds[0]
    if split not in d["ds"]:
        raise HTTPException(400, f"Unknown split '{split}'.")
    total = len(d["ds"][split])
    if index < 0 or index >= total:
        index = random.randrange(total)
    return {"key": d["paths"].root, "split": split, "index": index, "total": total, "text": d["ds"][split][index]["text"]}


# ---------- tokenize ----------

@app.post("/api/tokenize/preview")
def tokenize_preview(req: TextReq):
    ids = S.enc.encode_ordinary(req.text[:5000])
    return {"chars": len(req.text), "tokens": tokens_of(ids)}


@app.post("/api/tokenize/many")
def tokenize_many(req: TextsReq):
    return [{"text": t, "tokens": tokens_of(S.enc.encode_ordinary(t[:500]))} for t in req.texts[:20]]


@app.post("/api/tokenize")
def tokenize_endpoint():
    todo = [d for d in require_datasets() if not bin_files_exist(d["paths"].root)]
    if not todo:
        raise HTTPException(400, "Everything is already tokenized.")

    def job():
        for n, d in enumerate(todo, 1):
            label = f"{d['name']} ({n} of {len(todo)})" if len(todo) > 1 else d["name"]
            S.job.update(message=f"Tokenizing {label}. This is the slow part…", progress=None)

            def progress(split, done, total):
                S.job.update(message=f"{label}: writing {split}.bin", progress=done / total)

            tokenize_and_save(d["ds"], d["paths"].root, num_proc=os.cpu_count() or 4, progress=progress)
        S.job["message"] = "Tokenized."

    return start_job("tokenize", job)


# ---------- batches ----------

@app.post("/api/batch")
def batch_endpoint(req: BatchReq):
    require_idle("sample a batch")
    ds = require_tokenized()
    if not (8 <= req.block_size <= 1024 and 1 <= req.batch_size <= 512):
        raise HTTPException(400, "block_size must be 8–1024 and batch_size 1–512.")
    for d in ds:
        for f in (d["paths"].train_bin, d["paths"].val_bin):
            if token_count(f) <= req.block_size + 1:
                raise HTTPException(400, f"{d['name']}: {os.path.basename(f)} has only {token_count(f):,} tokens, fewer "
                                         f"than one {req.block_size}-token window. Use a smaller context window.")
    if S.model_config is not None and S.model_config.block_size != req.block_size:
        S.model, S.model_config = None, None  # model was built for another context size
    S.batch = req.model_dump()
    torch.manual_seed(req.seed)
    loader = selection_loader(req.block_size, req.batch_size, "cpu")
    X, Y = loader.get_batch("train")
    names = [d["name"] for d in ds]
    counts = {}
    for s in loader.last_sources:
        counts[names[s]] = counts.get(names[s], 0) + 1
    n = min(24, req.block_size)
    return {"shape": list(X.shape), "input": tokens_of(X[0, :n].tolist()), "target": tokens_of(Y[0, :n].tolist()),
            "row0_source": names[loader.last_sources[0]], "composition": counts}


# ---------- model ----------

def config_from(req, block_size=None):
    """Check a model request and turn it into a GPTConfig (shared by the Model step and the Lab)."""
    if req.n_embd % req.n_head != 0:
        raise HTTPException(400, f"Embedding size ({req.n_embd}) must be divisible by the number of heads ({req.n_head}).")
    if not (1 <= req.n_layer <= 48 and 1 <= req.n_head <= 32 and 16 <= req.n_embd <= 2048 and 0 <= req.dropout < 1):
        raise HTTPException(400, "Model settings are out of range (layers 1–48, heads 1–32, embedding 16–2048).")
    if req.pos_encoding not in ("learned", "rope"):
        raise HTTPException(400, "Positions must be 'learned' or 'rope'.")
    if req.pos_encoding == "rope" and (req.n_embd // req.n_head) % 2:
        raise HTTPException(400, "RoPE needs an even head size (n_embd / n_head).")
    if req.norm not in ("layernorm", "rmsnorm"):
        raise HTTPException(400, "Normalization must be 'layernorm' or 'rmsnorm'.")
    if req.n_kv_head and (req.n_kv_head < 1 or req.n_head % req.n_kv_head):
        raise HTTPException(400, f"Key/value heads must divide the number of heads ({req.n_head}): "
                                 + ", ".join(str(k) for k in range(1, req.n_head + 1) if req.n_head % k == 0) + ".")
    if not (1 <= req.n_experts <= 16 and req.moe_top_k >= 1):
        raise HTTPException(400, "Use 1 to 16 experts, and at least 1 per token.")
    if not 1 <= req.mtp_heads <= 4:
        raise HTTPException(400, "Predict 1 to 4 tokens ahead.")
    if not 1 <= req.block_repeat <= 4:
        raise HTTPException(400, "Repeat each block 1 to 4 times.")
    if req.mlp not in ("gelu", "swiglu"):
        raise HTTPException(400, "Feed-forward must be 'gelu' or 'swiglu'.")
    if not 100 <= req.rope_theta <= 1e7:
        raise HTTPException(400, "RoPE's base θ should be between 100 and 10,000,000.")
    if not 0 <= req.moe_aux_weight <= 1:
        raise HTTPException(400, "The balancing loss weight should be between 0 and 1.")
    return GPTConfig(vocab_size=S.enc.n_vocab, block_size=block_size or S.batch["block_size"], n_layer=req.n_layer,
                       n_head=req.n_head, n_embd=req.n_embd, dropout=req.dropout, bias=req.bias, pos_encoding=req.pos_encoding,
                       norm=req.norm, mlp=req.mlp, qk_norm=req.qk_norm,
                       n_kv_head=0 if req.n_kv_head in (0, req.n_head) else req.n_kv_head,
                       block_repeat=req.block_repeat, mtp_heads=req.mtp_heads,
                       n_experts=req.n_experts, moe_top_k=min(req.moe_top_k, req.n_experts),
                       rope_theta=req.rope_theta, moe_aux_weight=req.moe_aux_weight)


@app.post("/api/model")
def model_endpoint(req: ModelReq):
    require_idle("build a model")
    config = config_from(req)
    breakdown = param_breakdown(config)
    need = breakdown["total"] * BYTES_PER_PARAM_TRAINING
    if S.memory and need > 0.6 * S.memory:
        raise HTTPException(400, f"Too big for this Mac: training {breakdown['total'] / 1e6:,.0f}M parameters needs about "
                                 f"{need / 1e9:.1f} GB for weights, gradients and optimizer state, but it has "
                                 f"{S.memory / 1e9:.0f} GB of memory. Use fewer layers or a smaller embedding size.")
    torch.manual_seed(S.batch["seed"])
    S.model, S.model_config, S.train = None, None, None
    model = GPT(config).to(S.dev.device)
    S.model, S.model_config = model, config

    result = {"params": sum(p.numel() for p in model.parameters()), "config": asdict(config), "breakdown": breakdown,
              "random_loss": math.log(S.enc.n_vocab), "initial_loss": None, "train_memory": need}
    model.eval()
    if S.datasets and all(bin_files_exist(d["paths"].root) for d in selected()):
        X, Y = selection_loader(config.block_size, S.batch["batch_size"], S.dev.device).get_batch("train")
        with torch.no_grad():
            _, loss = model(X, Y)
        result["initial_loss"] = loss.item()
    ids = S.enc.encode_ordinary("Once upon a time")
    out = model.generate(torch.tensor([ids], device=S.dev.device), 30)
    result["sample"] = S.enc.decode(out[0].tolist())
    model.train()
    return result


# ---------- inside the transformer ----------

@app.post("/api/inspect")
def inspect_endpoint(req: InspectReq):
    """Real attention weights (one layer, every head) and next-token probabilities for a short prompt."""
    if training_running():
        raise HTTPException(409, "Training is running. Try again when it finishes.")
    ids = S.enc.encode_ordinary(req.prompt)[:16]
    if not ids:
        raise HTTPException(400, "Type a prompt first.")
    model, source = inference_model(allow_untrained=True)
    was_training = model.training
    model.eval()
    try:
        layer = max(0, min(req.layer, model.config.n_layer - 1))
        att = attention_maps(model, ids, S.dev.device, layer=layer)
        top = next_token_probs(model, ids, S.dev.device, k=10)
    finally:
        if was_training:
            model.train()
    return {"tokens": tokens_of(ids), "source": source, "layer": layer, "n_layer": model.config.n_layer,
            "n_head": model.config.n_head, "attention": [[[round(v, 3) for v in row] for row in h] for h in att.tolist()],
            "next": [{"id": i, "text": S.enc.decode([i]), "prob": round(p, 4)} for i, p in top]}


class ExplainReq(BaseModel):
    prompt: str = "The little cat sat on the"
    layer: int = 0


@app.post("/api/explain")
def explain_endpoint(req: ExplainReq):
    """Everything the Explorer draws for a prompt (up to 16 tokens): embeddings, every layer's attention, one
    layer in detail (queries, keys, values, scores, feed-forward), the logit lens and the next-token logits."""
    if training_running():
        raise HTTPException(409, "Training is running. Try again when it finishes.")
    ids = S.enc.encode_ordinary(req.prompt)[:16]
    if not ids:
        raise HTTPException(400, "Type a prompt first.")
    model, source = inference_model(allow_untrained=True)
    was_training = model.training
    model.eval()
    try:
        passes = model.config.n_layer * max(1, model.config.block_repeat)
        out = explain_forward(model, ids, S.dev.device, layer=max(0, min(req.layer, passes - 1)))
    finally:
        if was_training:
            model.train()
    dec = lambda i: S.enc.decode([i])  # noqa: E731
    for rec in out["layers"]:
        for row in rec["lens"]:
            for c in row:
                c["text"] = dec(c["id"])
    for c in out["logits"]:
        c["text"] = dec(c["id"])
    for item in out["pos_logits"]:
        for c in item["top"]:
            c["text"] = dec(c["id"])
        if "next" in item:
            item["next"]["text"] = dec(item["next"]["id"])
    return {"tokens": tokens_of(ids), "source": source, **out}


# ---------- training ----------

@app.post("/api/train")
def train_endpoint(req: TrainReq):
    ds = require_tokenized()
    if S.model is None:
        raise HTTPException(400, "Build the model first (Model step).")
    if not (1 <= req.max_iters <= 1_000_000) or not (0 <= req.warmup_steps < req.max_iters):
        raise HTTPException(400, "Need max_iters ≥ 1 and warmup_steps below max_iters.")
    if req.eval_interval < 1 or req.eval_iters < 1 or req.gradient_accumulation_steps < 1:
        raise HTTPException(400, "eval_interval, eval_iters and gradient_accumulation_steps must be ≥ 1.")
    if not (0 < req.min_lr <= req.learning_rate):
        raise HTTPException(400, "min_lr must be positive and no higher than learning_rate.")

    paths = selection_paths()
    if checkpoint_info(paths) is not None:  # the run overwrites this checkpoint: keep a copy in the library first
        try:
            registry.add_model(paths.checkpoint, paths.model_config, source="trained")
        except Exception:
            traceback.print_exc()
    cfg = TrainConfig(batch_size=S.batch["batch_size"], seed=S.batch["seed"],
                      best_model_path=paths.checkpoint, **req.model_dump())
    return _run_training(ds, paths, S.model, S.model_config, cfg, resume=None)


def _run_training(ds, paths, model, config, cfg, resume=None):
    """Start the training job. resume: the saved state's summary (read_state_meta) to continue from, or None."""
    n_params = sum(p.numel() for p in model.parameters())
    tokens_per_step = cfg.batch_size * config.block_size
    names = [d["name"] for d in ds]

    def job():
        S.stop_requested = False
        os.makedirs(paths.root, exist_ok=True)
        if len(ds) > 1:
            with open(os.path.join(paths.root, "mix.json"), "w") as f:
                json.dump({"datasets": [{"name": d["name"], "config_name": d["config_name"], "path": d["paths"].root}
                                        for d in ds]}, f, indent=2)
        if not resume:
            for f in (paths.checkpoint, paths.model_config):  # replace any earlier model for these datasets
                if os.path.exists(f):
                    os.remove(f)
        S.inference_cache = None
        start = resume["step"] if resume else 0
        earlier = resume.get("val_losses") or [] if resume else []
        tr = S.train = {"max_iters": cfg.max_iters, "step": start, "lr": None, "points": [],
                        "evals": [{"step": (i + 1) * resume["eval_interval"], "train": round(t, 4), "val": round(v, 4)}
                                  for i, (t, v) in enumerate(zip(resume.get("train_losses") or [], earlier))] if resume else [],
                        "best_val": round(resume["best_val"], 4) if resume and resume.get("best_val") else None,
                        "resumed_from": start or None,
                        "started": time.time(), "it_per_sec": None, "config": asdict(cfg),
                        "params": n_params, "updates": 0, "total_updates": math.ceil(cfg.max_iters / cfg.gradient_accumulation_steps),
                        "tokens": 0, "tokens_per_step": tokens_per_step, "datasets": names}
        stride = max(1, cfg.max_iters // 1000)
        t0 = time.time()

        def callback(ev):
            if ev["type"] == "step":
                step = ev["step"]
                tr["step"], tr["lr"] = step, ev["lr"]
                tr["updates"] = step // cfg.gradient_accumulation_steps + (1 if step == cfg.max_iters and step % cfg.gradient_accumulation_steps else 0)
                tr["tokens"] = step * tokens_per_step
                if step == 1 or step % stride == 0:
                    tr["points"].append([step, round(ev["loss"], 4)])
                tr["it_per_sec"] = (step - start) / max(time.time() - t0, 1e-6)
                S.job.update(progress=step / cfg.max_iters, message=f"Step {step:,} of {cfg.max_iters:,}")
            else:
                tr["evals"].append({"step": ev["step"], "train": round(ev["train"], 4), "val": round(ev["val"], 4)})
                if tr["best_val"] is None or ev["val"] < tr["best_val"]:
                    tr["best_val"] = round(ev["val"], 4)
            return not S.stop_requested

        S.job["message"] = f"Resuming at step {start:,}…" if resume else "Training…"
        loader = selection_loader(config.block_size, cfg.batch_size, S.dev.device)
        pretrain(model, loader, cfg, S.dev, callback, resume=bool(resume), model_config=asdict(config))

        if not os.path.exists(paths.checkpoint):  # stopped (or finished) before the first evaluation
            torch.save(model.state_dict(), paths.checkpoint)
        seconds = round(time.time() - t0, 1)
        summary = {"datasets": names, "mix": S.mix_mode if len(ds) > 1 else None, "steps": tr["step"],
                   "updates": tr["updates"], "tokens": tr["tokens"], "params": n_params,
                   "param_updates": n_params * tr["updates"], "best_val": tr["best_val"], "seconds": seconds,
                   "trained_at": time.strftime("%Y-%m-%d %H:%M"), "stopped_early": S.stop_requested,
                   "device": S.dev.device, "chip": S.chip, **({"resumed_from": start} if resume else {})}
        if resume and not tr["evals"][len(earlier):]:  # no new evaluation: keep the earlier best for the summary
            summary["best_val"] = tr["best_val"]
        save_model_config(paths.model_config, config, {**summary, "train_config": asdict(cfg)})
        try:  # keep a copy in the model library, where later training can't overwrite it
            registry.add_model(paths.checkpoint, paths.model_config, source="trained")
        except Exception:
            traceback.print_exc()
        set_active(None)  # Generate switches to the model just trained
        with open(os.path.join(paths.root, "runs.jsonl"), "a") as f:
            f.write(json.dumps({**summary, "model": {k: getattr(config, k) for k in ("n_layer", "n_head", "n_embd", "block_size")},
                                "max_iters": cfg.max_iters}) + "\n")
        if S.stop_requested:
            S.job.update(status="stopped", message=f"Stopped at step {tr['step']:,}. Model saved.")
        else:
            S.job["message"] = "Training complete. Model saved."

    return start_job("train", job)


class ResumeReq(BaseModel):
    max_iters: Optional[int] = None   # total steps; more than the saved run's extends it


@app.post("/api/train/resume")
def train_resume(req: ResumeReq):
    """Continue the saved training run for the current datasets, from its last saved step."""
    ds = require_tokenized()
    paths = selection_paths()
    state = read_state_meta(paths.root)
    if state is None:
        raise HTTPException(400, "There's no saved training run to continue for this training data.")
    max_iters = req.max_iters or state["max_iters"]
    if max_iters <= state["step"]:
        raise HTTPException(400, f"The saved run is at step {state['step']:,}: ask for more steps than that.")
    if max_iters > 1_000_000:
        raise HTTPException(400, "That's too many steps.")
    if state.get("model_config"):
        config = GPTConfig(**state["model_config"])
    else:
        config, _ = load_model_config(paths.model_config)
    saved = {**state["train_config"], "betas": tuple(state["train_config"]["betas"])}
    cfg = TrainConfig(**{**saved, "best_model_path": paths.checkpoint, "max_iters": max_iters})
    if checkpoint_info(paths) is not None:  # keep the current best model in the library first
        try:
            registry.add_model(paths.checkpoint, paths.model_config, source="trained")
        except Exception:
            traceback.print_exc()
    model = GPT(config).to(S.dev.device)
    S.model, S.model_config = model, config
    return _run_training(ds, paths, model, config, cfg, resume=state)


@app.post("/api/train/stop")
def train_stop():
    if training_running() or (S.job["kind"] == "lab" and S.job["status"] == "running"):
        S.stop_requested = True
        S.job["message"] = "Stopping after this step…"
    return {"ok": True}


# ---------- generation ----------

def model_params(config):
    """Parameter count from the config (a quantized model keeps its integers as buffers, not parameters)."""
    from model import param_breakdown
    return param_breakdown(config)["total"]


@app.post("/api/generate/stream")
def generate_stream_endpoint(req: GenerateReq):
    """Stream generated tokens as newline-delimited JSON: a 'start' line, one 'token' line each, then 'done'."""
    require_model()
    if training_running():
        raise HTTPException(409, "Training is running. Wait for it to finish, or stop it.")
    model, _ = inference_model()
    prompt = req.prompt[:4000]
    if not prompt.strip():
        raise HTTPException(400, "Type a prompt first.")
    # a chat model answers a question in its training format; the leading <|endoftext|> is part of it
    ids = format_prompt([{"role": "user", "content": prompt}], S.enc) if req.chat else S.enc.encode_ordinary(prompt)
    block = model.config.block_size
    max_new = max(1, min(req.max_new_tokens, 1000))
    temperature, top_k, extras = req.clean()

    def line(obj):
        return json.dumps(obj) + "\n"

    def gen():
        from quantization.checkpoint import quant_info
        from quantization.rtn import weight_bytes
        quant = quant_info(model)
        n_params = (model_params(model.config) if quant else sum(p.numel() for p in model.parameters()))
        w_bytes = weight_bytes(model) if quant else n_params * 4
        yield line({"type": "start", "prompt_tokens": len(ids), "context_window": block,
                    "prompt_truncated": len(ids) > block, "params": n_params, "device": S.dev.device,
                    "use_kv_cache": req.use_kv_cache})
        out, times, probs, kept, stats = [], [], [], [], {}
        for ev in generate_stream(model, ids, S.dev.device, max_new, temperature, top_k,
                                  use_kv_cache=req.use_kv_cache, stats=stats, stop_token=S.enc.eot_token, sampling=extras):
            out.append(ev["id"])
            times.append(ev["ms"])
            probs.append(ev["prob"])
            kept.append(ev["kept"])
            yield line({"type": "token", "text": S.enc.decode([ev["id"]]), "id": ev["id"], "prob": round(ev["prob"], 4),
                        "ms": round(ev["ms"], 1), "kept": ev["kept"],
                        "alternatives": [{"text": S.enc.decode([i]), "prob": p} for i, p in ev["alternatives"]]})
        if not out:  # the model ended the story straight away
            yield line({"type": "done", "completion": "", "prompt_tokens": len(ids), "output_tokens": 0,
                        "total_tokens": len(ids), "context_window": block, "stopped": True, "token_ms": [],
                        "use_kv_cache": req.use_kv_cache, "memory": device_memory(S.dev.device)})
            return
        total_ms, first_ms = times[-1], times[0]
        decode_ms = total_ms - first_ms
        yield line({"type": "done", "completion": S.enc.decode(out), "prompt_tokens": len(ids),
                    "output_tokens": len(out), "total_tokens": len(ids) + len(out),
                    "context_used": min(len(ids) + len(out) - 1, block), "context_window": block,
                    "ttft_ms": round(first_ms, 1), "total_ms": round(total_ms, 1),
                    "tokens_per_sec": round((len(out) - 1) / (decode_ms / 1000), 1) if len(out) > 1 and decode_ms > 0 else None,
                    "ms_per_token": round(decode_ms / (len(out) - 1), 1) if len(out) > 1 else None,
                    "token_ms": [round(b - a, 1) for a, b in zip([0.0] + times[:-1], times)],
                    "avg_prob": round(sum(probs) / len(probs), 4),
                    "prefill_tokens_per_sec": round(min(len(ids), block) / (first_ms / 1000), 1) if first_ms > 0 else None,
                    "avg_kept": round(sum(kept) / len(kept), 1), **repetition_stats(out),
                    "use_kv_cache": req.use_kv_cache, "kv_cache_bytes": stats.get("kv_cache_bytes", 0),
                    "kv_bytes_per_token": kv_bytes_per_token(model.config), "recomputes": stats.get("recomputes", 0),
                    "weights_bytes": w_bytes, "quantized": quant, "memory": device_memory(S.dev.device),
                    "stopped": stats.get("stopped", False)})

    return StreamingResponse(gen(), media_type="application/x-ndjson")


def repetition_stats(ids):
    """How repetitive a generation is: share of distinct word pairs, and share of 4-token runs seen before."""
    pairs = list(zip(ids, ids[1:]))
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    seen, repeats = set(), 0
    for g in grams:
        repeats += g in seen
        seen.add(g)
    return {"distinct_2": round(len(set(pairs)) / len(pairs), 3) if pairs else None,
            "repeated_4grams": round(repeats / len(grams), 3) if grams else None}


@app.post("/api/generate/distribution")
def generate_distribution(req: DistributionReq):
    """The model's next-token distribution for a prompt, step by step through penalties and the sampling filters."""
    require_model()
    if training_running():
        raise HTTPException(409, "Training is running. Wait for it to finish, or stop it.")
    model, _ = inference_model()
    ids = S.enc.encode_ordinary(req.prompt[:4000])[-model.config.block_size:]
    if not ids:
        raise HTTPException(400, "Type a prompt first.")
    temperature, top_k, extras = req.clean()
    with torch.no_grad():
        x = torch.tensor(ids, dtype=torch.long, device=S.dev.device).unsqueeze(0)
        logits, _ = model(x)
        st = sampling_distribution(logits[0, -1], x[0], temperature, top_k, stages=True, **extras)
    n = max(5, min(req.n, 60))
    order = torch.topk(st["raw"], n).indices.tolist()
    order += [i for i in torch.topk(st["final"], n).indices.tolist() if i not in order and st["final"][i] > 0][:10]
    ent = lambda p: float(-(p[p > 0] * p[p > 0].log()).sum())  # noqa: E731
    rows = []
    for i in order:
        cut = (("greedy" if st["greedy"] else "top-k") if st["cut_k"][i] else "top-p" if st["cut_p"][i] else
               "min-p" if st["cut_min"][i] else "typical-p" if st["cut_typ"][i] else None)
        rows.append({"id": i, "text": S.enc.decode([i]), "raw": round(float(st["raw"][i]), 5),
                     "penalized": round(float(st["penalized"][i]), 5), "scaled": round(float(st["scaled"][i]), 5),
                     "final": round(float(st["final"][i]), 5), "cut": cut, "seen": int(st["counts"][i])})
    return {"rows": rows, "n_kept": st["n_kept"], "vocab": int(st["raw"].numel()), "kept_mass": round(st["kept_mass"], 4),
            "entropy_raw": round(ent(st["raw"]), 3), "entropy_final": round(ent(st["final"]), 3),
            "prompt_tokens": len(ids), "greedy": st["greedy"]}


@app.post("/api/generate/decode")
def generate_decode(req: DecodeReq):
    """Other ways to generate: contrastive search, beam search, or several samples of one prompt at once."""
    require_model()
    if training_running():
        raise HTTPException(409, "Training is running. Wait for it to finish, or stop it.")
    model, _ = inference_model()
    ids = S.enc.encode_ordinary(req.prompt[:2000])[-(model.config.block_size - 1):]
    if not ids:
        raise HTTPException(400, "Type a prompt first.")
    n_new = max(10, min(req.max_new_tokens, 200))
    eot, dev = S.enc.eot_token, S.dev.device
    t0 = time.time()
    if req.method == "contrastive":
        outs = [contrastive_search(model, ids, dev, n_new, k=max(2, min(req.k, 10)), alpha=max(0.0, min(req.alpha, 1.0)),
                                   stop_token=eot)]
    elif req.method == "beam":
        outs = [beam_search(model, ids, dev, n_new, beams=max(1, min(req.beams, 8)),
                            no_repeat_ngram=max(0, min(req.no_repeat_ngram, 6)), stop_token=eot)]
    elif req.method == "batch":
        t = 0.0 if req.temperature <= 0.001 else max(0.05, min(req.temperature, 3.0))
        outs = generate_batch(model, ids, dev, n=max(1, min(req.n, 64)), max_new_tokens=n_new, temperature=t,
                              top_k=req.top_k if req.top_k > 0 else None, top_p=max(0.01, min(req.top_p, 1.0)),
                              seed=req.seed, stop_token=eot)
    else:
        raise HTTPException(400, f"Unknown method: {req.method}")
    if dev == "mps":
        torch.mps.synchronize()
    secs = time.time() - t0
    total = sum(len(o) for o in outs)
    return {"prompt": req.prompt, "method": req.method, "seconds": round(secs, 2), "tokens": total,
            "tokens_per_sec": round(total / secs) if secs else None,
            "results": [{"text": S.enc.decode(o), "tokens": len(o), **repetition_stats(o)} for o in outs]}


@app.post("/api/generate/compare")
def generate_compare(req: CompareReq):
    """Continue the same prompt with up to four sampling settings (same seed) and compare the results."""
    require_model()
    if training_running():
        raise HTTPException(409, "Training is running. Wait for it to finish, or stop it.")
    model, _ = inference_model()
    ids = S.enc.encode_ordinary(req.prompt[:2000])
    if not ids:
        raise HTTPException(400, "Type a prompt first.")
    n = max(10, min(req.max_new_tokens, 400))
    results = []
    for s in req.settings[:4]:
        temperature, top_k, extras = s.clean()
        torch.manual_seed(req.seed)
        out, probs, kept, stats, t0 = [], [], [], {}, time.time()
        for ev in generate_stream(model, ids, S.dev.device, n, temperature, top_k, stats=stats,
                                  stop_token=S.enc.eot_token, sampling=extras):
            out.append(ev["id"])
            probs.append(ev["prob"])
            kept.append(ev["kept"])
        results.append({"text": S.enc.decode(out), "tokens": len(out), "stopped": stats.get("stopped", False),
                        "avg_prob": round(sum(probs) / len(probs), 4) if probs else None,
                        "avg_kept": round(sum(kept) / len(kept), 1) if kept else None,
                        "seconds": round(time.time() - t0, 2), **repetition_stats(out)})
    return {"prompt": req.prompt, "results": results}


@app.post("/api/generate/benchmark")
def generate_benchmark(req: BenchmarkReq):
    """Generate the same tokens with and without the KV cache and compare speed and memory."""
    require_model()
    if training_running():
        raise HTTPException(409, "Training is running. Wait for it to finish, or stop it.")
    model, _ = inference_model()
    ids = S.enc.encode_ordinary(req.prompt[:2000]) or [S.enc.eot_token]
    ids = ids[-model.config.block_size:]
    room = model.config.block_size - len(ids)
    n = {"fill": room, "past": room + 80}.get(req.length, req.n_tokens)
    n = max(10, min(n, 500))
    r = benchmark_generation(model, ids, S.dev.device, n_tokens=n)
    return {**r, "n_tokens": n, "prompt_tokens": len(ids), "context_window": model.config.block_size,
            "kv_bytes_per_token": kv_bytes_per_token(model.config), "device": S.dev.device, "chip": S.chip,
            "n_layer": model.config.n_layer, "n_embd": model.config.n_embd,
            "params": sum(p.numel() for p in model.parameters())}


# ---------- model library and evaluation ----------

class ModelIdReq(BaseModel):
    id: Optional[str] = None


class RenameReq(BaseModel):
    id: str
    name: str


class EvalReq(BaseModel):
    ids: List[str]
    datasets: Optional[List[str]] = None   # dataset keys (folder names); default: every one available


def training_summary(m):
    """How a model was trained: its training.json (A/B and Lab models), or what its saved config records."""
    if m.get("training"):
        return m["training"]
    try:
        with open(registry.paths_of(m["id"])[1]) as f:
            info = json.load(f)
    except (OSError, ValueError, KeyError):
        return None
    tc = info.get("train_config") or {}
    updates = info.get("updates") or (info.get("steps") // max(1, tc.get("gradient_accumulation_steps", 1))
                                      if info.get("steps") else None)
    secs = info.get("seconds")
    return {"experiment": None, "description": None, "lr": tc.get("learning_rate"), "steps": info.get("steps"),
            "updates_done": updates, "datasets": info.get("datasets") or m.get("datasets"), "chip": info.get("chip"),
            "params": m.get("params"), "active_params": m.get("params"), "best_val": info.get("best_val"),
            "seconds": secs, "updates_per_sec": round(updates / secs, 2) if updates and secs else None,
            "batch": tc.get("batch_size"), "block": (info.get("model") or {}).get("block_size"),
            "accumulation": tc.get("gradient_accumulation_steps"), "partial": True}


def _model_row(m):
    return {k: m.get(k) for k in ("id", "name", "source", "origin", "added_at", "model_type", "model", "params",
                                  "datasets", "steps", "updates", "tokens", "best_val", "seconds", "trained_at", "chip",
                                  "platform", "bytes", "chat", "base_model", "tuning", "quantized", "quantized_from", "recipe")} | {"eval": m.get("eval"), "training": training_summary(m),
                                                           "benchmarks": benchmarks.load_results(m["id"]),
                                                           "active": m["id"] == S.active_model,
                                                           "on_disk": remote.is_local(registry.paths_of(m["id"])[0])}


@app.get("/api/models")
def models_list():
    return {"models": [_model_row(m) for m in registry.list_models()], "active": S.active_model,
            "eval_datasets": [{k: d[k] for k in ("key", "title", "tokens")} for d in evaluate.eval_datasets()],
            "suite": {"version": evaluate.SUITE_VERSION, "windows": evaluate.EVAL_WINDOWS, "context": evaluate.EVAL_CONTEXT,
                      "prompts": evaluate.PROMPTS, "tokens": evaluate.GEN_TOKENS, "balanced": evaluate.BALANCED}}


@app.post("/api/models/scan")
def models_scan():
    require_idle("look for models")
    found = registry.scan(DATA_ROOT)
    return {"added": [m["name"] for m, added in found if added], "found": len(found)}


@app.post("/api/models/save-current")
def models_save_current():
    paths = selection_paths()
    if checkpoint_info(paths) is None:
        raise HTTPException(400, "There's no trained model for the current datasets.")
    meta, added = registry.add_model(paths.checkpoint, paths.model_config, source="saved")
    return {"id": meta["id"], "name": meta["name"], "added": added}


@app.post("/api/models/use")
def models_use(req: ModelIdReq):
    require_idle("switch models")
    if req.id:
        try:
            registry.get_model(req.id)
        except (KeyError, ValueError) as e:
            raise HTTPException(404, str(e))
    set_active(req.id or None)
    return {"active": S.active_model}


@app.post("/api/models/rename")
def models_rename(req: RenameReq):
    try:
        return {"name": registry.rename_model(req.id, req.name)["name"]}
    except (KeyError, ValueError) as e:
        raise HTTPException(404, str(e))


@app.post("/api/models/delete")
def models_delete(req: ModelIdReq):
    require_idle("delete a model")
    try:
        registry.delete_model(req.id)
    except (KeyError, ValueError) as e:
        raise HTTPException(404, str(e))
    if S.active_model == req.id:
        set_active(None)
    if S.inference_cache and f"{os.sep}{req.id}{os.sep}" in S.inference_cache[0]:
        S.inference_cache = None
    return {"ok": True}


# ---------- Quantize page: a library model, a recipe, the quantized copy, both compared ----------

QUANT_PY = os.path.join(PROJECT_DIR, ".venv-quant", "bin", "python")    # llm-compressor's own environment
QUANT_METHODS = {
    "rtn8": {"title": "Round to nearest, 8-bit", "bits": 8},
    "rtn4": {"title": "Round to nearest, 4-bit", "bits": 4},
    "gptq4": {"title": "GPTQ W4A16 (llm-compressor)", "bits": 4, "scheme": "W4A16"},
}


def _quant_layers(m):
    """The matrices a quantizer touches, from the config: name, shape, how many, and which recipe touches them."""
    from model import swiglu_hidden
    c = m["model"]
    d, L = c["n_embd"], c["n_layer"]
    kv = c.get("n_kv_head") or c["n_head"]
    qkv = d + 2 * kv * (d // c["n_head"])
    hidden = swiglu_hidden(d) if c.get("mlp") == "swiglu" else 4 * d
    up = 2 * hidden if c.get("mlp") == "swiglu" else hidden
    experts = c.get("n_experts") or 1
    rows = [{"name": "attn.c_attn", "what": "queries, keys and values", "shape": [qkv, d], "count": L},
            {"name": "attn.c_proj", "what": "attention output", "shape": [d, d], "count": L},
            {"name": "mlp.c_fc", "what": "feed-forward in" + (" (gate and up)" if c.get("mlp") == "swiglu" else ""),
             "shape": [up, d], "count": L * experts},
            {"name": "mlp.c_proj", "what": "feed-forward out", "shape": [d, hidden], "count": L * experts}]
    for r in rows:
        r["params"] = r["shape"][0] * r["shape"][1] * r["count"]
        r["gptq"] = r["shape"][1] % 128 == 0
    emb = {"name": "lm_head = wte", "what": "shared embedding / output layer", "shape": [c["vocab_size"], d],
           "count": 1, "params": c["vocab_size"] * d}
    return rows, emb


def _recipe_text(method, samples, seq_len):
    if method.startswith("rtn"):
        bits = QUANT_METHODS[method]["bits"]
        return (f"quantize_model(model, bits={bits}, group=64, embed_bits=8)\n"
                f"# every weight w ≈ q × scale, q in −{2 ** (bits - 1) - 1}…{2 ** (bits - 1) - 1}, "
                f"{'one scale per row' if bits == 8 else 'one scale per 64 weights'}; no calibration data")
    return ("oneshot(\n"
            "    model=TinyGPTForCausalLM.from_gpt(gpt),          # our GPT, wrapped for Hugging Face\n"
            f"    dataset=<{samples} windows × {seq_len} tokens of train.bin>,\n"
            '    recipe=GPTQModifier(scheme="W4A16", targets="Linear", ignore=["re:.*lm_head"]),\n'
            '    pipeline="sequential", sequential_targets=["Block"],\n'
            ")\n# then: the shared embedding / output layer rounded to 8 bits, as in the round-to-nearest copies")


@app.get("/api/quantize")
def quantize_info(model: Optional[str] = None, samples: int = 256, seq_len: int = 512):
    from quantization.compare import load_result
    from quantization.gptq import DEFAULT_DATA
    lib = registry.list_models()
    originals = [m for m in lib if not m.get("quantized") and m.get("model_type", "autoregressive") == "autoregressive"]
    if not originals:
        return {"models": [], "model": None}
    mid = model if any(m["id"] == model for m in originals) else (
        S.active_model if any(m["id"] == S.active_model for m in originals) else originals[0]["id"])
    m = next(x for x in originals if x["id"] == mid)
    rows, emb = _quant_layers(m)
    copies = [{k: c.get(k) for k in ("id", "name", "bytes", "quantized", "recipe", "added_at")}
              | {"comparison": load_result(c["id"])} for c in lib if c.get("quantized_from") == mid]
    return {"models": [{"id": x["id"], "name": x["name"], "params": x.get("params"), "bytes": x.get("bytes"),
                        "active": x["id"] == S.active_model} for x in originals],
            "model": {k: m.get(k) for k in ("id", "name", "params", "bytes", "model", "datasets", "tokens", "chat")}
                     | {"layers": rows, "embedding": emb},
            "methods": [{"key": k, **v, "recipe": _recipe_text(k, samples, seq_len),
                         "available": k.startswith("rtn") or os.path.exists(QUANT_PY)} for k, v in QUANT_METHODS.items()],
            "gptq_setup": None if os.path.exists(QUANT_PY) else
                "uv venv .venv-quant --python 3.11 && VIRTUAL_ENV=.venv-quant uv pip install -r quantization/requirements.txt",
            "calibration_data": DEFAULT_DATA if os.path.exists(os.path.join(DATA_ROOT, DEFAULT_DATA, "train.bin")) else None,
            "copies": sorted(copies, key=lambda c: c.get("added_at") or "", reverse=True)}


class QuantizeReq(BaseModel):
    id: str
    method: str = "rtn8"           # rtn8 | rtn4 | gptq4
    samples: int = 256             # GPTQ calibration windows
    seq_len: int = 512


def _run_gptq(req, name):
    """GPTQ in llm-compressor's environment (a subprocess), its progress lines shown as the job's message."""
    cmd = [QUANT_PY, "-u", "-m", "quantization.gptq", req.id, "--samples", str(req.samples), "--seq-len", str(req.seq_len)]
    proc = subprocess.Popen(cmd, cwd=PROJECT_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    result, tail = None, []
    for line in proc.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-15:]
        if line.startswith("@@RESULT "):
            result = json.loads(line[9:])
        elif line.startswith("@@ "):
            S.job["message"] = f"{name}: {line[3:]}…"
        elif "Quantizing" in line and "module(s)" in line:      # llm-compressor: one line per matrix
            layer = line.split("module(s): ")[-1].strip("[]'")
            S.job["message"] = f"{name}: GPTQ on {layer}…"
    proc.wait()
    if proc.returncode or not result:
        raise RuntimeError("GPTQ failed: " + " | ".join(l for l in tail if l.strip())[-600:])
    return result


@app.post("/api/quantize/run")
def quantize_run(req: QuantizeReq):
    if req.method not in QUANT_METHODS:
        raise HTTPException(400, "Unknown method.")
    if req.method == "gptq4" and not os.path.exists(QUANT_PY):
        raise HTTPException(400, "GPTQ needs llm-compressor's environment (.venv-quant): see the setup line on the page.")
    if not (16 <= req.samples <= 1024 and 64 <= req.seq_len <= 2048):
        raise HTTPException(400, "Calibration: 16–1024 windows of 64–2048 tokens.")
    try:
        from quantization.checkpoint import original_of
        meta = original_of(req.id)
    except (KeyError, ValueError) as e:
        raise HTTPException(400, str(e))

    def job():
        from quantization import checkpoint, compare
        name = meta["name"].split(" · ")[0]
        S.inference_cache = None                       # make room
        if req.method == "gptq4":
            new = _run_gptq(req, name)
        else:
            new = checkpoint.quantize_library_model(req.id, QUANT_METHODS[req.method]["bits"],
                                                    say=lambda msg: S.job.update(message=f"{name}: {msg}…"))
        compare.compare(req.id, new["id"], S.dev.device, say=lambda msg: S.job.update(message=f"{msg}…"))
        S.job.update(message=f"Saved \"{new['name']}\" ({new['bytes'] / 1e6:.0f} MB) and compared it with the original.",
                     result={"copy": new["id"]})

    return start_job("quantize", job)


class QuantGenReq(BaseModel):
    ids: List[str]                 # the original and the quantized copy
    prompt: str
    tokens: int = 80
    temperature: float = 0.0


@app.post("/api/quantize/generate")
def quantize_generate(req: QuantGenReq):
    """The same prompt continued by each model (loaded one at a time)."""
    require_idle("generate")
    from quantization import compare
    if not req.prompt.strip():
        raise HTTPException(400, "Type a prompt first.")
    out = []
    S.inference_cache = None
    for mid in req.ids[:2]:
        try:
            model = compare.load(mid, S.dev.device)
        except (KeyError, ValueError) as e:
            raise HTTPException(404, str(e))
        out.append({"id": mid, **compare.generate(model, req.prompt[:2000], S.dev.device, max(1, min(req.tokens, 300)),
                                                 max(0.0, min(req.temperature, 2.0)))})
        del model
    return {"results": out}


@app.post("/api/quantize/measure")
def quantize_measure(req: ModelIdReq):
    """Measure a quantized copy against its original again (sizes, perplexity, a sample)."""
    try:
        meta = registry.get_model(req.id)
    except (KeyError, ValueError) as e:
        raise HTTPException(404, str(e))
    if not meta.get("quantized_from"):
        raise HTTPException(400, "Not a quantized copy.")

    def job():
        from quantization import compare
        S.inference_cache = None
        compare.compare(meta["quantized_from"], req.id, S.dev.device, say=lambda msg: S.job.update(message=f"{msg}…"))
        S.job["message"] = "Measured."

    return start_job("quantize", job)


@app.post("/api/eval/run")
def eval_run(req: EvalReq):
    ids = [i for i in req.ids if i][:20]
    if not ids:
        raise HTTPException(400, "Pick at least one model to evaluate.")
    datasets = [d for d in evaluate.eval_datasets() if req.datasets is None or d["key"] in req.datasets]

    def job():
        S.inference_cache = None  # make room: models are loaded one at a time
        for n, mid in enumerate(ids):
            name = registry.get_model(mid)["name"]

            def say(msg, n=n, name=name):
                S.job.update(message=f"{name} ({n + 1} of {len(ids)}): {msg}…",
                             progress=n / len(ids))
            evaluate.evaluate_model(mid, S.dev.device, datasets=datasets, progress=say)
        S.job["message"] = f"Evaluated {len(ids)} model{'s' if len(ids) > 1 else ''}."

    return start_job("evaluate", job)


# ---------- benchmarks: HellaSwag, LAMBADA, ARC-Easy, PIQA, Winogrande ----------

class BenchReq(BaseModel):
    ids: List[str]
    tasks: Optional[List[str]] = None


@app.get("/api/benchmarks")
def bench_list():
    """The tasks (what they test, chance, GPT-2's published scores) and every saved model with its results."""
    return {"tasks": [{"key": k, **v} for k, v in benchmarks.TASK_INFO.items()],
            "models": [{k: m.get(k) for k in ("id", "name", "params", "best_val", "datasets", "steps", "trained_at")}
                       | {"model": m.get("model"), "benchmarks": benchmarks.load_results(m["id"]),
                          "active": m["id"] == S.active_model, "short": _bench_short(m)}
                       for m in registry.list_models()] + diffusion_bench_models()}


def _bench_short(m):
    """A column heading: chat models share the first part of their name, so add how they were tuned."""
    parts = (m.get("name") or "").split(" · ")
    if not m.get("chat") or len(parts) < 2:
        return None
    how = parts[1].replace("instruction-tuned on smol-smoltalk", "instruction-tuned").replace("DPO against repetition", "DPO")
    return f"{parts[0].split(' RoPE')[0]} · {how}"


def diffusion_bench_models():
    """The diffusion runs with benchmark results (python3 -m diffusion_models.benchmarks), as extra columns."""
    out = []
    for r in diffusion_runs():
        res = _read_json(os.path.join(DIFFUSION_RUNS, r["id"], "benchmarks.json"))
        if res:
            out.append({"id": "diffusion:" + r["id"], "name": r["name"], "short": f"Diffusion · {r['source']} · {r['name'].split(' · ')[-1].replace(' tokens', '')}",
                        "params": r["params"], "kind": "diffusion", "benchmarks": res, "datasets": [r["source"]]})
    return out


@app.post("/api/benchmarks/run")
def bench_run(req: BenchReq):
    ids = [i for i in req.ids if i][:10]
    tasks = [t for t in (req.tasks or benchmarks.TASKS) if t in benchmarks.TASKS]
    if not ids or not tasks:
        raise HTTPException(400, "Pick at least one model and one benchmark.")

    def job():
        S.inference_cache = None  # make room: models are loaded one at a time
        for n, mid in enumerate(ids):
            name = registry.get_model(mid)["name"]

            def say(task, k, total, n=n, name=name):
                S.job.update(message=f"{name} ({n + 1} of {len(ids)}): {benchmarks.TASK_INFO[task]['title']} "
                                     f"({k + 1} of {total}; the first run downloads it)…",
                             progress=(n + k / total) / len(ids))
            benchmarks.run(mid, tasks, device=S.dev.device, progress=say)
        S.job["message"] = f"Benchmarked {len(ids)} model{'s' if len(ids) > 1 else ''}."

    return start_job("benchmarks", job)


# ---------- J5: the results store (infra/results.py) ----------

@app.get("/api/results")
def results_list(model: Optional[str] = None, kind: Optional[str] = None, all: bool = False):
    """Records from results/results.jsonl: the latest of each measurement, or every one with all=true."""
    from infra import results
    recs = results.load()
    if not all:
        recs = list(results.latest(recs, kind, model).values())
    return {"records": [r for r in recs if (not model or r["model"] == model) and (not kind or r["kind"] == kind)]}


# ---------- writing text, step by step (textgen.py) ----------

class TextgenTraceReq(BaseModel):
    model_id: Optional[str] = None     # default: the base model, else the chosen one
    prompt_key: Optional[str] = None   # one of the fixed held-out prompts...
    prompt: str = ""                   # ...or your own text (no real continuation to score against)
    tokens: int = textgen.REF_TOKENS
    temperature: float = 0.0
    top_k: int = 0
    seed: int = 1234


class TextgenRunReq(BaseModel):
    model_id: Optional[str] = None


def textgen_model_id(model_id=None):
    ids = {m["id"] for m in registry.list_models()}
    for mid in (model_id, textgen.BASE_MODEL, S.active_model):
        if mid and mid in ids:
            return mid
    raise HTTPException(400, "Save a model in the library first (the Models step).")


@app.get("/api/textgen")
def textgen_info():
    """The fixed prompt set, the saved models (base model first) and any saved results."""
    models = registry.list_models()
    models.sort(key=lambda m: m["id"] != textgen.BASE_MODEL)
    return {"base": textgen.BASE_MODEL if any(m["id"] == textgen.BASE_MODEL for m in models) else S.active_model,
            "prompts": [{k: p[k] for k in ("key", "source", "prompt", "reference")} for p in textgen.heldout_prompts()],
            "models": [{k: m.get(k) for k in ("id", "name", "params", "datasets")}
                       | {"results": textgen.load_results(m["id"])} for m in models]}


@app.post("/api/textgen/trace")
def textgen_trace(req: TextgenTraceReq):
    """Generate for one prompt and return every step (token, probability, alternatives, time)."""
    if training_running():
        raise HTTPException(409, "Training is running. Wait for it to finish, or stop it.")
    mid = textgen_model_id(req.model_id)
    model = _load_cached(*registry.paths_of(mid))
    if req.prompt_key:
        p = next((p for p in textgen.heldout_prompts() if p["key"] == req.prompt_key), None)
        if not p:
            raise HTTPException(400, f"Unknown prompt: {req.prompt_key}")
    else:
        ids = S.enc.encode_ordinary(req.prompt[:2000])[-(model.config.block_size - 200):]
        if not ids:
            raise HTTPException(400, "Pick a prompt or type one.")
        p = {"key": None, "source": "your prompt", "prompt": S.enc.decode(ids), "prompt_ids": ids, "reference": None}
    n = max(8, min(req.tokens, 160))
    t = 0.0 if req.temperature <= 0.001 else max(0.05, min(req.temperature, 2.0))
    textgen.warm_up(model, S.dev.device)
    r = textgen.run_prompt(model, p, S.dev.device, n, t, req.top_k if req.top_k > 0 else None, req.seed)
    return {"model_id": mid, "model_name": registry.get_model(mid)["name"], "device": S.dev.device,
            "prompt": p["prompt"], "prompt_tokens": len(p["prompt_ids"]), "source": p["source"],
            "reference": p.get("reference"), "reference_tokens": [S.enc.decode([i]) for i in p.get("ref_ids") or []], **r}


@app.post("/api/textgen/run")
def textgen_run(req: TextgenRunReq):
    """Run the whole fixed prompt set on a model (greedy) and save the results with it."""
    mid = textgen_model_id(req.model_id)

    def job():
        model = _load_cached(*registry.paths_of(mid))

        def say(i, n):
            S.job.update(message=f"Prompt {i + 1} of {n}…", progress=i / n)
        textgen.run_set(model, mid, S.dev.device, progress=say)
        S.job["message"] = "Saved the results with the model."

    return start_job("textgen", job)


# ---------- lab: pick an architecture and datasets, train, compare ----------

class LabTrainReq(BaseModel):
    name: str = ""
    arch: ModelReq
    datasets: List[str]            # data/ folder names (tokenized)
    mix: str = "size"              # several datasets: draw batches by size, or equally
    updates: int = 1000
    learning_rate: float = 1.8e-3
    warmup_frac: float = 0.1       # warmup, as a share of the updates
    min_lr_frac: float = 0.1       # the cosine schedule ends at this share of the peak learning rate
    weight_decay: float = 0.1
    grad_clip: float = 1.0


def lab_datasets():
    """Datasets the Lab can train on: the ones tokenized on this Mac (local) and the catalog's (any of which can be
    trained on Colab or Kaggle, which download and tokenize them there)."""
    out, seen = [], set()
    for c in DATASET_CATALOG:
        key = dataset_slug(c["dataset"], c["config"])
        root = os.path.join(DATA_ROOT, key)
        local = bin_files_exist(root)
        out.append({"key": key, "title": c["title"], "name": c["dataset"], "config": c["config"], "text_column": c["text_column"],
                    "local": local, "rows": c.get("rows"), "size": c.get("size"),
                    "train_tokens": token_count(os.path.join(root, "train.bin")) if local else None,
                    "val_tokens": token_count(os.path.join(root, "validation.bin")) if local else None})
        seen.add(key)
    for d in evaluate.eval_datasets():  # tokenized here but not in the catalog (e.g. WikiText-2)
        root = os.path.join(DATA_ROOT, d["key"])
        if d["key"] in seen or not bin_files_exist(root):
            continue
        name = registry.FOLDER_DATASETS.get(d["key"], d["title"])
        cfg = "wikitext-2-raw-v1" if d["key"] == "salesforce__wikitext-wikitext-2-raw-v1" else None
        out.append({"key": d["key"], "title": d["title"], "name": name, "config": cfg, "text_column": "text", "local": True,
                    "val_tokens": d["tokens"], "train_tokens": token_count(os.path.join(root, "train.bin"))})
    return out


# ---------- diffusion models (diffusion_models/: trained on Colab, unpacked in diffusion_models/runs/<run>) ----------
DIFFUSION_RUNS = os.path.join(PROJECT_DIR, "diffusion_models", "runs")
DIFFUSION_SOURCES = {"roneneldan/TinyStories": "TinyStories", "BaoMinhTran/mini-fineweb-edu@small": "Mini FineWeb-Edu",
                     "BaoMinhTran/mini-fineweb-edu@full": "FineWeb-Edu full + Cosmopedia"}
_diffusion_cache = {}


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def diffusion_runs():
    """The trained diffusion runs: a folder with model.pt and config.json, plus metrics.json from training and
    quality.json from diffusion_models/quality.py if they're there."""
    out = []
    if not os.path.isdir(DIFFUSION_RUNS):
        return out
    for name in sorted(os.listdir(DIFFUSION_RUNS)):
        d = os.path.join(DIFFUSION_RUNS, name)
        if not (remote.has(os.path.join(d, "model.pt")) and os.path.exists(os.path.join(d, "config.json"))):
            continue
        m = _read_json(os.path.join(d, "metrics.json")) or {}
        q = _read_json(os.path.join(d, "quality.json"))
        cfg = (_read_json(os.path.join(d, "config.json")) or {}).get("model", {})
        datasets = m.get("datasets") or (_read_json(os.path.join(d, "config.json")) or {}).get("datasets") or []
        source = DIFFUSION_SOURCES.get(datasets[0], datasets[0]) if datasets else "?"
        tokens = m.get("tokens")
        params = m.get("params")
        title = (f"Diffusion {round(params / 1e6)}M" if params else "Diffusion") + f" · {source}" + \
            (f" · {tokens / 1e9:.1f}B tokens" if tokens and tokens >= 1e9 else f" · {round(tokens / 1e6)}M tokens" if tokens else "")
        out.append({"id": name, "name": title, "source": source, "params": params, "tokens": tokens,
                    "best_bound": m.get("best_bound"), "seconds": m.get("seconds"), "gpu": m.get("gpu"),
                    "tokens_per_sec": m.get("tokens_per_sec"), "finished_at": m.get("finished_at"),
                    "val": (m.get("history") or {}).get("val"), "model": cfg,
                    "quality": {k: v.get("summary") for k, v in (q or {}).get("results", {}).items()} if q else None})
    return out


def _diffusion_model(run):
    d = os.path.join(DIFFUSION_RUNS, os.path.basename(run))
    w = os.path.join(d, "model.pt")
    if not remote.has(w):
        raise HTTPException(404, f"No diffusion run {run!r} in diffusion_models/runs/.")
    remote.fetch(w)
    key = (w, os.path.getmtime(w))
    if key not in _diffusion_cache:
        _diffusion_cache.clear()
        _diffusion_cache[key] = diffusion_model.load(d, S.dev.device)
    return _diffusion_cache[key]


class DiffusionReq(BaseModel):
    run: str
    prompt: str = ""
    prompt_key: Optional[str] = None
    tokens: int = 64
    steps: int = 64
    sampler: str = "keep"
    temperature: float = 1.0
    top_k: int = 50
    repetition_penalty: float = 1.3
    block_size: int = 0
    seed: Optional[int] = 1


@app.get("/api/diffusion")
def diffusion_info():
    return {"runs": diffusion_runs(), "mask_id": DIFFUSION_MASK_ID,
            "prompts": [{k: p[k] for k in ("key", "source", "prompt", "reference")} for p in textgen.heldout_prompts()]}


@app.post("/api/diffusion/generate")
def diffusion_run(req: DiffusionReq):
    """Generate by denoising and return every step: the tokens, which positions are still masked, and the model's
    confidence, so the page can replay it."""
    if training_running():
        raise HTTPException(409, "Training is running. Wait for it to finish, or stop it.")
    if req.sampler not in ("keep", "random", "v1"):
        raise HTTPException(400, "sampler must be keep, random or v1")
    model = _diffusion_model(req.run)
    ref_ids = None
    if req.prompt_key:
        p = next((p for p in textgen.heldout_prompts() if p["key"] == req.prompt_key), None)
        if not p:
            raise HTTPException(400, f"Unknown prompt: {req.prompt_key}")
        ids, ref_ids, source = p["prompt_ids"], p["ref_ids"], p["source"]
    else:
        ids, source = S.enc.encode_ordinary(req.prompt[:2000])[-120:], "your prompt"
    n = max(8, min(req.tokens, 192))
    steps = max(1, min(req.steps, 256))
    r = diffusion_generate(model, max_new_tokens=n, diffusion_steps=steps, temperature=max(0.05, min(req.temperature, 2.0)),
                           top_k=max(0, req.top_k), seed=req.seed, sampler=req.sampler,
                           repetition_penalty=max(1.0, min(req.repetition_penalty, 3.0)),
                           block_size=max(0, req.block_size), prompt_ids=ids, record_steps=True)
    vocab = sorted({i for st in r["trace"] for i in st["ids"]})
    text_of = {str(i): ("█" if i == DIFFUSION_MASK_ID else S.enc.decode([i])) for i in vocab}
    final = r["trace"][-1]["ids"] if r["trace"] else []
    rep = textgen.repetition(r["ids"])
    # the final text per position, with characters split across tokens (curly quotes, accents) put back together:
    # the bytes of a split character go on the position where it completes
    pieces, pending = [], b""
    for i in final:
        pending += S.enc.decode_single_token_bytes(i)
        try:
            pieces.append(pending.decode("utf-8")); pending = b""
        except UnicodeDecodeError:
            pieces.append("")
    if pending:
        pieces[-1] = pending.decode("utf-8", errors="replace")
    return {"run": req.run, "device": S.dev.device, "source": source, "prompt": S.enc.decode(ids), "prompt_tokens": len(ids),
            "reference": S.enc.decode(ref_ids[:n]) if ref_ids else None, "completion": r["completion"],
            "gen_len": r["gen_len"], "length": len(r["ids"]), "steps": r["steps"], "seconds": r["seconds"],
            "tokens_per_sec": round(r["gen_len"] / r["seconds"], 1) if r["seconds"] else None, "repetition": rep,
            "mask_id": DIFFUSION_MASK_ID, "text_of": text_of, "final": final, "pieces": pieces,
            "trace": [{"t": st["t"], "ids": st["ids"], "conf": st["conf"], "ms": st["ms"]} for st in r["trace"]]}


class DiffusionNoiseReq(BaseModel):
    run: str
    prompt_key: Optional[str] = None
    prompt: str = ""
    tokens: int = 48
    seed: int = 1


@app.post("/api/diffusion/noise")
def diffusion_noise(req: DiffusionNoiseReq):
    """The forward process on one real text, and the model's guesses at every noise level. Each position gets one
    random number u; at level t it is masked when u < t/T, so raising t only adds masks. All T levels go through the
    model in one batch; the loss is the cross-entropy on the masked positions only."""
    if training_running():
        raise HTTPException(409, "Training is running. Wait for it to finish, or stop it.")
    model = _diffusion_model(req.run)
    if req.prompt_key:
        p = next((p for p in textgen.heldout_prompts() if p["key"] == req.prompt_key), None)
        if not p:
            raise HTTPException(400, f"Unknown prompt: {req.prompt_key}")
        ids = list(p["prompt_ids"]) + list(p["ref_ids"])
    else:
        ids = S.enc.encode_ordinary(req.prompt[:2000])
    ids = ids[:max(8, min(req.tokens, 128, model.cfg.seq_len))]
    if len(ids) < 4:
        raise HTTPException(400, "The text is too short.")
    T, L, dev = model.cfg.diffusion_steps, len(ids), next(model.parameters()).device
    g = torch.Generator().manual_seed(req.seed)
    u = torch.rand(L, generator=g)
    levels = torch.arange(1, T + 1)
    masked = u[None, :] < (levels.float() / T)[:, None]                         # [T, L]
    x = torch.tensor(ids)[None, :].repeat(T, 1)
    noisy = torch.where(masked, torch.full_like(x, DIFFUSION_MASK_ID), x)
    with torch.no_grad():
        logits = model(noisy.to(dev), timesteps=levels.to(dev)).float().cpu()
    logits[..., DIFFUSION_MASK_ID] = -1e9
    logp = torch.log_softmax(logits, -1)
    p_true = logp.gather(-1, x[..., None])[..., 0].exp()
    top_p, top_id = logp.max(-1)
    out = []
    for k in range(T):
        m = masked[k]
        ce = -torch.log(p_true[k][m].clamp_min(1e-12))
        out.append({"t": k + 1, "ratio": (k + 1) / T, "masked": [int(i) for i in torch.nonzero(m)[:, 0]],
                    "guess": [int(i) for i in top_id[k]], "guess_p": [round(float(v), 4) for v in top_p[k].exp()],
                    "p_true": [round(float(v), 4) for v in p_true[k]],
                    "loss": round(float(ce.mean()), 4) if m.any() else None,
                    "correct": round(float((top_id[k][m] == x[k][m]).float().mean()), 4) if m.any() else None})
    vocab = set(ids) | {i for r in out for i in r["guess"]}
    return {"run": req.run, "T": T, "ids": ids, "u": [round(float(v), 4) for v in u],
            "text_of": {str(i): S.enc.decode([i]) for i in vocab}, "levels": out}


_judge_cache = {}


def _judge():
    """The base autoregressive model, which scores generated text (as in diffusion_models/quality.py)."""
    key = (textgen.BASE_MODEL, S.dev.device)
    if key not in _judge_cache:
        _judge_cache.clear()
        m = textgen.load_library_model(textgen.BASE_MODEL, S.dev.device)
        m.eval()
        _judge_cache[key] = m
    return _judge_cache[key]


class DiffusionStepsReq(DiffusionReq):
    step_counts: list[int] = [4, 8, 16, 32, 64]


@app.post("/api/diffusion/steps")
def diffusion_steps(req: DiffusionStepsReq):
    """The same prompt and seed with different numbers of denoising steps: fewer steps are faster (more positions
    are revealed per pass) but each pass decides more tokens at once without seeing the others. Each text is
    scored by the base autoregressive model (judge loss) and for repetition."""
    if training_running():
        raise HTTPException(409, "Training is running. Wait for it to finish, or stop it.")
    model = _diffusion_model(req.run)
    if req.prompt_key:
        p = next((p for p in textgen.heldout_prompts() if p["key"] == req.prompt_key), None)
        if not p:
            raise HTTPException(400, f"Unknown prompt: {req.prompt_key}")
        ids, ref_ids = p["prompt_ids"], p["ref_ids"]
    else:
        ids, ref_ids = S.enc.encode_ordinary(req.prompt[:2000])[-120:], None
    n = max(8, min(req.tokens, 192))
    judge = _judge()
    rows = []
    for steps in sorted({max(1, min(s, 256)) for s in req.step_counts})[:8]:
        r = diffusion_generate(model, max_new_tokens=n, diffusion_steps=steps, temperature=max(0.05, min(req.temperature, 2.0)),
                               top_k=max(0, req.top_k), seed=req.seed, sampler=req.sampler,
                               repetition_penalty=max(1.0, min(req.repetition_penalty, 3.0)),
                               block_size=max(0, req.block_size), prompt_ids=ids)
        gen = r["ids"]
        loss = textgen.continuation_loss(judge, ids, gen, S.dev.device)[0] if len(gen) > 1 else None
        rows.append({"steps": steps, "per_step": round(r["gen_len"] / steps, 2), "seconds": r["seconds"],
                     "completion": r["completion"], "length": len(gen), "judge_loss": loss,
                     "repetition": textgen.repetition(gen)})
    ref = None
    if ref_ids:
        ref = {"completion": S.enc.decode(ref_ids[:n]),
               "judge_loss": textgen.continuation_loss(judge, ids, ref_ids[:n], S.dev.device)[0]}
    return {"run": req.run, "prompt": S.enc.decode(ids), "tokens": n, "judge": textgen.BASE_MODEL, "rows": rows, "reference": ref}


# ---------- H1: one prompt, an autoregressive model and a diffusion model side by side ----------
SBS_DIFFUSION_DEFAULT = "f6-124m-stage2-2p5b"      # the 124M diffusion model on the base model's data and tokens


class SideBySideReq(BaseModel):
    ar_model: Optional[str] = None
    run: Optional[str] = None
    prompt_key: Optional[str] = None
    prompt: str = ""
    tokens: int = 64
    steps: int = 32
    ar_temperature: float = 0.0
    sampler: str = "keep"
    repetition_penalty: float = 1.2
    block_size: int = 16
    seed: int = 1


def _sbs_pick_run(run):
    runs = diffusion_runs()
    if not runs:
        raise HTTPException(400, "No diffusion run in diffusion_models/runs/ (see the Diffusion page).")
    if run and any(r["id"] == run for r in runs):
        return next(r for r in runs if r["id"] == run)
    return next((r for r in runs if r["id"] == SBS_DIFFUSION_DEFAULT), None) or \
        max(runs, key=lambda r: ((r["params"] or 0), (r["tokens"] or 0)))


@app.get("/api/sidebyside")
def sidebyside_info():
    """What the side-by-side page can pick: autoregressive models (base first), diffusion runs (the 124M one on the
    base's data first) and the held-out prompts."""
    models = [m for m in registry.list_models() if not m.get("chat") and not m.get("quantized")]
    models.sort(key=lambda m: m["id"] != textgen.BASE_MODEL)
    runs = diffusion_runs()
    runs.sort(key=lambda r: r["id"] != SBS_DIFFUSION_DEFAULT)
    return {"base": textgen.BASE_MODEL, "default_run": runs[0]["id"] if runs else None,
            "models": [{k: m.get(k) for k in ("id", "name", "params", "tokens")} for m in models],
            "runs": [{k: r[k] for k in ("id", "name", "params", "tokens", "best_bound")} for r in runs],
            "prompts": [{k: p[k] for k in ("key", "source", "prompt", "reference")} for p in textgen.heldout_prompts()]}


@app.post("/api/sidebyside")
def sidebyside(req: SideBySideReq):
    """The same prompt continued by both kinds of model, every step recorded, and scored the same way: the loss on
    the real continuation (exact for the autoregressive model, the likelihood bound for the diffusion model), the
    base model's loss on each generated text (judge loss), speed and repetition."""
    if training_running():
        raise HTTPException(409, "Training is running. Wait for it to finish, or stop it.")
    from diffusion_models.benchmarks import score_requests as diffusion_scores
    if req.sampler not in ("keep", "random"):
        raise HTTPException(400, "sampler must be keep or random")
    mid = textgen_model_id(req.ar_model)
    run = _sbs_pick_run(req.run)
    if req.prompt_key:
        p = next((p for p in textgen.heldout_prompts() if p["key"] == req.prompt_key), None)
        if not p:
            raise HTTPException(400, f"Unknown prompt: {req.prompt_key}")
    else:
        ids = S.enc.encode_ordinary(req.prompt[:2000])[-120:]
        if not ids:
            raise HTTPException(400, "Pick a prompt or type one.")
        p = {"key": None, "source": "your prompt", "prompt": S.enc.decode(ids), "prompt_ids": ids, "ref_ids": None,
             "reference": None}
    n = max(16, min(req.tokens, 128))
    steps = max(1, min(req.steps, 256))
    ref_ids = (p.get("ref_ids") or [])[:n] or None
    dev = S.dev.device

    # autoregressive: one token per pass, left to right
    meta = registry.get_model(mid)
    ar = _load_cached(*registry.paths_of(mid))
    textgen.warm_up(ar, dev)
    t = 0.0 if req.ar_temperature <= 0.001 else max(0.05, min(req.ar_temperature, 2.0))
    a = textgen.run_prompt(ar, {**p, "ref_ids": ref_ids}, dev, n, t, 50 if t else None, req.seed)
    ar_ids = [s["id"] for s in a["steps"]]
    ar_cfg = ar.config

    # diffusion: all positions at once, a few revealed per pass
    dm = _diffusion_model(run["id"])
    diffusion_generate(dm, max_new_tokens=8, diffusion_steps=2, prompt_ids=p["prompt_ids"][:8], record_steps=False)  # warm up
    d = diffusion_generate(dm, max_new_tokens=n, diffusion_steps=steps, top_k=50, seed=req.seed, sampler=req.sampler,
                           repetition_penalty=max(1.0, min(req.repetition_penalty, 3.0)),
                           block_size=max(0, req.block_size), prompt_ids=p["prompt_ids"], record_steps=True)
    bound = None
    if ref_ids:
        ll, _, k = diffusion_scores(dm, S.enc, [(S.enc.decode(p["prompt_ids"]), S.enc.decode(ref_ids))], dev,
                                    samples=32, batch=33)[0]
        bound = round(-ll / max(1, k), 4)

    # the same judge for both texts: the base autoregressive model
    judge = _judge()
    jl = lambda gen: round(textgen.continuation_loss(judge, p["prompt_ids"], gen, dev)[0], 4) if len(gen) > 1 else None
    vocab = sorted({i for st in d["trace"] for i in st["ids"]})
    dcfg = dm.cfg
    dmeta = _read_json(os.path.join(DIFFUSION_RUNS, run["id"], "metrics.json")) or {}
    same_data = sorted(dmeta.get("datasets") or []) == sorted(meta.get("datasets") or [])
    return {
        "prompt": p["prompt"], "prompt_tokens": len(p["prompt_ids"]), "source": p["source"], "tokens": n,
        "reference": S.enc.decode(ref_ids) if ref_ids else None, "device": dev, "judge": textgen.BASE_MODEL,
        "same_data": same_data,
        "ar": {"id": mid, "name": meta["name"], "params": meta.get("params"), "tokens_trained": meta.get("tokens"),
               "best_val": meta.get("best_val"), "layers": ar_cfg.n_layer, "width": ar_cfg.n_embd,
               "context": ar_cfg.block_size, "decoding": "greedy" if not t else f"temperature {t}, top-k 50",
               "steps": [{"pos": s["pos"], "text": s["text"], "prob": s["prob"], "ms": s["ms"]} for s in a["steps"]],
               "text": a["text"], "passes": a["model_passes"], "ms": a["total_ms"], "tokens_per_sec": a["tokens_per_sec"],
               "ref_loss": a["ref_loss"], "judge_loss": jl(ar_ids), "distinct_2": a["distinct_2"],
               "repeated_4grams": a["repeated_4grams"]},
        "diffusion": {"id": run["id"], "name": run["name"], "params": run["params"], "tokens_trained": run["tokens"],
                      "best_bound": run["best_bound"], "layers": dcfg.n_layers, "width": dcfg.d_model,
                      "context": dcfg.seq_len, "diffusion_steps": dcfg.diffusion_steps,
                      "decoding": f"{'confident first' if req.sampler == 'keep' else 'random order'}, top-k 50"
                                  + (f", repetition penalty {req.repetition_penalty}" if req.repetition_penalty > 1 else "")
                                  + (f", blocks of {req.block_size}" if 0 < req.block_size < d["gen_len"] else ""),
                      "mask_id": DIFFUSION_MASK_ID, "text_of": {str(i): ("█" if i == DIFFUSION_MASK_ID else S.enc.decode([i])) for i in vocab},
                      "trace": [{"ids": st["ids"], "conf": st["conf"], "ms": st["ms"]} for st in d["trace"]],
                      "gen_len": d["gen_len"], "length": len(d["ids"]), "text": d["completion"], "passes": d["steps"],
                      "ms": round(d["seconds"] * 1000, 1),
                      "tokens_per_sec": round(d["gen_len"] / d["seconds"], 1) if d["seconds"] else None,
                      "ref_bound": bound, "judge_loss": jl(d["ids"]), **textgen.repetition(d["ids"])},
        "reference_judge_loss": jl(ref_ids) if ref_ids else None,
    }


@app.get("/api/lab/datasets")
def lab_datasets_endpoint():
    return {"datasets": lab_datasets(), "device": S.dev.device, "chip": S.chip, "memory": S.memory}


@app.post("/api/lab/estimate")
def lab_estimate(req: ModelReq):
    """Size and cost of an architecture, without building it."""
    config = config_from(req, block_size=256)
    b = param_breakdown(config)
    return {"params": b["total"], "active": b.get("active", b["total"]), "breakdown": b,
            "kv_bytes_per_token": kv_bytes_per_token(config), "train_memory": b["total"] * BYTES_PER_PARAM_TRAINING,
            "config": asdict(config)}


@app.post("/api/lab/train")
def lab_train(req: LabTrainReq):
    """Train a model with the chosen architecture on the chosen datasets, the same way as ab_test.py, then evaluate
    it and save it to the model library with its training record."""
    require_idle("start a Lab run")
    import ab_test
    config = config_from(req.arch, block_size=ab_test.BLOCK)
    available = {d["key"]: d for d in lab_datasets()}
    chosen = [available[k] for k in req.datasets if k in available]
    if not chosen:
        raise HTTPException(400, "Pick at least one dataset.")
    missing = [d["title"] for d in chosen if not d["local"]]
    if missing:
        raise HTTPException(400, f"{', '.join(missing)} isn't tokenized on this Mac. Add and tokenize it in steps 1–2, "
                                 "or train on Colab or Kaggle.")
    if not (50 <= req.updates <= 50_000):
        raise HTTPException(400, "Train for 50 to 50,000 updates.")
    if not (1e-5 <= req.learning_rate <= 0.05):
        raise HTTPException(400, "The learning rate should be between 1e-5 and 0.05.")
    if req.mix not in ("size", "equal"):
        raise HTTPException(400, "Mix must be 'size' or 'equal'.")
    if not (0 <= req.warmup_frac < 0.9 and 0 < req.min_lr_frac <= 1 and 0 <= req.weight_decay <= 1 and 0 < req.grad_clip <= 100):
        raise HTTPException(400, "Warmup 0–90% of updates, final learning rate 1–100% of the peak, weight decay 0–1, clipping above 0.")
    need = param_breakdown(config)["total"] * BYTES_PER_PARAM_TRAINING
    if S.memory and need > 0.6 * S.memory:
        raise HTTPException(400, f"Too big for this Mac: about {need / 1e9:.1f} GB to train, with {S.memory / 1e9:.0f} GB of memory.")
    name = (req.name or "").strip()[:80] or f"Lab {time.strftime('%m-%d %H:%M')}"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(PROJECT_DIR, "outputs", "lab", stamp)
    roots = [os.path.join(DATA_ROOT, d["key"]) for d in chosen]
    names = [d["name"] for d in chosen]
    eval_sets = [d for d in evaluate.eval_datasets() if d["key"] == chosen[0]["key"]] + \
                [d for d in evaluate.eval_datasets() if d["key"] != chosen[0]["key"]]
    lab = S.lab = {"name": name, "phase": "training", "update": 0, "updates": req.updates, "points": [], "evals": [],
                   "started": time.time(), "datasets": [d["title"] for d in chosen], "model_id": None}

    def progress(ev):
        if ev["type"] == "step":
            u = ev["update"]
            if u != lab["update"]:
                lab["update"] = u
                if u % max(1, req.updates // 300) == 0:
                    lab["points"].append([u, round(ev["loss"], 4)])
                S.job.update(progress=u / req.updates, message=f"{name}: update {u:,} of {req.updates:,}")
        else:
            lab["evals"].append({"update": ev["step"] // ev["accum"], "val": round(ev["val"], 4)})
        return not S.stop_requested

    def job():
        S.stop_requested = False
        S.inference_cache = None  # make room
        r = ab_test.train_model("model", config, req.learning_rate, req.updates, roots if len(roots) > 1 else roots[0],
                                names, out_dir, S.dev, say=print, progress=progress, mix=req.mix,
                                description=name, platform="lab", warmup_frac=req.warmup_frac,
                                min_lr_frac=req.min_lr_frac, weight_decay=req.weight_decay, grad_clip=req.grad_clip)
        if r["stopped"]:
            lab["phase"] = "stopped"
            S.job.update(status="stopped", message=f"Stopped at update {r['updates_done']:,}. Nothing was saved.")
            return
        lab["phase"] = "evaluating"
        S.job.update(message=f"{name}: evaluating…", progress=1.0)
        r["options"] = {"n_experts": config.n_experts}
        ab_test.evaluate_variant(r, out_dir, names[0], S.dev, eval_sets, title="Lab", say=print, model_name=name)
        lab.update(phase="done", model_id=r.get("model_id"), best_val=r.get("best_val"))
        S.job["message"] = f"{name}: trained, evaluated and saved to the library."

    return start_job("lab", job)


IMPORT_DIRS = [PROJECT_DIR, os.path.expanduser("~/Downloads")]


@app.get("/api/lab/zips")
def lab_zips():
    """Results zips (from Colab, Kaggle or ab_test.py) in the project folder or Downloads, newest first."""
    out = []
    for d in IMPORT_DIRS:
        try:
            files = os.listdir(d)
        except OSError:  # missing, or macOS hasn't given this app access (e.g. Downloads)
            continue
        for f in files:
            if not (f.endswith(".zip") and (f.startswith("ab-") or f.startswith("tinystories-run-"))):
                continue
            path = os.path.join(d, f)
            stamp = f[3:-4] if f.startswith("ab-") else None
            out.append({"file": f, "folder": "project folder" if d == PROJECT_DIR else "Downloads", "path": path,
                        "bytes": os.path.getsize(path), "modified": os.path.getmtime(path),
                        "imported": bool(stamp) and os.path.isdir(os.path.join(PROJECT_DIR, "outputs", "ab", stamp))})
    return {"zips": sorted(out, key=lambda z: z["modified"], reverse=True)[:30]}


class ImportReq(BaseModel):
    path: str


@app.post("/api/lab/import")
def lab_import(req: ImportReq):
    """Import a results zip into the model library (what `python3 import_run.py <zip>` does)."""
    require_idle("import results")
    path = os.path.realpath(req.path)
    ok_dir = any(os.path.dirname(path) == os.path.realpath(d) for d in IMPORT_DIRS)
    name = os.path.basename(path)
    if not (ok_dir and name.endswith(".zip") and (name.startswith("ab-") or name.startswith("tinystories-run-")) and os.path.exists(path)):
        raise HTTPException(400, "Pick a results zip from the list.")
    import import_run

    def job():
        S.job["message"] = f"Importing {name}…"
        import_run.import_run(path)
        S.inference_cache = None
        S.job["message"] = f"Imported {name} into the model library."

    return start_job("import", job)


# ---------- static front end ----------

@app.middleware("http")
async def no_stale_frontend(request, call_next):
    """Make browsers recheck the page and its files, so a `git pull` shows up on the next reload."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Web front end for training the model step by step.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true", help="Don't open the browser automatically")
    args = ap.parse_args()
    url = f"http://{args.host}:{args.port}"
    print(f"\n  Tokens to Text → {url}\n  Device: {S.dev.device} ({S.dev.dtype}) on {S.chip}\n")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
