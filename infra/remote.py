# Weights that live on Hugging Face and come down on first use, so the Mac keeps only the small files of each model.
#
# A model folder (models/<id>, diffusion_models/runs/<run>, outputs/..., exports/...) keeps its configs, evals and
# plots. Its big files are listed in remote.json instead:
#
#   {"best_model_params.pt": {"repo": "aramkris/fineweb-edu-124m-base", "path": "best_model_params.pt",
#                             "sha256": "...", "size": 494252749}}
#
# The first time a script or the app loads the model, fetch() downloads the file into the Hugging Face cache
# (~/.cache/huggingface), checks its SHA-256 and links it into the folder, so every path in the code keeps working.
# free() removes the downloaded copies again; the folder stays listed everywhere.
#
#   python3 -m infra.remote status                 # every offloaded file: on disk or only on Hugging Face
#   python3 -m infra.remote offload <folder> <repo> [--prefix models/<id>]   # verify against the Hub, then delete
#   python3 -m infra.remote fetch <folder>         # bring a folder's weights down now
#   python3 -m infra.remote free [<folder> ...]    # delete downloaded weights (all folders if none given)
#
# Private repositories (the archive) need a Hugging Face token: HF_TOKEN or `hf auth login`.
import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX = "remote.json"
BIG = 10_000_000          # files from this size up are offloaded
EXTS = (".pt", ".safetensors", ".gguf", ".bin", ".zip")
SCAN = ("models", os.path.join("diffusion_models", "runs"), "outputs", "exports", "checkpoints", "data")


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_index(folder):
    p = os.path.join(folder, INDEX)
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)


def write_index(folder, index):
    with open(os.path.join(folder, INDEX), "w") as f:
        json.dump(index, f, indent=2, sort_keys=True)
        f.write("\n")


def _entry(path):
    folder, name = os.path.split(os.path.abspath(path))
    return read_index(folder).get(name)


def has(path):
    """True if the file is on disk or can be fetched from Hugging Face (use instead of os.path.exists for weights)."""
    return os.path.exists(path) or _entry(path) is not None


def is_local(path):
    return os.path.exists(path)


def fetch(path, say=print):
    """Make sure `path` is on disk: download it from Hugging Face if its folder lists it in remote.json. Returns path."""
    if os.path.exists(path):
        return path
    e = _entry(path)
    if e is None:
        return path                       # not ours to fetch: let the caller fail as before
    from huggingface_hub import hf_hub_download
    if say:
        say(f"Downloading {os.path.relpath(path, ROOT)} from huggingface.co/{e['repo']} ({e['size'] / 1e6:.0f} MB)...")
    cached = hf_hub_download(e["repo"], e["path"], revision=e.get("revision"))
    real = os.path.realpath(cached)
    if e.get("sha256") and sha256(real) != e["sha256"]:
        raise RuntimeError(f"{e['repo']}/{e['path']}: checksum does not match remote.json")
    if os.path.lexists(path):             # a link left behind after free(): replace it
        os.remove(path)
    os.symlink(real, path)
    return path


def fetch_folder(folder, say=print):
    for name in read_index(folder):
        fetch(os.path.join(folder, name), say)


def free(folder, say=print):
    """Delete the downloaded copies of a folder's offloaded files (the Hub copy and remote.json stay). Bytes freed."""
    n = 0
    for name in read_index(folder):
        p = os.path.join(folder, name)
        if os.path.islink(p):
            real = os.path.realpath(p)
            if os.path.exists(real):
                n += os.path.getsize(real)
                os.remove(real)
            os.remove(p)
        elif os.path.exists(p):           # a plain file next to an index entry: same bytes are on the Hub
            n += os.path.getsize(p)
            os.remove(p)
    if n and say:
        say(f"freed {n / 1e6:.0f} MB in {os.path.relpath(folder, ROOT)}")
    return n


def big_files(folder):
    out = []
    for d, dirs, files in os.walk(folder):
        dirs[:] = [x for x in dirs if not x.startswith(".") and x != "__pycache__"]
        for f in files:
            p = os.path.join(d, f)
            if f.endswith(EXTS) and not os.path.islink(p) and os.path.getsize(p) >= BIG:
                out.append(os.path.relpath(p, folder))
    return sorted(out)


def offload(folder, repo, prefix="", say=print, dry=False):
    """Check each big file of `folder` against `repo` (at `prefix`/<name>) by SHA-256; if it matches, list it in
    remote.json and delete the local copy. Files in subfolders are skipped (offload the subfolder itself)."""
    from huggingface_hub import HfApi
    api = HfApi()
    remote = {f.path: f for f in api.list_repo_tree(repo, path_in_repo=prefix or None, recursive=True, expand=True)
              if getattr(f, "lfs", None)}
    rev = api.repo_info(repo).sha
    index = read_index(folder)
    freed = 0
    for rel in big_files(folder):
        if os.sep in rel:
            continue
        path = os.path.join(folder, rel)
        target = f"{prefix.rstrip('/')}/{rel}" if prefix else rel
        f = remote.get(target)
        h = sha256(path)
        if f is None or f.lfs.sha256 != h:
            say(f"SKIP {os.path.relpath(path, ROOT)}: no matching file at {repo}/{target}")
            continue
        index[rel] = {"repo": repo, "path": target, "sha256": h, "size": os.path.getsize(path), "revision": rev}
        freed += os.path.getsize(path)
        if not dry:
            write_index(folder, index)
            os.remove(path)
        say(f"{'would offload' if dry else 'offloaded'} {os.path.relpath(path, ROOT)} -> {repo}/{target}")
    return freed


def folders():
    out = []
    for base in SCAN:
        b = os.path.join(ROOT, base)
        for d, dirs, files in os.walk(b) if os.path.isdir(b) else ():
            dirs[:] = [x for x in dirs if not x.startswith(".") and x != "__pycache__"]
            if INDEX in files:
                out.append(d)
    return sorted(out)


def status(say=print):
    for d in folders():
        for name, e in sorted(read_index(d).items()):
            p = os.path.join(d, name)
            where = "on disk" if os.path.exists(p) else "on HF only"
            say(f"{where:11} {e['size'] / 1e6:6.0f} MB  {os.path.relpath(p, ROOT)}  <- {e['repo']}/{e['path']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    o = sub.add_parser("offload"); o.add_argument("folder"); o.add_argument("repo"); o.add_argument("--prefix", default="")
    o.add_argument("--dry-run", action="store_true")
    f = sub.add_parser("fetch"); f.add_argument("folders", nargs="+")
    r = sub.add_parser("free"); r.add_argument("folders", nargs="*")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        status()
    elif a.cmd == "offload":
        n = offload(os.path.abspath(a.folder), a.repo, a.prefix, dry=a.dry_run)
        print(f"{'would free' if a.dry_run else 'freed'} {n / 1e6:.0f} MB")
    elif a.cmd == "fetch":
        for d in a.folders:
            fetch_folder(os.path.abspath(d))
    elif a.cmd == "free":
        n = sum(free(os.path.abspath(d)) for d in (a.folders or folders()))
        print(f"freed {n / 1e6:.0f} MB in all")


if __name__ == "__main__":
    sys.exit(main())
