# infra/remote.py (weights kept on Hugging Face, fetched on first use) against a fake Hub in a temporary folder: no
# network, no token.
import hashlib
import os
import shutil
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from infra import remote  # noqa: E402


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


class FakeHub:
    """A repository is a folder under root/<user>/<name>; the 'cache' is another folder."""

    def __init__(self, root, cache):
        self.root, self.cache, self.downloads = root, cache, 0

    def put(self, repo, path, data):
        p = os.path.join(self.root, repo, path)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").write(data)

    def list_repo_tree(self, repo, path_in_repo=None, recursive=True, expand=True):
        base = os.path.join(self.root, repo)
        out = []
        for d, _, fs in os.walk(base):
            for f in fs:
                rel = os.path.relpath(os.path.join(d, f), base)
                if path_in_repo and not rel.startswith(path_in_repo.rstrip("/") + "/"):
                    continue
                out.append(SimpleNamespace(path=rel, lfs=SimpleNamespace(sha256=_sha(os.path.join(d, f)))))
        return out

    def repo_info(self, repo):
        return SimpleNamespace(sha="rev1")

    def download(self, repo, path, revision=None):
        self.downloads += 1
        dst = os.path.join(self.cache, repo, path)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(self.root, repo, path), dst)
        return dst


@pytest.fixture
def hub(tmp_path, monkeypatch):
    h = FakeHub(str(tmp_path / "hub"), str(tmp_path / "cache"))
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: h)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", h.download)
    monkeypatch.setattr(remote, "BIG", 10)
    return h


def _model(tmp_path, data=b"weights" * 10):
    d = tmp_path / "models" / "m1"
    d.mkdir(parents=True)
    (d / "best_model_params.pt").write_bytes(data)
    (d / "meta.json").write_text("{}")
    return str(d)


def test_offload_fetch_free_round_trip(tmp_path, hub):
    d = _model(tmp_path)
    w = os.path.join(d, "best_model_params.pt")
    hub.put("me/base", "best_model_params.pt", b"weights" * 10)
    freed = remote.offload(d, "me/base", say=lambda *_: None)
    assert freed == 70 and not os.path.exists(w)
    assert remote.has(w) and not remote.is_local(w)
    assert os.path.exists(os.path.join(d, "meta.json"))                # the small files stay

    assert remote.fetch(w, say=None) == w and open(w, "rb").read() == b"weights" * 10
    remote.fetch(w, say=None)
    assert hub.downloads == 1                                            # second call: already on disk

    assert remote.free(d, say=None) == 70
    assert not os.path.lexists(w) and remote.has(w)
    remote.fetch(w, say=None)                                            # comes back after free
    assert open(w, "rb").read() == b"weights" * 10 and hub.downloads == 2


def test_offload_keeps_files_the_hub_does_not_match(tmp_path, hub):
    d = _model(tmp_path)
    hub.put("me/base", "best_model_params.pt", b"something else entirely")
    assert remote.offload(d, "me/base", say=lambda *_: None) == 0
    assert os.path.exists(os.path.join(d, "best_model_params.pt"))
    assert remote.read_index(d) == {}


def test_offload_with_prefix_and_dry_run(tmp_path, hub):
    d = _model(tmp_path)
    hub.put("me/archive", "models/m1/best_model_params.pt", b"weights" * 10)
    assert remote.offload(d, "me/archive", prefix="models/m1", say=lambda *_: None, dry=True) == 70
    assert os.path.exists(os.path.join(d, "best_model_params.pt")) and remote.read_index(d) == {}
    remote.offload(d, "me/archive", prefix="models/m1", say=lambda *_: None)
    assert remote.read_index(d)["best_model_params.pt"]["path"] == "models/m1/best_model_params.pt"


def test_fetch_rejects_a_changed_file(tmp_path, hub):
    d = _model(tmp_path)
    w = os.path.join(d, "best_model_params.pt")
    hub.put("me/base", "best_model_params.pt", b"weights" * 10)
    remote.offload(d, "me/base", say=lambda *_: None)
    hub.put("me/base", "best_model_params.pt", b"tampered!" * 10)
    with pytest.raises(RuntimeError):
        remote.fetch(w, say=None)


def test_unknown_files_are_left_alone(tmp_path, hub):
    p = str(tmp_path / "nothing.pt")
    assert not remote.has(p) and remote.fetch(p, say=None) == p and hub.downloads == 0
