import os
import sys
import tarfile
import urllib.request
from pathlib import Path

SNAPSHOT_VERSION = "data-v2.0.0"
SNAPSHOT_URL = (
    f"https://github.com/Carlos-Lazo/it-shell/releases/download/"
    f"{SNAPSHOT_VERSION}/it-shell-snapshot-v2.tar.gz"
)
CACHE_BASE = Path(os.environ.get("IT_SHELL_DATA_DIR", Path.home() / ".cache" / "it-shell"))
SNAPSHOT_DIR = CACHE_BASE / "it-shell-snapshot-v2"


def ensure_snapshot() -> tuple[Path, Path, Path]:
    """Devuelve (index_path, aliases_path, corpus_path), descargando si falta."""
    index_path = SNAPSHOT_DIR / "sbert" / "all-mpnet-base-v2" / "index.faiss"
    aliases_path = SNAPSHOT_DIR / "sbert" / "all-mpnet-base-v2" / "aliases.npy"
    corpus_path = SNAPSHOT_DIR / "corpus"

    if index_path.is_file() and aliases_path.is_file() and corpus_path.is_dir():
        return index_path, aliases_path, corpus_path

    CACHE_BASE.mkdir(parents=True, exist_ok=True)
    tar_path = CACHE_BASE / f"snapshot-{SNAPSHOT_VERSION}.tar.gz"

    # Crítico en MCP stdio: todo mensaje informativo va a stderr, nunca a stdout
    print(f"[it-shell] Descargando snapshot ({SNAPSHOT_VERSION})...", file=sys.stderr, flush=True)
    urllib.request.urlretrieve(SNAPSHOT_URL, tar_path)

    print("[it-shell] Extrayendo snapshot...", file=sys.stderr, flush=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(path=CACHE_BASE, filter="data")
        else:
            base = CACHE_BASE.resolve()
            for member in tar.getmembers():
                dest = (CACHE_BASE / member.name).resolve()
                if member.isdev() or not dest.is_relative_to(base):
                    raise ValueError(f"Entrada no permitida en el snapshot: {member.name}")
                if member.issym() or member.islnk():
                    link_base = dest.parent if member.issym() else CACHE_BASE
                    link_dest = (link_base / member.linkname).resolve()
                    if not link_dest.is_relative_to(base):
                        raise ValueError(f"Enlace no permitido en el snapshot: {member.name}")
            tar.extractall(path=CACHE_BASE)

    tar_path.unlink(missing_ok=True)

    if not (index_path.is_file() and aliases_path.is_file() and corpus_path.is_dir()):
        raise FileNotFoundError(
            f"El snapshot extraído en {SNAPSHOT_DIR} no tiene la estructura esperada."
        )
    print("[it-shell] Snapshot listo.", file=sys.stderr, flush=True)
    
    return index_path, aliases_path, corpus_path