"""Embeddings et base vectorielle Chroma."""
from functools import lru_cache

from langchain_chroma import Chroma

from app import config


class IndexIndisponible(Exception):
    pass


@lru_cache
def embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=config.MODELE_EMBEDDINGS,
                                 encode_kwargs={"normalize_embeddings": True})


def _base(emb, dossier):
    return Chroma(collection_name=config.COLLECTION, embedding_function=emb,
                  persist_directory=str(dossier),
                  collection_metadata={"hnsw:space": "cosine"})


def construire(morceaux, emb, dossier=config.DOSSIER_INDEX) -> int:
    """Reconstruit l'index à zéro (aucun doublon)."""
    _base(emb, dossier).delete_collection()
    base = _base(emb, dossier)
    base.add_documents(morceaux)
    return len(base.get()["ids"])


def ouvrir(emb, dossier=config.DOSSIER_INDEX):
    if not dossier.exists():
        raise IndexIndisponible("Index absent : lancez python -m app.indexer")
    base = _base(emb, dossier)
    if not base.get(limit=1)["ids"]:
        raise IndexIndisponible("Index vide : lancez python -m app.indexer")
    return base
