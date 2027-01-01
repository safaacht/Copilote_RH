"""Recherche des passages et construction du contexte."""


def chercher(base, question: str, seuil: float, k: int = 4):
    trouves = base.similarity_search_with_relevance_scores(question, k=k)
    return [(d, s) for d, s in trouves if s >= seuil]


def etiquette(d) -> str:
    page = d.metadata.get("page")
    nom = d.metadata["document"]
    return f"[{nom}, page {page}]" if page else f"[{nom}]"


def contexte(passages) -> str:
    return "\n\n".join(f"{etiquette(d)}\n{d.page_content}" for d, _ in passages)
