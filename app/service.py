"""Pipeline RAG : recherche, refus, génération."""
from app import config, recherche

REFUS = "Je ne trouve pas cette information dans les documents RH d'Atlas Digital."
PROMPT = (config.RACINE / "prompts" / "systeme.txt").read_text(encoding="utf-8")


def repondre(question: str, base, llm, seuil: float | None = None) -> dict:
    seuil = config.SEUIL if seuil is None else seuil
    refus = {"reponse": REFUS, "refus": True, "sources": []}
    passages = recherche.chercher(base, question, seuil)
    if not passages:
        return refus  # aucun appel au LLM
    message = f"Passages :\n{recherche.contexte(passages)}\n\nQuestion : {question}"
    texte = llm.repondre(PROMPT, message)
    if REFUS.rstrip(".") in texte.replace("\u2019", "'"):
        return refus
    sources = [{"document": d.metadata["document"], "page": d.metadata.get("page"),
                "extrait": d.page_content[:200], "score": round(s, 3)}
               for d, s in passages]
    return {"reponse": texte, "refus": False, "sources": sources}
