"""Interface de chat Gradio."""
import gradio as gr

from app import index, service
from app.llm import LLMGroq, LLMIndisponible
from app.recherche import etiquette


def formater(resultat: dict) -> str:
    texte = resultat["reponse"]
    if resultat["sources"]:
        lignes = []
        for s in resultat["sources"]:
            page = f", page {s['page']}" if s["page"] else ""
            lignes.append(f"- {s['document']}{page} (score {s['score']})")
        texte += "\n\n**Sources :**\n" + "\n".join(lignes)
    return texte


def discuter(message: str, historique) -> str:
    question = message.strip()
    if not 3 <= len(question) <= 500:
        return "La question doit contenir de 3 à 500 caractères."
    try:
        base = index.ouvrir(index.embeddings())
        return formater(service.repondre(question, base, LLMGroq()))
    except index.IndexIndisponible as e:
        return str(e)
    except LLMIndisponible:
        return "Le service de génération est indisponible."


demo = gr.ChatInterface(fn=discuter, title="Copilote RH — Atlas Digital")
