"""Réglages de l'application, lus dans .env (valeurs par défaut sinon)."""
import os
from pathlib import Path

from dotenv import load_dotenv

RACINE = Path(__file__).resolve().parent.parent
load_dotenv(RACINE / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
MODELE_LLM = os.getenv("MODELE_LLM", "openai/gpt-oss-20b")
MODELE_EMBEDDINGS = os.getenv(
    "MODELE_EMBEDDINGS", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
SEUIL = float(os.getenv("SEUIL", "0.35"))
TAILLE = int(os.getenv("TAILLE", "500"))
CHEVAUCHEMENT = 50
DOSSIER_DATA = RACINE / "data"
DOSSIER_INDEX = RACINE / "chroma_db"
COLLECTION = "copilote_rh"
