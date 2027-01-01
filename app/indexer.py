"""Commande : python -m app.indexer"""
from app import config, index, ingestion


def main():
    docs = ingestion.charger(config.DOSSIER_DATA)
    if not docs:
        raise SystemExit(f"Aucun document dans {config.DOSSIER_DATA}")
    morceaux = ingestion.decouper(docs, config.TAILLE, config.CHEVAUCHEMENT)
    total = index.construire(morceaux, index.embeddings())
    print(f"{len(docs)} documents, {total} morceaux indexés")


if __name__ == "__main__":
    main()
