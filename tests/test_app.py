import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding

from app import config, index, ingestion
from app.llm import LLM, LLMIndisponible
from app.main import app, get_base, get_llm


class FauxLLM(LLM):
    def __init__(self, panne=False):
        self.panne, self.appels = panne, 0

    def repondre(self, systeme, message):
        self.appels += 1
        if self.panne:
            raise LLMIndisponible
        return "Réponse [a.md]"


class FaussePage:
    def extract_text(self):
        return "Atlas Digital – Test – Document interne Page 1\n1. Badge\nLe badge coûte 100 dirhams."


class FauxPdf:
    def __init__(self, chemin):
        self.pages = [FaussePage()]


@pytest.fixture
def docs(tmp_path, monkeypatch):
    (tmp_path / "a.md").write_text("## 1. Badge\n\nLe badge coûte 100 dirhams.", encoding="utf-8")
    (tmp_path / "b.pdf").write_bytes(b"")
    monkeypatch.setattr(ingestion, "PdfReader", FauxPdf)
    return ingestion.charger(tmp_path)


@pytest.fixture
def client(docs, tmp_path):
    emb = DeterministicFakeEmbedding(size=32)
    dossier = tmp_path / "index"
    index.construire(ingestion.decouper(docs, 500), emb, dossier)
    app.dependency_overrides[get_base] = lambda: index.ouvrir(emb, dossier)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_metadonnees_du_decoupage(docs):
    morceaux = ingestion.decouper(docs, 500)
    for m in morceaux:
        assert m.metadata["document"] in ("a.md", "b.pdf")
        if m.metadata["document"] == "b.pdf":
            assert m.metadata["page"] == 1
            assert "Document interne" not in m.page_content
        else:
            assert "page" not in m.metadata


def test_refus_sans_appel_au_llm(client, monkeypatch):
    llm = FauxLLM()
    app.dependency_overrides[get_llm] = lambda: llm
    monkeypatch.setattr(config, "SEUIL", 1.01)
    r = client.post("/questions", json={"question": "Quel est le menu ?"})
    assert r.json()["refus"] is True
    assert r.json()["sources"] == []
    assert llm.appels == 0


def test_question_vide(client):
    app.dependency_overrides[get_llm] = lambda: FauxLLM()
    r = client.post("/questions", json={"question": "   "})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "requete_invalide"


def test_panne_du_llm(client, monkeypatch):
    app.dependency_overrides[get_llm] = lambda: FauxLLM(panne=True)
    monkeypatch.setattr(config, "SEUIL", -10)
    r = client.post("/questions", json={"question": "Le badge ?"})
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "llm_indisponible"
