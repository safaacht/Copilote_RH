"""Lecture, nettoyage et découpage des documents."""
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pypdf import PdfReader

PIED = re.compile(r"^Atlas Digital – .* – Document interne Page \d+[ \t]*$", re.MULTILINE)
TITRE = re.compile(r"(?m)^(?=Article \d+ – |\d{1,2}\. [A-ZÀ-Ü])")


def nettoyer(texte: str) -> str:
    texte = PIED.sub("", texte)
    texte = re.sub("[\uf0b7\uf0a7\u2022]", "-", texte)
    texte = re.sub(r"[ \t]+", " ", texte)
    texte = re.sub(r" ?\n ?", "\n", texte)
    return re.sub(r"\n{3,}", "\n\n", texte).strip()


def charger(dossier: Path) -> list[Document]:
    docs = []
    for f in sorted(dossier.rglob("*.pdf")):
        for numero, page in enumerate(PdfReader(f).pages, start=1):
            docs.append(Document(page_content=nettoyer(page.extract_text()),
                                 metadata={"document": f.name, "page": numero}))
    for f in sorted(dossier.rglob("*.md")):
        docs.append(Document(page_content=nettoyer(f.read_text(encoding="utf-8-sig")),
                             metadata={"document": f.name}))
    return docs


def decouper(docs: list[Document], taille: int, chevauchement: int = 50) -> list[Document]:
    md = MarkdownHeaderTextSplitter([("#", "h1"), ("##", "h2"), ("###", "h3")],
                                    strip_headers=False)
    sections = []
    for d in docs:
        if d.metadata["document"].endswith(".md"):
            textes = [s.page_content for s in md.split_text(d.page_content)]
        else:
            textes = TITRE.split(d.page_content)
        sections += [Document(page_content=t.strip(), metadata=dict(d.metadata))
                     for t in textes if t.strip()]
    splitter = RecursiveCharacterTextSplitter(chunk_size=taille, chunk_overlap=chevauchement)
    return splitter.split_documents(sections)
