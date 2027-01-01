"""API FastAPI."""
from typing import Annotated

import gradio as gr

from fastapi import Depends, FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints
from starlette.exceptions import HTTPException

from app import index, service
from app.interface import demo
from app.llm import LLM, LLMGroq, LLMIndisponible

app = FastAPI(title="Copilote RH")


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True,
                                               min_length=3, max_length=500)]


def get_base():
    return index.ouvrir(index.embeddings())


def get_llm() -> LLM:
    return LLMGroq()


def erreur(statut: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=statut,
                        content={"error": {"code": code, "message": message}})


@app.exception_handler(RequestValidationError)
def question_invalide(request, exc):
    return erreur(422, "requete_invalide", "La question doit contenir de 3 à 500 caractères.")


@app.exception_handler(HTTPException)
def erreur_http(request, exc):
    return erreur(exc.status_code, "erreur_http", str(exc.detail))


@app.exception_handler(LLMIndisponible)
def llm_en_panne(request, exc):
    return erreur(503, "llm_indisponible", "Le service de génération est indisponible.")


@app.exception_handler(index.IndexIndisponible)
def index_en_panne(request, exc):
    return erreur(503, "index_indisponible", str(exc))


@app.post("/questions")
def poser_question(q: Question, base=Depends(get_base), llm: LLM = Depends(get_llm)):
    return service.repondre(q.question, base, llm)


@app.get("/sante")
def sante(base=Depends(get_base)):
    return {"morceaux": len(base.get()["ids"])}


# Interface de chat sur /chat (montée après les routes de l'API)
app = gr.mount_gradio_app(app, demo, path="/chat")
