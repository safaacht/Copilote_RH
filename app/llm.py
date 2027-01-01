"""Contrat abstrait du LLM et implémentation Groq."""
import logging
from abc import ABC, abstractmethod

from langchain_groq import ChatGroq

from app import config

logger = logging.getLogger(__name__)


class LLMIndisponible(Exception):
    pass


class LLM(ABC):
    @abstractmethod
    def repondre(self, systeme: str, message: str) -> str: ...


class LLMGroq(LLM):
    def repondre(self, systeme: str, message: str) -> str:
        try:
            client = ChatGroq(model=config.MODELE_LLM, temperature=0,
                              api_key=config.GROQ_API_KEY)
            return client.invoke([("system", systeme), ("human", message)]).content
        except Exception as e:
            logger.error("Groq indisponible : %s", type(e).__name__)  # jamais la clé
            raise LLMIndisponible from None
