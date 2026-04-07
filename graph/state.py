from typing import TypedDict


class GraphState(TypedDict):
    """Представляет состояние (state) нашего графа.

    Attributes:
        question: вопрос
        generation: LLM-генерация
        web-seatch: использовать ли поиск
        documents: список документов
    """

    question: str
    generation: str
    web_search: bool
    documents: list[str]
