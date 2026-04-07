from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_openrouter import ChatOpenRouter
from pydantic import BaseModel, Field


class RouteQuery(BaseModel):
    """Направляет запрос пользователя в наиболее релевантный источник данных"""

    datasource: Literal["vectorstore", "web_search"] = Field(
        ...,
        description=(
            "Выбирает куда направить полученный вопрос пользователя: "
            "в поиск по интернету (web_search) или в векторную базу "
            "данных (vectorstore)."
        ),
    )


llm = ChatOpenRouter(model="x-ai/grok-4.1-fast", temperature=0)
structured_llm_router = llm.with_structured_output(RouteQuery)

system = """Ты специалист по маршрутизации пользовательского вопроса в векторное хранилище или веб-поиск.
Векторное хранилище содержит документы, связанные с агентами, промпт-инжинирингом и состязательными атаками.
Используй векторное хранилище для вопросов на эти темы. Во всех остальных случаях используй веб-поиск."""

route_prompt = ChatPromptTemplate.from_messages(
    [("system", system), ("human", "{question}")]
)

question_router = route_prompt | structured_llm_router
