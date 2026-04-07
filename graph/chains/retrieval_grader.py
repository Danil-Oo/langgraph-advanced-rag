from langchain_core.prompts import ChatPromptTemplate
from langchain_openrouter import ChatOpenRouter
from pydantic import BaseModel, Field

llm = ChatOpenRouter(model="x-ai/grok-4.1-fast", temperature=0)
# llm = ChatOpenRouter(model="openai/gpt-5.1-chat", temperature=0)


class GradeDocuments(BaseModel):
    """Бинарная оценка релевантности по извлеченным документам."""

    binary_score: str = Field(
        description="Документы релевантны к вопросу, 'да' или 'нет'"
    )


structured_llm_grader = llm.with_structured_output(GradeDocuments)

system = """
Ты — оценщик, определяющий релевантность найденного документа вопросу пользователя.\n
Если документ содержит ключевое слово(а) или смысловое содержание, связанное с вопросом, оцени его как релевантный.\n
Выдай бинарную оценку да или нет, чтобы указать, является ли документ релевантным вопросу.
"""

grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        (
            "human",
            "Извлеченный документ: \n\n {document} \n\n Вопрос пользователя: {question}",
        ),
    ]
)

retrieval_grader = grade_prompt | structured_llm_grader
