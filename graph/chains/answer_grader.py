from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_openrouter import ChatOpenRouter
from pydantic import BaseModel, Field

llm = ChatOpenRouter(model="x-ai/grok-4.1-fast", temperature=0)


class GradeAnswer(BaseModel):
    binary_score: bool = Field(
        description="Отвечает ли ответ на вопрос, да или нет"
    )


structured_llm_grader = llm.with_structured_output(GradeAnswer)

system = """Ты — проверяющий, оценивающий, отвечает ли ответ на вопрос / решает ли его проблему.\n 
Выставь бинарную оценку «да» или «нет». «Да» означает, что ответ решает вопрос."""

answer_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        (
            "human",
            "Вопрос пользователя: \n\n {question} \n\n LLM генерация {generation}",
        ),
    ]
)

answer_grader: RunnableSequence = answer_prompt | structured_llm_grader
