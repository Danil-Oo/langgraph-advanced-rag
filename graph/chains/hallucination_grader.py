from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_openrouter import ChatOpenRouter
from pydantic import BaseModel, Field

llm = ChatOpenRouter(model="x-ai/grok-4.1-fast", temperature=0)


class GradeHullucinations(BaseModel):
    """Бинарная оценка того, есть ли галлюцинации в сгенерированном ответе."""

    binary_score: bool = Field(
        description="Ответ основан на фактах, да или нет"
    )


strtuctured_llm_grader = llm.with_structured_output(GradeHullucinations)

system = """Ты — проверяющий, оценивающий, основывается ли результат, сгенерированный LLM, на наборе извлечённых фактов / подтверждается ли ими.\n  
Выставь бинарную оценку «да» или «нет». «Да» означает, что ответ основывается на данном наборе фактов / подтверждается им."""

hallucination_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        (
            "human",
            "Набор фактов: \n\n {documents} \n\n LLM генерация: {generation}",
        ),
    ]
)

hallucination_grader_chain: RunnableSequence = (
    hallucination_prompt | strtuctured_llm_grader
)
