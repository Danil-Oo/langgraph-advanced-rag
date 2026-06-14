# from langchain import hub
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openrouter import ChatOpenRouter

llm = ChatOpenRouter(model="x-ai/grok-4.1-fast", temperature=0)
# llm = ChatOpenRouter(model="openai/gpt-5.1-chat", temperature=0)
# prompt = hub.pull("rlm/rag-prompt")
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Ты ассистент для выполнения задач вопросно-ответного характера.",
        ),
        (
            "user",
            "Используй следующие фрагменты извлечённого контекста, чтобы ответить на вопрос. "
            "Если не знаешь ответа, просто скажи, что не знаешь. "
            "Отвечай максимум тремя предложениями и будь краток.\n\n"
            "Вопрос (на английском): {question}\n"
            "Контекст (на английском): {context}\n\n"
            "Важно: итоговый ответ дай на русском языке.\n"
            "Ответ:",
        ),
    ]
)

# generation_chain = prompt | llm | StrOutputParser()
from langchain_core.prompts import PromptTemplate

pirate_prompt_template = PromptTemplate.from_template(
    template="используй {text} и ответь как пират."
)

generation_chain = (
    prompt
    | llm
    | StrOutputParser()
    | pirate_prompt_template
    | llm
    | StrOutputParser()
)
