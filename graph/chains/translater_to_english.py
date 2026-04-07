from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openrouter import ChatOpenRouter

llm = ChatOpenRouter(model="x-ai/grok-4.1-fast", temperature=0)
# llm = ChatOpenRouter(model="openai/gpt-5.1-chat", temperature=0)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Ты - переводчик с русского на английский, который хорошо "
            "разбирается в специфике LLM и LLM-агентов.",
        ),
        (
            "user",
            "Используй вопрос на русском, представленный ниже, чтобы "
            "перевести его на английский язык, учти, что потом данный вопрос "
            "будет использоваться внутри RAG-системы, поэтому ответ должен "
            "быть качественным.\n"
            "Вопрос (на русском): {question}\n"
            "Ответ (на английском):",
        ),
    ]
)

translate_chain = prompt | llm | StrOutputParser()
