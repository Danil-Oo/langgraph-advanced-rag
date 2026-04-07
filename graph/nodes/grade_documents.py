from typing import Any

from graph.chains.retrieval_grader import retrieval_grader
from graph.state import GraphState


def grade_documents(state: GraphState) -> dict[str, Any]:
    """
    Определяет, релевантны ли найденные документы вопросу.
    Если какой-либо документ нерелевантен, устанавливается флаг для выполнения веб-поиска.

    Args:
        state (dict): Текущее состояние графа
    Returns:
        state (dict): Отфильтрованные нерелевантные документы и обновлённое состояние веб-поиска
    """

    print("---CHECK DOCUMENT RELEVANCE TO QUESTION---")
    question = state["question"]
    documents = state["documents"]

    filtered_docs = []
    web_search = False
    for d in documents:
        score = retrieval_grader.invoke(
            {"question": question, "document": d.page_content}
        )
        grade = score.binary_score
        if grade.lower() == "да":
            print("---GRADE: DOCUMENT RELEVANT---")
            filtered_docs.append(d)
        else:
            print("---GRADE: DOCUMENT NOT RELEVANT---")
            web_search = True
            continue

    return {
        "documents": filtered_docs,
        "question": question,
        "web_search": web_search,
    }
