from dotenv import load_dotenv

load_dotenv()

from pprint import pprint

from graph.chains.generation import generation_chain
from graph.chains.hallucination_grader import (
    GradeHullucinations,
    hallucination_grader_chain,
)
from graph.chains.retrieval_grader import GradeDocuments, retrieval_grader
from graph.chains.router import RouteQuery, question_router
from graph.chains.translater_to_english import translate_chain
from ingestion import retriever


def test_retrival_grader_answer_yes() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    doc_txt = docs[0].page_content

    res: GradeDocuments = retrieval_grader.invoke(
        {"question": question, "document": doc_txt}
    )

    assert res.binary_score == "да"


def test_retrival_grader_answer_no() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    doc_txt = docs[0].page_content

    res: GradeDocuments = retrieval_grader.invoke(
        {"question": "how to make pizza", "document": doc_txt}
    )

    assert res.binary_score == "нет"


def test_generation_chain() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    generation = generation_chain.invoke(
        {"context": docs, "question": question}
    )

    pprint(generation)


def test_translation_chain() -> None:
    question = "память агента"
    translate = translate_chain.invoke({"question": question})

    print(translate)


def test_hallucination_grader_answer_yes() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)

    generation = generation_chain.invoke(
        {"context": docs, "question": question}
    )
    res: GradeHullucinations = hallucination_grader_chain.invoke(
        {"documents": docs, "generation": generation}
    )

    assert res.binary_score


def test_hallucination_grader_answer_no() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)

    res: GradeHullucinations = hallucination_grader_chain.invoke(
        {
            "documents": docs,
            "generation": "Чтобы приготовить пиццу обязательно нужно купить вкусные ингридиенты.",
        }
    )

    assert not res.binary_score


def test_router_to_vectorstore() -> None:
    question = "agent memory"

    res: RouteQuery = question_router.invoke({"question": question})

    assert res.datasource == "vectorstore"


def test_router_to_web_search() -> None:
    question = "how to make pizza?"

    res: RouteQuery = question_router.invoke({"question": question})

    assert res.datasource == "web_search"
