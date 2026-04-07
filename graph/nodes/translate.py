from typing import Any

from graph.chains.translater_to_english import translate_chain
from graph.state import GraphState


def translate(state: GraphState) -> dict[str, Any]:
    print("---TRANSLATE---")
    question = state["question"]

    translate = translate_chain.invoke({"question": question})

    return {"question": translate}
