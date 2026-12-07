
"""Prepare policy documents for retrieval."""

from pathlib import Path
import sys
import re
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_FOLDER))

import mock_llm
from llm_client import call_llm

SIMILARITY_THRESHOLD = 0.31885
POLICY_FOLDER = PROJECT_FOLDER / "data" / "policies"


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks using the specified size and overlap."""
    chunks = []
    start = 0

    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap

    return chunks


# Read the five supplied policy documents and count their chunks.
total_chunks = 0

for policy_file in sorted(POLICY_FOLDER.glob("*.txt")):
    text = policy_file.read_text(encoding="utf-8")
    chunks = chunk_text(text)
    total_chunks += len(chunks)

    print(policy_file.name, ":", len(chunks), "chunks")

print("\nTotal chunks:", total_chunks)


# Create an in-memory ChromaDB client.
client = chromadb.Client()

# Load the required embedding model.
embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# Create a collection using cosine distance.
collection = client.create_collection(
    name="tataplay_policies",
    metadata={"hnsw:space": "cosine"},
    embedding_function=embedding_function
)

# Prepare policy chunks, IDs and metadata.
documents = []
ids = []
metadatas = []

for policy_file in sorted(POLICY_FOLDER.glob("*.txt")):
    text = policy_file.read_text(encoding="utf-8")
    chunks = chunk_text(text)

    for chunk_number, chunk in enumerate(chunks):
        documents.append(chunk)
        ids.append(f"{policy_file.stem}_{chunk_number}")
        metadatas.append({
            "source": policy_file.name,
            "chunk": chunk_number
        })

# Add the policy chunks to ChromaDB.
collection.add(
    ids=ids,
    documents=documents,
    metadatas=metadatas
)

print("Documents added:", collection.count())


def retrieve(query, k=3):
    """Retrieve the most relevant policy chunks for a question."""
    results = collection.query(
        query_texts=[query],
        n_results=k
    )

    retrieved_chunks = []

    for i in range(len(results["documents"][0])):
        retrieved_chunks.append({
            "source": results["metadatas"][0][i]["source"],
            "similarity": 1 - results["distances"][0][i],
            "text": results["documents"][0][i]
        })

    return retrieved_chunks


def answer(question):
    """Answer a policy question using retrieved context and a similarity threshold."""
    retrieved = retrieve(question, k=3)

    sources = [item["source"] for item in retrieved]

    if retrieved[0]["similarity"] < SIMILARITY_THRESHOLD:
        return "I don't have enough information to answer that.", sources

    context = ""

    for item in retrieved:
        context += (
            f"[{item['source']}]\n"
            f"{item['text']}\n\n"
        )

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. Answer using only the supplied policy context. "
                "If the answer is not available in the context, say that you do "
                "not have enough information to answer."
            )
        },
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{context}"
                f"QUESTION:\n{question}"
            )
        }
    ]

    response = call_llm(messages)

    return response, sources


if __name__ == "__main__":

    # Load the supplied policy evaluation questions.
    policy_eval = pd.read_csv(
        PROJECT_FOLDER / "data" / "raw" / "policy_eval.csv"
    )

    # Test retrieval with the first supplied evaluation question.
    test_question = policy_eval.iloc[0]["question"]

    print("\nTest question:", test_question)

    for result in retrieve(test_question):
        print("\nSource:", result["source"])
        print("Similarity:", round(result["similarity"], 3))
        print("Text:", result["text"])

    # Evaluate retrieval using all 16 supplied questions.
    evaluation_results = []

    for _, row in policy_eval.iterrows():
        retrieved = retrieve(row["question"], k=3)

        top1_source = retrieved[0]["source"]
        expected_file = row["expected_file"]

        hit_at_3 = expected_file in [
            result["source"] for result in retrieved
        ]

        evaluation_results.append({
            "question": row["question"],
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": retrieved[0]["similarity"],
            "hit_at_3": hit_at_3
        })

    evaluation_df = pd.DataFrame(evaluation_results)

    answerable = evaluation_df[
        evaluation_df["expected_file"].notna()
        & (evaluation_df["expected_file"] != "")
    ]

    unanswerable = evaluation_df[
        evaluation_df["expected_file"].isna()
        | (evaluation_df["expected_file"] == "")
    ]

    print("\nRetrieval evaluation results:")
    print("Total questions:", len(evaluation_df))
    print("Top 1 correct:", (
        answerable["top1_source"] == answerable["expected_file"]
    ).sum(), "/", len(answerable))
    print("Top 3 correct:", answerable["hit_at_3"].sum(), "/", len(answerable))

    print("\nAnswerable question similarity:")
    print(answerable["top1_similarity"].describe())

    print("\nUnanswerable question similarity:")
    print(unanswerable["top1_similarity"].describe())

    # Test the policy answer function.
    mock_llm.reset()

    answerable_question = policy_eval.iloc[0]["question"]

    unanswerable_question = policy_eval.loc[
        policy_eval["expected_file"].isna()
        | (policy_eval["expected_file"] == ""),
        "question"
    ].iloc[0]

    print("\nANSWERABLE QUESTION:")
    print(answerable_question)
    print(answer(answerable_question))

    print("\nUNANSWERABLE QUESTION:")
    print(unanswerable_question)
    print(answer(unanswerable_question))

    # Evaluate grounded and ungrounded answers for all 16 questions.
    rag_results = []

    for _, row in policy_eval.iterrows():
        question = row["question"]

        grounded_answer, sources = answer(question)
        retrieved = retrieve(question, k=3)

        ungrounded_messages = [
            {
                "role": "system",
                "content": "POLICY ASSISTANT. Answer the question."
            },
            {
                "role": "user",
                "content": question
            }
        ]

        ungrounded_answer = call_llm(ungrounded_messages)

        rag_results.append({
            "question": question,
            "expected_file": row["expected_file"],
            "top1_source": retrieved[0]["source"],
            "top1_similarity": retrieved[0]["similarity"],
            "hit_at_3": (
                row["expected_file"] in [
                    item["source"] for item in retrieved
                ]
                if pd.notna(row["expected_file"])
                else False
            ),
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer
        })

    rag_df = pd.DataFrame(rag_results)

    output_folder = PROJECT_FOLDER / "outputs"
    output_folder.mkdir(exist_ok=True)

    rag_df.to_csv(output_folder / "rag_eval.csv", index=False)

    print("\nRAG evaluation saved to outputs/rag_eval.csv")
    print("Total questions:", len(rag_df))
    print("Grounded answers:")
    print(rag_df["grounded_answer"].value_counts().head(10))
    print("\nUngrounded answers:")
    print(rag_df["ungrounded_answer"].value_counts().head(10))

    # Compare retrieval with a simple keyword-based baseline.
    keyword_results = []

    stop_words = set(mock_llm.STOP)
    policy_documents = {}

    for policy_file in sorted(POLICY_FOLDER.glob("*.txt")):
        text = policy_file.read_text(encoding="utf-8").lower()
        policy_documents[policy_file.name] = set(
            re.findall(r"[a-z]+", text)
        ) - stop_words

    for _, row in policy_eval.iterrows():
        question_words = set(
            re.findall(r"[a-z]+", row["question"].lower())
        ) - stop_words

        scores = {}

        for filename, document_words in policy_documents.items():
            scores[filename] = len(question_words & document_words)

        best_file = sorted(
            scores,
            key=lambda filename: (-scores[filename], filename)
        )[0]

        keyword_results.append({
            "question": row["question"],
            "expected_file": row["expected_file"],
            "keyword_top1": best_file
        })

    keyword_df = pd.DataFrame(keyword_results)

    keyword_answerable = keyword_df[
        keyword_df["expected_file"].notna()
        & (keyword_df["expected_file"] != "")
    ]

    keyword_correct = (
        keyword_answerable["keyword_top1"]
        == keyword_answerable["expected_file"]
    ).sum()

    print("\nKeyword baseline results:")
    print("Correct:", keyword_correct, "/", len(keyword_answerable))
    print(
        "Accuracy:",
        round(keyword_correct / len(keyword_answerable) * 100, 2),
        "%"
    )

    # Identify the unanswerable question closest to the threshold.
    closest_unanswerable = evaluation_df[
        evaluation_df["expected_file"].isna()
        | (evaluation_df["expected_file"] == "")
    ].sort_values(
        "top1_similarity",
        ascending=False
    ).iloc[0]

    print("\nClosest unanswerable question:")
    print("Question:", closest_unanswerable["question"])
    print("Retrieved policy:", closest_unanswerable["top1_source"])
    print("Similarity:", round(closest_unanswerable["top1_similarity"], 3))
