import os
from langchain_google_genai import ChatGoogleGenerativeAI
from .vector_store import create_vector_store


vector_store = create_vector_store()
TOP_K = int(os.getenv("RAG_TOP_K", "3")) ## Final number of chunks sent to the LLM
RETRIEVAL_K = max(TOP_K, int(os.getenv("RAG_RETRIEVAL_K", "8"))) ##  fetch 8 (`RETRIEVAL_K`) but only keep 3 (`TOP_K`)
SIMILARITY_THRESHOLD = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.35")) ## Minimum score a chunk must have to be used
THRESHOLD_FALLBACK_TO_TOP_K = os.getenv(
    "RAG_THRESHOLD_FALLBACK_TO_TOP_K",
    "true",
).strip().lower() not in {"0", "false", "no"}
FALLBACK_MESSAGE = os.getenv(
    "RAG_FALLBACK_MESSAGE",
    "I do not have enough information in the knowledge base to answer that question."
)


llm = ChatGoogleGenerativeAI(
    model=os.getenv("GOOGLE_CHAT_MODEL", "models/gemini-flash-latest"),
    temperature=0.2 ## Temperature controls how creative/random the LLM's responses
)


def _retrieve_relevant_chunks(query):
    try:
        scored_docs = vector_store.similarity_search_with_relevance_scores(    ## It converts the query to a vector via Gemini Embeddings and finds the **top RETRIEVAL_K closest chunks** in the FAISS index, returning each chunk with its similarity score.
            query,
            k=RETRIEVAL_K,
        )
    except Exception:
        return vector_store.similarity_search(query, k=TOP_K), []

    filtered_docs = [
        (doc, score)
        for doc, score in scored_docs
        if score is not None and score >= SIMILARITY_THRESHOLD
    ]

    if filtered_docs:
        selected = filtered_docs[:TOP_K]
        return [doc for doc, _ in selected], [score for _, score in selected]

    if scored_docs and THRESHOLD_FALLBACK_TO_TOP_K:
        selected = scored_docs[:TOP_K]
        return [doc for doc, _ in selected], [score for _, score in selected]

    if scored_docs:
        return [], []

    return vector_store.similarity_search(query, k=TOP_K), []


def _extract_text(content):
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []

        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if text:
                    text_parts.append(text)
            elif isinstance(item, str):
                text_parts.append(item)
            else:
                text = getattr(item, "text", None)
                if text:
                    text_parts.append(text)

        if text_parts:
            return "\n".join(text_parts)

    return str(content)


def _extract_tokens_used(response):
    usage_candidates = []

    usage_metadata = getattr(response, "usage_metadata", None)
    if isinstance(usage_metadata, dict):
        usage_candidates.append(usage_metadata)

    response_metadata = getattr(response, "response_metadata", None)
    if isinstance(response_metadata, dict):
        usage_candidates.append(response_metadata)
        for key in ("token_usage", "usage", "usage_metadata"):
            value = response_metadata.get(key)
            if isinstance(value, dict):
                usage_candidates.append(value)

    total_keys = (
        "total_tokens",
        "total_token_count",
        "totalTokens",
        "totalTokenCount",
    )
    prompt_keys = (
        "prompt_tokens",
        "input_tokens",
        "prompt_token_count",
        "inputTokenCount",
    )
    completion_keys = (
        "completion_tokens",
        "output_tokens",
        "candidates_token_count",
        "outputTokenCount",
    )

    for usage in usage_candidates:
        for key in total_keys:
            value = usage.get(key)
            if value is not None:
                return int(value)

    for usage in usage_candidates:
        prompt_tokens = 0
        completion_tokens = 0

        for key in prompt_keys:
            value = usage.get(key)
            if value is not None:
                prompt_tokens = int(value)
                break

        for key in completion_keys:
            value = usage.get(key)
            if value is not None:
                completion_tokens = int(value)
                break

        if prompt_tokens or completion_tokens:
            return prompt_tokens + completion_tokens

    return 0


def generate_answer(query, history):
    docs, scores = _retrieve_relevant_chunks(query)

    if not docs:
        return FALLBACK_MESSAGE, [], 0, []

    if scores:
        formatted_scores = ", ".join(f"{score:.3f}" for score in scores)
        print(f"[RAG] Retrieved {len(docs)} chunks. scores=[{formatted_scores}]")
    else:
        print(f"[RAG] Retrieved {len(docs)} chunks.")

    context_blocks = []
    for idx, doc in enumerate(docs, start=1):
        title = doc.metadata.get("title", "Untitled")
        header = f"[Chunk {idx} | title: {title}]"
        context_blocks.append(f"{header}\n{doc.page_content}")

    context = "\n\n".join(context_blocks)

    prompt = f"""
You are a grounded assistant.
Answer using ONLY the context below.
If the context does not contain enough information, say:
"I do not have enough information in the knowledge base to answer that question."

Context:
{context}

Conversation:
{history}

User Question:
{query}
"""

    try:
        response = llm.invoke(prompt)
    except Exception as exc:
        message = str(exc).lower()
        if "timeout" in message or "timed out" in message or "deadline" in message:
            raise RuntimeError("LLM_TIMEOUT") from exc
        if "resource_exhausted" in message or "quota" in message or "rate limit" in message:
            raise RuntimeError("LLM_RATE_LIMIT") from exc
        if "api key" in message or "authentication" in message:
            raise RuntimeError("LLM_AUTH_ERROR") from exc
        raise

    return _extract_text(response.content), docs, _extract_tokens_used(response), scores
