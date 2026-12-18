import re
from pathlib import Path
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from sentence_transformers import CrossEncoder
from functools import lru_cache
import uuid
from langchain_core.documents import Document

@lru_cache(maxsize=1)
def load_reranker():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2") # This loads a pretrained model that scores how relevant a document passage is to a question.

def rerank_documents(question, documents, reranker, top_n=4):
    if not documents:
        return []

    pairs = [
        [question, doc.page_content]
        for doc in documents
    ]

    scores = reranker.predict(pairs)

    ranked_documents = sorted(
        zip(documents, scores),
        key=lambda item: item[1],
        reverse=True,
    )

    return [
        doc for doc, score in ranked_documents[:top_n]
    ]

def extract_text(content):
    """Safely extract string text from model response content (str, list of dicts, or other)."""
    if isinstance(content, list):
        return "\n".join(
            item["text"] if isinstance(item, dict) and "text" in item
            else str(item)
            for item in content
        ).strip()
    return str(content).strip()

def filter_and_format_citations(answer, source_map):
    """
    Validate and preserve model-generated inline citations against retrieved sources.
    - Preserves valid citations (e.g. [Source 1] or [Source 1, Source 2]).
    - Filters out invalid source IDs that were not retrieved.
    - If the answer indicates information was not found in the notes, attaches no sources.
    - Returns the cleaned answer and a dictionary of only the sources actually cited.
    """
    not_found_patterns = [
        r"could not be found",
        r"cannot be found",
        r"can not be found",
        r"not found in (the )?(uploaded )?notes",
        r"not mentioned in (the )?(uploaded )?notes",
        r"could not find",
        r"cannot find",
        r"no information .* found",
        r"not contain .* information",
    ]
    lower_ans = answer.lower()
    is_not_found = any(re.search(pat, lower_ans) for pat in not_found_patterns)

    cited_ids = []

    def replace_bracket(match):
        content = match.group(1)
        nums = re.findall(r"\d+", content)
        valid_nums = [n for n in nums if f"Source {n}" in source_map]

        if is_not_found or not valid_nums:
            return ""

        for n in valid_nums:
            s_id = f"Source {n}"
            if s_id not in cited_ids:
                cited_ids.append(s_id)

        return "[" + ", ".join(f"Source {n}" for n in valid_nums) + "]"

    cleaned_answer = re.sub(
        r"\[([^\]]*Source[^\]]*)\]", replace_bracket, answer, flags=re.IGNORECASE
    )
    cleaned_answer = re.sub(r"\s+([.,!?;])", r"\1", cleaned_answer)
    cleaned_answer = re.sub(r" {2,}", " ", cleaned_answer).strip()

    if is_not_found:
        cited_sources = {}
    else:
        cited_sources = {
            s_id: source_map[s_id] for s_id in cited_ids if s_id in source_map
        }

    return cleaned_answer, cited_sources

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

# Load the API key from the LangChain root .env file
load_dotenv(Path(__file__).resolve().parents[2] / ".env")


class ParentChildHybridRetriever:

    def __init__(self, hybrid_retriever, parent_documents):
        self.hybrid_retriever = hybrid_retriever
        self.parent_documents = parent_documents

    def invoke(self, query):

        # Search for relevant child chunks.
        child_documents = self.hybrid_retriever.invoke(query)

        parent_results = []
        seen = set()

        # Replace each child with its parent.
        for child in child_documents:
            parent_id = child.metadata.get("parent_id")

            if parent_id in seen:
                continue

            parent = self.parent_documents.get(parent_id)

            if parent:
                seen.add(parent_id)
                parent_results.append(parent)

        return parent_results


def build_vector_store(pdf_paths):
    """Build a Parent-Child FAISS + BM25 hybrid retriever."""

    documents = []

    # Step 1: Load PDF documents.
    for pdf_path in pdf_paths:
        loader = PyPDFLoader(str(pdf_path))
        loaded_docs = loader.load()

        for doc in loaded_docs:
            doc.metadata["filename"] = Path(pdf_path).name

        documents.extend(loaded_docs)

    if not documents:
        raise ValueError("No readable pages were found in the uploaded PDFs.")

    # Step 2: Create larger parent chunks.
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=150,
    )

    parent_chunks = parent_splitter.split_documents(documents)

    # Step 3: Assign a unique ID to every parent.
    parent_documents = {}

    for parent in parent_chunks:
        parent_id = str(uuid.uuid4())
        parent.metadata["parent_id"] = parent_id
        parent_documents[parent_id] = parent

    # Step 4: Create smaller child chunks.
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50,
    )

    child_chunks = child_splitter.split_documents(parent_chunks)

    if not child_chunks:
        raise ValueError("No text could be extracted from these PDFs.")

    # Step 5: Initialize embeddings.
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    # Step 6: Build FAISS using child chunks.
    vector_store = FAISS.from_documents(
        child_chunks,
        embeddings,
    )

    # Step 7: Create FAISS MMR retriever.
    faiss_retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.75,
        },
    )

    # Step 8: Create BM25 using child chunks.
    bm25_retriever = BM25Retriever.from_documents(child_chunks)
    bm25_retriever.k = 4

    # Step 9: Combine FAISS and BM25.
    hybrid_retriever = EnsembleRetriever(
        retrievers=[faiss_retriever, bm25_retriever],
        weights=[0.5, 0.5],
    )

    # Step 10: Wrap hybrid retrieval with parent lookup.
    parent_child_retriever = ParentChildHybridRetriever(
        hybrid_retriever,
        parent_documents,
    )

    print(f"Parent chunks created: {len(parent_chunks)}")
    print(f"Child chunks indexed: {len(child_chunks)}")
    print("Parent-Child FAISS + BM25 retrieval ready!")

    return vector_store, parent_child_retriever



def generate_search_queries(question, llm):
    prompt = f"""
Generate 3 different search queries for retrieving information
from documents to answer the user's question.

Keep the meaning unchanged.
Return only the queries, one per line.
Do not add numbering or explanations.

Question: {question}
"""

    response = llm.invoke(prompt)
    text = extract_text(response.content)

    queries = [
        line.strip()
        for line in text.split("\n")
        if line.strip()
    ]

    return [question] + queries[:3]



def generate_hypothetical_document(question, llm):
    prompt = f"""
    Write a short hypothetical passage that could appear
    in a study document and directly answer the question.

    Write informative, document-like content.
    Do not mention that this is hypothetical.
    Do not include explanations about your task.
    Keep it under 150 words.

    Question: {question}

    Hypothetical passage:
    """

    response = llm.invoke(prompt)
    hypothetical_document = extract_text(response.content)

    return hypothetical_document.strip()



def decompose_question(question, llm):

    prompt = f"""
    Break the user's question into smaller, independent
    questions that can be answered using a study document.

    Rules:
    - Identify every distinct information requirement.
    - Keep each subquestion focused and self-contained.
    - Preserve the original meaning.
    - If the question is already simple, return it unchanged.
    - Return only the questions, one per line.
    - Do not add numbering or explanations.
    - Generate at most 4 subquestions.

    User question:
    {question}

    Subquestions:
    """

    response = llm.invoke(prompt)
    text = extract_text(response.content)

    subquestions = [
        line.strip().lstrip("0123456789.-) ")
        for line in text.split("\n")
        if line.strip()
    ]

    return subquestions[:4] or [question]



def multi_query_retrieve(question, hybrid_retriever, llm):

    # Step 1: Decompose the question.
    subquestions = decompose_question(question, llm)

    all_documents = []
    seen = set()

    # Step 2: Retrieve documents for each subquestion.
    for subquestion in subquestions:

        queries = generate_search_queries(subquestion, llm)

        hypothetical_document = generate_hypothetical_document(
            subquestion,
            llm
        )

        # Multi-Query retrieval.
        for query in queries:
            documents = hybrid_retriever.invoke(query)

            for doc in documents:
                content = doc.page_content

                if content not in seen:
                    seen.add(content)
                    all_documents.append(doc)

        # HyDE retrieval.
        if hypothetical_document:
            documents = hybrid_retriever.invoke(
                hypothetical_document
            )

            for doc in documents:
                content = doc.page_content

                if content not in seen:
                    seen.add(content)
                    all_documents.append(doc)

    print(f"Subquestions generated: {len(subquestions)}")
    print(f"Unique documents retrieved: {len(all_documents)}")

    return all_documents




def answer_question(question, hybrid_retriever, llm, chat_history=None):
    """Answer questions using conversation-aware retrieval."""

    chat_history = chat_history or []

    # Step 1: Rewrite follow-up questions into standalone questions.
    history_text = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in chat_history[-6:]
    )

    rewrite_prompt = f"""
    Convert the current question into a standalone search query
    that can be understood without the conversation history.

    Use the history only to resolve references such as "it",
    "that", or "the second type".
    Do not answer the question.
    If it is already clear, keep its meaning unchanged.
    Return only the standalone query.

    Conversation history:
    {history_text}

    Current question:
    {question}

    Standalone search query:
    """

    rewritten = llm.invoke(rewrite_prompt)
    search_query = extract_text(rewritten.content)
    if not search_query:
        search_query = question

    # Step 2: Retrieve chunks using the standalone query.
    results = multi_query_retrieve(
    search_query,
    hybrid_retriever,
    llm
)

    reranker = load_reranker()

    results = rerank_documents(
        search_query,
        results,
        reranker,
        top_n=6,
    )

        

    if not results:
        return (
        "The answer could not be found in the uploaded notes.",
            {}
        )



    # Step 3: Collect source filenames and page numbers.
    # sources = []
    # for doc in results:
    #     source_name = Path(
    #         doc.metadata.get("source", "Unknown source")
    #     ).name
    #     page_number = doc.metadata.get("page", 0) + 1
    #     sources.append(f"{source_name}, page {page_number}")

    
    # Build context with reliable source IDs.
    context_parts = []
    source_map = {}

    for i, doc in enumerate(results, start=1):
        source_id = f"Source {i}"

        source_name = doc.metadata.get(
            "filename",
            Path(doc.metadata.get("source", "Unknown source")).name
)

        # PyPDFLoader page numbers are normally zero-indexed.
        page_number = doc.metadata.get("page", 0) + 1

        source_map[source_id] = {
            "filename": source_name,
            "page": page_number,
        }

        context_parts.append(
            f"[{source_id}]\n"
            f"Filename: {source_name}\n"
            f"Page: {page_number}\n"
            f"Passage: {doc.page_content}"
        )

    context = "\n\n".join(context_parts)


    # Step 4: Generate an answer grounded in retrieved context.
    
    prompt = f"""
    You are StudyMate, an AI assistant that helps college students
    understand their study notes.

    RULES:

    1. Answer using ONLY the information in the retrieved context.
    2. Never use outside knowledge to fill gaps in the notes.
    3. Read all retrieved passages before answering.
    4. Combine multiple passages when they provide complementary information.
    5. Explain concepts in simple, beginner-friendly language.
    6. Use examples only when they are supported by the retrieved context.
    7. If the retrieved passages do not contain sufficient information
    to answer the question, clearly respond:
    "The answer could not be found in the uploaded notes."
    8. Do not guess, assume, or fabricate missing information.
    9. Treat conversation history only as context for understanding
    follow-up questions, never as factual evidence.
    10. Cite factual claims using the exact source IDs provided.
    11. Place citations immediately after the claims they support.
    12. Never invent source IDs, filenames, or page numbers.
    13. Do not include a separate bibliography.

    Conversation history:
    {history_text}

    Retrieved context:
    {context}

    Current question:
    {question}

    Answer:
    """

    
    
    
    response = llm.invoke(prompt)
    raw_answer = extract_text(response.content)

    final_answer, cited_sources = filter_and_format_citations(raw_answer, source_map)
    return final_answer, cited_sources

