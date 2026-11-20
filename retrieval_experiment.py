
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


# --------------------------------------------------
# 1. Load PDF
# --------------------------------------------------

PDF_PATH = Path(__file__).parent / "notes.pdf"

documents = PyPDFLoader(str(PDF_PATH)).load()

print(f"Total PDF pages loaded: {len(documents)}")


# --------------------------------------------------
# 2. Initialize Local Embedding Model
# --------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)


# --------------------------------------------------
# 3. Questions for Evaluation
# --------------------------------------------------

questions = [
    "What is CPU scheduling?",
    "Explain Round Robin scheduling.",
    "What is a time quantum?",
    "Explain Priority Scheduling.",
    "What is context switching?",
]


# --------------------------------------------------
# 4. Chunking Configuration
# --------------------------------------------------

chunk_size = 500
overlap = 50

splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=overlap,
)

chunks = splitter.split_documents(documents)

print(f"\nTotal chunks created: {len(chunks)}")


# --------------------------------------------------
# 5. Create Vector Store (Only Once)
# --------------------------------------------------

print("\nCreating FAISS vector store...")

vector_store = FAISS.from_documents(
    chunks,
    embeddings,
)

print("FAISS vector store created successfully!")





# Final Retrieval Configuration

test_questions = [
    "What is CPU scheduling?",
    "Explain Round Robin scheduling.",
    "What is a time quantum?",
    "Explain Priority Scheduling.",
    "What is context switching?",
]

for question in test_questions:
    print("\n" + "=" * 70)
    print(f"QUESTION: {question}")
    print("=" * 70)

    results = vector_store.max_marginal_relevance_search(
        question,
        k=4,
        fetch_k=10,
        lambda_mult=0.75,
    )

    for i, doc in enumerate(results, start=1):
        page = doc.metadata.get("page", 0) + 1

        print(f"\nResult {i} | Page {page}")
        print(doc.page_content[:400])
        print("-" * 50)

print("\nFinal retrieval evaluation completed!")
