
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF_PATH = Path("notes.pdf")

documents = PyPDFLoader(str(PDF_PATH)).load()

configurations = [
    ("Small", 250, 30),
    ("Current", 500, 50),
    ("Large", 1000, 100),
]

for name, chunk_size, overlap in configurations:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )

    chunks = splitter.split_documents(documents)

    average_length = (
        sum(len(chunk.page_content) for chunk in chunks)
        / len(chunks)
    )

    print(f"\n{'=' * 40}")
    print(f"Configuration: {name}")
    print(f"Chunk size: {chunk_size}")
    print(f"Overlap: {overlap}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Average length: {average_length:.2f}")

    print("\nFirst chunk:")
    print(chunks[0].page_content)