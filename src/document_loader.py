"""Load supported source PDFs from the project's data/raw directory."""
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


def load_documents(folder_path="data/raw"):
    folder = Path(folder_path)
    if not folder.is_absolute():
        folder = Path(__file__).resolve().parents[1] / folder
    pdf_files = sorted(folder.rglob("*.pdf")) if folder.exists() else []
    if not pdf_files:
        raise FileNotFoundError(f"No PDF documents found under: {folder}")
    documents = []
    for pdf_file in pdf_files:
        loaded = PyPDFLoader(str(pdf_file)).load()
        for doc in loaded:
            doc.metadata["source"] = str(pdf_file.relative_to(folder.parent))
            doc.metadata["file_name"] = pdf_file.name
        documents.extend(loaded)
        print(f"Loaded {pdf_file.name}: {len(loaded)} pages")
    print(f"Total PDF pages loaded: {len(documents)}")
    return documents
