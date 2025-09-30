import tempfile
import os
from typing import Tuple, Any
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from config.settings import (
    OLLAMA_EMBEDDINGS_MODEL,
    OLLAMA_BASE_URL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TEMP_DIR
)


class PDFProcessor:
    """Handles PDF ingestion and vectorization pipeline"""
    
    def __init__(self):
        self._embeddings = OllamaEmbeddings(
            model=OLLAMA_EMBEDDINGS_MODEL,
            base_url=OLLAMA_BASE_URL
        )
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ".", " ", ""]  # better splitting
        )

    def process_pdf(self, pdf_file) -> Tuple[list, Any, int]:
        # PyPDFLoader needs filesystem path, not buffer
        tmp_path = self._save_to_temp(pdf_file)
        
        try:
            docs = PyPDFLoader(tmp_path).load()
            
            # optimize: skip splitting if doc is small enough
            if len(docs) == 1 and len(docs[0].page_content) < CHUNK_SIZE:
                chunks = docs
            else:
                chunks = self._text_splitter.split_documents(docs)
            
            vectorstore = FAISS.from_documents(chunks, self._embeddings)
            return chunks, vectorstore, len(chunks)
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    
    @staticmethod
    def _save_to_temp(pdf_file) -> str:
        """Save uploaded file to temp directory. Uses /tmp by default."""
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf', dir=TEMP_DIR) as f:
            f.write(pdf_file.getvalue())
            return f.name
