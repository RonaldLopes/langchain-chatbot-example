import os

# Ollama config
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "gpt-oss:20b")
OLLAMA_EMBEDDINGS_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "mxbai-embed-large")

# File handling
TEMP_DIR = os.getenv("TEMP_DIR", None)  # None = use system default (/tmp)

# LLM params
DEFAULT_TEMPERATURE = 0.7  # lower = more focused, higher = more creative
MAX_TOKENS = 2048

# RAG params - tuned for balance between context and performance
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200  # 20% overlap helps with context boundaries
SEARCH_K = 3  # sweet spot for most queries

# UI config
PAGE_TITLE = "Chatbot RAG com PDF"
PAGE_ICON = "📚"
LAYOUT = "wide"
