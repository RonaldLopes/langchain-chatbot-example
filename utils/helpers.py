from typing import Optional, List
import requests
from requests.exceptions import RequestException
from config.settings import OLLAMA_BASE_URL


def check_ollama_connection(timeout: int = 3) -> bool:
    """Check if Ollama API is reachable"""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=timeout)
        return resp.status_code == 200
    except RequestException:
        return False


def get_available_models() -> List[str]:
    """Fetch list of available Ollama models"""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        data = resp.json()
        return [m['name'] for m in data.get('models', [])]
    except (RequestException, KeyError, ValueError):
        return []


def check_model_available(model_name: str) -> bool:
    """Verify if specific model is pulled and ready"""
    return model_name in get_available_models()


def format_file_size(size_bytes: int) -> str:
    """Human-readable file size formatting"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"
