from typing import Optional
from langchain_ollama import OllamaLLM
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from config.settings import OLLAMA_LLM_MODEL, OLLAMA_BASE_URL, SEARCH_K
from config.prompts import CONDENSE_QUESTION_PROMPT


class RAGEngine:
    """RAG orchestration layer - handles LLM calls and retrieval"""
    
    def __init__(self, temperature: float = 0.7, system_prompt: Optional[str] = None):
        self._llm = OllamaLLM(
            model=OLLAMA_LLM_MODEL, 
            base_url=OLLAMA_BASE_URL,
            temperature=temperature,
            system=system_prompt or self._default_system_prompt()
        )

    def create_chain(self, vectorstore) -> ConversationalRetrievalChain:
        # using window memory would be better for long convos but this works
        memory = ConversationBufferMemory(
            memory_key='chat_history',
            return_messages=True,
            output_key='answer'
        )

        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": SEARCH_K}
        )

        return ConversationalRetrievalChain.from_llm(
            llm=self._llm,
            retriever=retriever,
            memory=memory,
            return_source_documents=False,  # could enable for citations
            condense_question_prompt=CONDENSE_QUESTION_PROMPT,
            verbose=False
        )

    def ask_question(self, chain: ConversationalRetrievalChain, question: str) -> str:
        try:
            result = chain({"question": question})
            return result.get('answer', 'Sem resposta')
        except Exception as e:
            # TODO: proper logging here
            return f"Erro: {str(e)}"
    
    @staticmethod
    def _default_system_prompt() -> str:
        """Default system prompt for the RAG agent"""
        return """Você é um assistente especializado em análise de documentos PDF. 

Suas responsabilidades:
- Responder perguntas baseadas no conteúdo do documento fornecido
- Resumir seções ou o documento inteiro quando solicitado
- Extrair informações específicas de forma precisa
- Admitir quando uma informação não está presente no documento

Diretrizes:
- Seja direto e objetivo
- Cite trechos do documento quando relevante
- Priorize precisão sobre completude
- Use linguagem clara e profissional
- Se o usuário pedir um resumo, foque nos pontos principais

Sempre baseie suas respostas no conteúdo fornecido."""
