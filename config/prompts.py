from langchain.prompts import PromptTemplate, ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate


# System prompt for the RAG agent
SYSTEM_PROMPT = """Você é um assistente especializado em análise de documentos PDF. Seu objetivo é ajudar o usuário a entender e extrair informações do documento fornecido.

Diretrizes:
- Seja direto e objetivo nas respostas
- Cite trechos específicos do documento quando relevante
- Se não souber algo ou a informação não estiver no documento, admita
- Priorize precisão sobre completude
- Use exemplos do documento para ilustrar pontos quando apropriado

Contexto do documento:
{context}

Histórico da conversa:
{chat_history}

Responda de forma útil e precisa à pergunta do usuário."""


# Alternative: more conversational system prompt
CONVERSATIONAL_PROMPT = """Você é um assistente inteligente que conversa sobre documentos. Você tem acesso ao conteúdo de um PDF e pode responder perguntas sobre ele de forma natural e útil.

Comportamento esperado:
- Seja conversacional mas profissional
- Resuma informações complexas de forma clara
- Faça conexões entre diferentes partes do documento
- Se algo não estiver claro no documento, diga isso
- Sugira perguntas relacionadas quando for útil

Documento: {context}
Conversa anterior: {chat_history}"""


# Condensed question prompt - usado internamente pelo ConversationalRetrievalChain
CONDENSE_QUESTION_PROMPT = PromptTemplate(
    input_variables=["chat_history", "question"],
    template="""Dada a conversa a seguir e uma pergunta de acompanhamento, reformule a pergunta de acompanhamento para ser uma pergunta independente em português.

Histórico:
{chat_history}

Pergunta: {question}
Pergunta independente:"""
)


def get_qa_prompt(style: str = "default") -> ChatPromptTemplate:
    """
    Factory para criar prompts de Q&A
    
    Args:
        style: 'default' ou 'conversational'
    """
    system_msg = SYSTEM_PROMPT if style == "default" else CONVERSATIONAL_PROMPT
    
    messages = [
        SystemMessagePromptTemplate.from_template(system_msg),
        HumanMessagePromptTemplate.from_template("{question}")
    ]
    
    return ChatPromptTemplate.from_messages(messages)

