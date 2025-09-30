import streamlit as st
from config.settings import PAGE_TITLE, PAGE_ICON, LAYOUT
from core.pdf_processor import PDFProcessor
from core.rag_engine import RAGEngine
from utils.helpers import check_ollama_connection


def init_session_state():
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'vectorstore' not in st.session_state:
        st.session_state.vectorstore = None
    if 'chain' not in st.session_state:
        st.session_state.chain = None
    if 'pdf_processed' not in st.session_state:
        st.session_state.pdf_processed = False


def process_pdf(pdf_file):
    with st.spinner('Processando PDF...'):
        try:
            processor = PDFProcessor()
            chunks, vectorstore, num_chunks = processor.process_pdf(pdf_file)

            rag = RAGEngine()
            chain = rag.create_chain(vectorstore)

            st.session_state.vectorstore = vectorstore
            st.session_state.chain = chain
            st.session_state.pdf_processed = True

            st.success(f'PDF processado com sucesso! {num_chunks} chunks criados.')

        except Exception as e:
            st.error(f"Erro ao processar PDF: {str(e)}")


def render_sidebar():
    with st.sidebar:
        st.header("Configurações")

        st.subheader("Status do Ollama")
        ollama_status = check_ollama_connection()
        if ollama_status:
            st.success("✅ Ollama rodando")
        else:
            st.error("❌ Ollama não encontrado")
            st.info("Verifique se está rodando na porta 11434")

        st.markdown("---")

        st.subheader("Upload do PDF")
        pdf_file = st.file_uploader("Selecione um arquivo PDF", type=['pdf'])

        # button state management
        if pdf_file and not st.session_state.pdf_processed:
            if st.button("Processar PDF", type="primary", disabled=not ollama_status):
                process_pdf(pdf_file)

        if st.button("Reset Chatbot"):
            _reset_session_state()
            st.rerun()


def _reset_session_state():
    """Clear all session state - extracted for reusability"""
    defaults = {
        'chat_history': [],
        'vectorstore': None,
        'chain': None,
        'pdf_processed': False
    }
    for key, value in defaults.items():
        st.session_state[key] = value


def render_chat_interface():
    if not st.session_state.pdf_processed:
        return
    
    st.markdown("### 💬 Chat")

    # render chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg['role']):
            st.write(msg['content'])

    # handle new messages
    if prompt := st.chat_input("Digite sua pergunta sobre o PDF..."):
        _handle_user_message(prompt)


def _handle_user_message(prompt: str):
    """Process and respond to user message"""
    st.session_state.chat_history.append({'role': 'user', 'content': prompt})
    
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analisando documento..."):
            # reusing engine instance would be more efficient but this is simpler
            rag = RAGEngine()
            answer = rag.ask_question(st.session_state.chain, prompt)
            st.write(answer)
            st.session_state.chat_history.append({'role': 'assistant', 'content': answer})


def render_welcome():
    st.markdown("""
    ## Bem-vindo ao Chatbot RAG!

    ### Como usar:
    1. **Certifique-se de que o Ollama está instalado e rodando**
       - Instale: `curl -fsSL https://ollama.ai/install.sh | sh`
       - Modelos necessários:
         - `ollama pull gpt-oss:20b`
         - `ollama pull mxbai-embed-large`

    2. **Upload de um PDF** na sidebar

    3. **Processar PDF** para indexar o conteúdo

    4. **Começar a conversar!**

    ### O que o assistente pode fazer:
    - 📝 Resumir o documento ou seções específicas
    - 🔍 Encontrar informações específicas
    - 💡 Responder perguntas sobre o conteúdo
    - 📊 Extrair dados e insights
    - 🔗 Conectar ideias de diferentes partes do documento

    ### Recursos técnicos:
    - 🔍 Busca semântica no documento
    - 💾 Memória da conversa
    - 🚀 100% local
    - 📄 Suporte a PDFs
    """)


def main():
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=PAGE_ICON,
        layout=LAYOUT
    )

    st.title("📚 Chatbot RAG com PDF")
    st.markdown("Upload um PDF e converse com o conteúdo usando IA local")

    init_session_state()
    render_sidebar()

    if st.session_state.pdf_processed:
        render_chat_interface()
    else:
        render_welcome()


if __name__ == "__main__":
    main()
