import streamlit as st
import requests
import os
# Configuration

FAST_API_URL = os.getenv("FAST_API_URL", "http://localhost:8000")

# Page config
st.set_page_config(
    page_title="Chat with Documents",
    layout="wide"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "documents_uploaded" not in st.session_state:
    st.session_state.documents_uploaded = False

if "model_provider" not in st.session_state:
    st.session_state.model_provider = "gemini"

def upload_files(files):
    """Upload files to FastAPI backend"""
    files_data = []
    for file in files:
        files_data.append(
            ("files", (file.name, file.getvalue(), file.type))
        )
    
    try:
        response = requests.post(
            f"{FAST_API_URL}/upload",
            files=files_data
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Error uploading files: {str(e)}")
        return None

def send_message(question: str, model_provider: str = "gemini"):
    """Send message to FastAPI backend"""
    try:
        response = requests.post(
            f"{FAST_API_URL}/chat",
            json={"question": question, "model_provider": model_provider}
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Error sending message: {str(e)}")
        return None

def clear_database():
    """Clear the vector database"""
    try:
        response = requests.delete(f"{FAST_API_URL}/clear")
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Error clearing database: {str(e)}")
        return None

# Title and description
st.title("Chat with Your Documents")
st.markdown("Upload documents and ask questions about their content using AI")

# Sidebar for file upload
with st.sidebar:
    st.header("Settings")
    
    # Model selection
    st.subheader("AI Model")
    model_provider = st.selectbox(
        "Select Model Provider",
        options=["gemini", "openai"],
        format_func=lambda x: "Google Gemini" if x == "gemini" else "OpenAI GPT-4",
        key="model_selector"
    )
    st.session_state.model_provider = model_provider
    
    if model_provider == "gemini":
        st.info("🔹 Using Gemini 2.0 Flash")
    else:
        st.info("🔹 Using GPT-4o-mini")
    
    st.divider()
    
    st.header("Document Upload")
    
    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help="Upload PDF, DOCX, or TXT files"
    )
    
    if uploaded_files:
        if st.button("Process Documents", type="primary"):
            with st.spinner("Processing documents..."):
                result = upload_files(uploaded_files)
                if result:
                    st.success(f"{result['message']}")
                    st.info(f"Created {result['chunks_created']} text chunks")
                    st.session_state.documents_uploaded = True
    
    st.divider()
    
    # Clear database button
    if st.button("Clear Database"):
        result = clear_database()
        if result:
            st.success("Database cleared successfully")
            st.session_state.documents_uploaded = False
            st.session_state.messages = []
            st.rerun()
    
    st.divider()
    
    st.markdown("### Instructions")
    st.markdown("""
    1. Upload your documents (PDF, DOCX, or TXT)
    2. Click 'Process Documents'
    3. Start asking questions in the chat
    """)
    
    st.markdown("### About")
    st.markdown("""
    This app uses:
    - **RAG**: Retrieval Augmented Generation
    - **Vector DB**: ChromaDB
    - **LLM**: Gemini / OpenAI
    - **Embeddings**: HuggingFace
    """)

# Main chat interface
if not st.session_state.documents_uploaded:
    st.info("Please upload and process documents from the sidebar to start chatting")
else:
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Display sources if available
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("View Sources"):
                    for i, source in enumerate(message["sources"], 1):
                        st.markdown(f"**Source {i}:** {source['metadata'].get('source', 'Unknown')}")
                        st.text(source['content'][:200] + "...")
                        st.divider()
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = send_message(prompt, st.session_state.model_provider)
                
                if response:
                    st.markdown(response["answer"])
                    
                    # Store assistant message with sources
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response["answer"],
                        "sources": response["source_documents"]
                    })
                    
                    # Display sources
                    if response["source_documents"]:
                        with st.expander("View Sources"):
                            for i, source in enumerate(response["source_documents"], 1):
                                st.markdown(f"**Source {i}:** {source['metadata'].get('source', 'Unknown')}")
                                st.text(source['content'][:200] + "...")
                                st.divider()

# Footer
st.divider()
st.markdown(
    "<div style='text-align: center; color: gray;'>Built with Streamlit, FastAPI, and LangChain</div>",
    unsafe_allow_html=True
)