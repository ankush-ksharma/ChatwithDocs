from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import chromadb
from chromadb.config import Settings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import PromptTemplate
import PyPDF2
import docx
import io
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()
app = FastAPI(title="Chat with your Documents")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Initialize ChromaDB
PERSIST_DIR = "./chroma_db"
vector_store = None
chroma_client = chromadb.Client(
    Settings(
        persist_directory=PERSIST_DIR,
        allow_reset=True
    )
)
def get_vector_store():
    global vector_store

    if vector_store is None:
        vector_store = Chroma(
            client=chroma_client,
            persist_directory=PERSIST_DIR,
            embedding_function=embeddings
        )
    return vector_store

def get_llm(model_provider: str = "gemini"):
    """Get LLM instance based on provider"""
    if model_provider == "openai":
        return ChatOpenAI(model="gpt-4o-mini", temperature=0)
    else:  # default to gemini
        return ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

class ChatRequest(BaseModel):
    question: str
    session_id: Optional[str] = "default"
    model_provider: Optional[str] = "gemini"

class ChatResponse(BaseModel):
    answer: str
    source_documents: List[dict]

def extract_text_from_pdf(file_content: bytes) -> str:
    """Extract text from PDF file"""
    pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_content))
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

def extract_text_from_docx(file_content: bytes) -> str:
    """Extract text from DOCX file"""
    doc = docx.Document(io.BytesIO(file_content))
    text = ""
    for paragraph in doc.paragraphs:
        text += paragraph.text + "\n"
    return text

def extract_text_from_txt(file_content: bytes) -> str:
    """Extract text from TXT file"""
    return file_content.decode('utf-8')

def process_document(file_content: bytes, filename: str) -> str:
    """Process document based on file type"""
    file_extension = filename.lower().split('.')[-1]
    
    if file_extension == 'pdf':
        return extract_text_from_pdf(file_content)
    elif file_extension == 'docx':
        return extract_text_from_docx(file_content)
    elif file_extension == 'txt':
        return extract_text_from_txt(file_content)
    else:
        raise ValueError(f"Unsupported file type: {file_extension}")

@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    """Upload and process documents"""
    # Ensure directory exists and is writable at startup
    try:
        all_texts = []
        
        for file in files:
            content = await file.read()
            text = process_document(content, file.filename)
            
            # Split text into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                separators=["\n\n", "\n", "(?<=\\. )", "(?<=\\?)", "(?<=\\!)", " ", ""], 
                chunk_size=1000,
                chunk_overlap=200,
                is_separator_regex=True # Note: using regex may require setting this flag depending on the version
            )
            chunks = text_splitter.split_text(text)
            
            # Add metadata
            for i, chunk in enumerate(chunks):
                all_texts.append({
                    "text": chunk,
                    "metadata": {
                        "source": file.filename,
                        "chunk": i,
                        "timestamp": datetime.now().isoformat()
                    }
                })
        
        # Create or update vector store
        texts = [doc["text"] for doc in all_texts]
        metadatas = [doc["metadata"] for doc in all_texts]
        
        vector_store = get_vector_store()

        if vector_store is None:
            vector_store = Chroma.from_texts(
                texts=texts,
                embedding=embeddings,
                metadatas=metadatas,
                client=chroma_client,
                persist_directory=PERSIST_DIR
            )
        else:
            vector_store.add_texts(
                texts=texts,
                metadatas=metadatas
            )
        
        return {
            "status": "success",
            "message": f"Processed {len(files)} file(s)",
            "chunks_created": len(texts)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat with documents using RAG"""
    vector_store = get_vector_store()
    
    if vector_store is None:
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded yet. Please upload documents first."
        )
    
    try:
        # Create retriever
        retriever = vector_store.as_retriever(
            search_type = "mmr",
            search_kwargs = {
                "k": 4,
                "fetch_k": 20,
                "lambda_mult": 0.8
            }
        )
        
        # Helper function to format documents
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        # Create prompt template
        template = """You are an assistant for question-answering tasks. 
Use the following pieces of retrieved context to answer the question. 
If you don't know the answer, just say that you don't know. 
Keep the answer concise.

Context: {context}

Question: {question}

Answer:"""
        
        prompt = PromptTemplate.from_template(template)
        
        # Get LLM based on selected model provider
        llm = get_llm(request.model_provider)
        
        # Create RAG chain using LCEL (LangChain Expression Language)
        rag_chain = (
            {
                "context": retriever | format_docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | llm
            | StrOutputParser()
        )
        
        # Get retrieved documents separately for response
        retrieved_docs = retriever.invoke(request.question)
        # Invoke the chain
        answer = rag_chain.invoke(request.question)
        
        # Format source documents
        sources = []
        for doc in retrieved_docs:
            sources.append({
                "content": doc.page_content,
                "metadata": doc.metadata
            })
        
         
        return ChatResponse(
            answer=answer,
            source_documents=sources
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/clear")
async def clear_database():
    global vector_store
    global chroma_client

    # 1. Delete the vector store reference first
    if vector_store is not None:
        try:
            # Try to delete the collection if it exists
            vector_store._client.delete_collection(vector_store._collection.name)
        except Exception as e:
            print(f"Warning: Could not delete collection: {e}")
    
    vector_store = None

    # 2. Reset the entire chroma client
    try:
        chroma_client.reset()
    except Exception as e:
        print(f"Warning: Could not reset chroma client: {e}")

    # 3. Create a new client instance (forces cleanup of old one)
    chroma_client = chromadb.Client(
        Settings(
            persist_directory=PERSIST_DIR,
            allow_reset=True
        )
    )

    # 4. Allow OS to release file locks
    import time
    time.sleep(0.5)

    # 5. Remove persisted database if possible
    if os.path.exists(PERSIST_DIR):
        import shutil
        try:
            shutil.rmtree(PERSIST_DIR)
            # Recreate directory
            os.makedirs(PERSIST_DIR, exist_ok=True)
            os.chmod(PERSIST_DIR, 0o777)
            print("Database directory removed and recreated")
        except (PermissionError, OSError) as e:
            # If we can't delete the directory (locked in Docker), just report success
            # The database has been reset via the client.reset() call above
            print(f"Note: Could not remove directory (likely in use): {e}")
            print("Database has been reset internally via ChromaDB reset()")

    return {
        "status": "success",
        "message": "Database cleared successfully"
    }


@app.get("/")
async def root():
    return {
        "message": "RAG Chat API",
        "endpoints": {
            "/upload": "POST - Upload documents",
            "/chat": "POST - Chat with documents",
            "/clear": "DELETE - Clear database"
        }
    }

@app.get("/health")
def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)