
import streamlit as st
import os
from pathlib import Path
import pandas as pd
import tempfile
from typing import List, Dict

# LangChain imports - UPDATED for latest version
from langchain_community.document_loaders import PyPDFLoader, UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_anthropic import ChatAnthropic

# Set page config
st.set_page_config(page_title="High-Accuracy RAG System", layout="wide")

# Initialize session state
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'qa_chain' not in st.session_state:
    st.session_state.qa_chain = None
if 'retriever' not in st.session_state:
    st.session_state.retriever = None
if 'document_metadata' not in st.session_state:
    st.session_state.document_metadata = {}
if 'excel_data' not in st.session_state:
    st.session_state.excel_data = None

def process_excel(file) -> tuple:
    """Process Excel file and create searchable content"""
    df = pd.read_excel(file)
    documents = []
    
    # Add column information
    col_info = f"Excel file contains columns: {', '.join(df.columns.tolist())}\n"
    col_info += f"Total rows: {len(df)}\n\n"
    
    # Add summary statistics for numeric columns
    numeric_cols = df.select_dtypes(include=['number']).columns
    if len(numeric_cols) > 0:
        col_info += "Numeric column statistics:\n"
        for col in numeric_cols:
            col_info += f"- {col}: min={df[col].min()}, max={df[col].max()}, mean={df[col].mean():.2f}\n"
    
    documents.append({
        'content': col_info,
        'metadata': {'type': 'excel_summary', 'source': 'excel'}
    })
    
    # Add row-by-row information (for smaller datasets)
    if len(df) <= 1000:
        for idx, row in df.iterrows():
            row_text = f"Row {idx + 1}:\n"
            for col in df.columns:
                row_text += f"  {col}: {row[col]}\n"
            documents.append({
                'content': row_text,
                'metadata': {'type': 'excel_row', 'row_number': idx + 1, 'source': 'excel'}
            })
    else:
        # For large datasets, create chunks
        chunk_size = 100
        for i in range(0, len(df), chunk_size):
            chunk = df.iloc[i:i+chunk_size]
            chunk_text = f"Data rows {i+1} to {min(i+chunk_size, len(df))}:\n"
            chunk_text += chunk.to_string()
            documents.append({
                'content': chunk_text,
                'metadata': {'type': 'excel_chunk', 'start_row': i+1, 'source': 'excel'}
            })
    
    return documents, df

def process_pdf(file) -> List[Dict]:
    """Process PDF file"""
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
        tmp.write(file.read())
        tmp_path = tmp.name
    
    loader = PyPDFLoader(tmp_path)
    pages = loader.load()
    os.unlink(tmp_path)
    
    documents = []
    for page in pages:
        documents.append({
            'content': page.page_content,
            'metadata': {'type': 'pdf', 'page': page.metadata.get('page', 0), 'source': 'pdf'}
        })
    
    return documents

def process_word(file) -> List[Dict]:
    """Process Word document"""
    with tempfile.NamedTemporaryFile(delete=False, suffix='.docx') as tmp:
        tmp.write(file.read())
        tmp_path = tmp.name
    
    loader = UnstructuredWordDocumentLoader(tmp_path)
    docs = loader.load()
    os.unlink(tmp_path)
    
    documents = []
    for doc in docs:
        documents.append({
            'content': doc.page_content,
            'metadata': {'type': 'word', 'source': 'word'}
        })
    
    return documents

def process_code(file) -> List[Dict]:
    """Process code files"""
    content = file.read().decode('utf-8')
    file_ext = Path(file.name).suffix
    
    documents = []
    
    # Add full file content
    documents.append({
        'content': f"Full code file ({file.name}):\n\n{content}",
        'metadata': {'type': 'code', 'language': file_ext, 'section': 'full', 'source': 'code'}
    })
    
    # Split by functions/classes for better retrieval
    lines = content.split('\n')
    current_section = []
    section_name = "global"
    
    for line in lines:
        if line.strip().startswith(('def ', 'class ', 'function ', 'const ', 'let ', 'var ')):
            if current_section:
                documents.append({
                    'content': '\n'.join(current_section),
                    'metadata': {'type': 'code', 'language': file_ext, 'section': section_name, 'source': 'code'}
                })
            current_section = [line]
            section_name = line.strip().split('(')[0].split()[1] if '(' in line else line.strip()
        else:
            current_section.append(line)
    
    if current_section:
        documents.append({
            'content': '\n'.join(current_section),
            'metadata': {'type': 'code', 'language': file_ext, 'section': section_name, 'source': 'code'}
        })
    
    return documents

def create_vector_store(documents: List[Dict], embeddings):
    """Create FAISS vector store from documents"""
    docs = [Document(page_content=doc['content'], metadata=doc['metadata']) for doc in documents]
    
    # Split documents for better retrieval
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    
    split_docs = text_splitter.split_documents(docs)
    vector_store = FAISS.from_documents(split_docs, embeddings)
    
    return vector_store

def create_qa_chain(vector_store, api_key: str):
    """Create QA chain with custom prompt using LCEL"""
    
    template = """You are a highly accurate document analysis assistant. Answer questions ONLY based on the provided context. 

IMPORTANT INSTRUCTIONS:
- For Excel data: You can perform calculations, find patterns, identify anomalies, and analyze the data
- For text documents (PDF/Word): Answer EXACTLY from the text provided, use direct quotes when possible
- For code: Provide debugging help, explain code functionality, and suggest improvements
- If the answer is not in the context, clearly state "I cannot find this information in the provided documents"
- Always cite which part of the document your answer comes from

Context:
{context}

Question: {question}

Answer (be precise and cite sources):"""
    
    prompt = PromptTemplate(template=template, input_variables=["context", "question"])
    
    llm = ChatAnthropic(
        anthropic_api_key=api_key,
        model_name="claude-sonnet-4-20250514",
        temperature=0
    )
    
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    # Create RAG chain using LCEL
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain, retriever

# UI
st.title("🎯 High-Accuracy RAG System")
st.markdown("Upload documents (Excel, PDF, Word, Code) and ask precise questions")

# Sidebar
with st.sidebar:
    st.header("Configuration")
    
    api_key = st.text_input("Anthropic API Key", type="password", help="Enter your Anthropic API key")
    
    st.header("Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose files",
        accept_multiple_files=True,
        type=['xlsx', 'xls', 'pdf', 'docx', 'doc', 'py', 'js', 'java', 'cpp', 'c', 'txt']
    )
    
    if st.button("Process Documents") and uploaded_files and api_key:
        with st.spinner("Processing documents..."):
            all_documents = []
            
            for file in uploaded_files:
                file_ext = Path(file.name).suffix.lower()
                
                try:
                    if file_ext in ['.xlsx', '.xls']:
                        docs, df = process_excel(file)
                        st.session_state.excel_data = df
                        all_documents.extend(docs)
                        st.success(f"✓ Processed Excel: {file.name}")
                    elif file_ext == '.pdf':
                        docs = process_pdf(file)
                        all_documents.extend(docs)
                        st.success(f"✓ Processed PDF: {file.name}")
                    elif file_ext in ['.docx', '.doc']:
                        docs = process_word(file)
                        all_documents.extend(docs)
                        st.success(f"✓ Processed Word: {file.name}")
                    elif file_ext in ['.py', '.js', '.java', '.cpp', '.c', '.txt']:
                        docs = process_code(file)
                        all_documents.extend(docs)
                        st.success(f"✓ Processed Code: {file.name}")
                    
                    st.session_state.document_metadata[file.name] = {
                        'type': file_ext,
                        'size': file.size
                    }
                except Exception as e:
                    st.error(f"Error processing {file.name}: {str(e)}")
            
            if all_documents:
                # Create embeddings and vector store
                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
                st.session_state.vector_store = create_vector_store(all_documents, embeddings)
                st.session_state.qa_chain, st.session_state.retriever = create_qa_chain(
                    st.session_state.vector_store, api_key
                )
                st.success(f"✓ Created knowledge base with {len(all_documents)} document sections")

# Main area
if st.session_state.document_metadata:
    st.subheader("📚 Loaded Documents")
    cols = st.columns(len(st.session_state.document_metadata))
    for idx, (name, meta) in enumerate(st.session_state.document_metadata.items()):
        with cols[idx]:
            st.metric(name, f"{meta['size']/1024:.1f} KB", meta['type'])

# Display Excel data if available
if st.session_state.excel_data is not None:
    with st.expander("📊 View Excel Data"):
        st.dataframe(st.session_state.excel_data, use_container_width=True)

# Question answering
if st.session_state.qa_chain:
    st.subheader("💬 Ask Questions")
    
    # Example questions
    doc_types = [meta['type'] for meta in st.session_state.document_metadata.values()]
    
    example_questions = []
    if '.xlsx' in doc_types or '.xls' in doc_types:
        example_questions.extend([
            "What are the column names and summary statistics?",
            "Find any anomalies or outliers in the data",
            "Calculate the average of [column name]",
            "Which rows have the highest/lowest values?"
        ])
    if '.pdf' in doc_types or '.docx' in doc_types:
        example_questions.extend([
            "Summarize the main points of the document",
            "What does the document say about [topic]?",
            "Find specific quotes about [topic]"
        ])
    if any(ext in doc_types for ext in ['.py', '.js', '.java', '.cpp']):
        example_questions.extend([
            "Explain what this code does",
            "Are there any bugs or issues in the code?",
            "Suggest improvements for this code",
            "What does the [function name] function do?"
        ])
    
    if example_questions:
        st.markdown("**Example questions:**")
        for q in example_questions[:4]:
            st.markdown(f"- {q}")
    
    question = st.text_input("Enter your question:", placeholder="Ask anything about your documents...")
    
    if question:
        with st.spinner("Analyzing documents..."):
            try:
                # Get answer from chain
                answer = st.session_state.qa_chain.invoke(question)
                
                # Get source documents
                source_docs = st.session_state.retriever.get_relevant_documents(question)
                
                st.markdown("### Answer")
                st.write(answer)
                
                with st.expander("📄 View Source Documents"):
                    for idx, doc in enumerate(source_docs):
                        st.markdown(f"**Source {idx + 1}** (Type: {doc.metadata.get('type', 'unknown')})")
                        st.text(doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content)
                        st.divider()
            except Exception as e:
                st.error(f"Error: {str(e)}")

else:
    st.info("👈 Upload documents and enter your API key in the sidebar to get started")
    
    st.markdown("""
    ### Features:
    
    **📊 Excel Files:**
    - Understand data structure and columns
    - Calculate statistics and aggregations
    - Find anomalies and patterns
    - Answer data-specific questions
    
    **📄 PDF/Word Documents:**
    - Extract exact text and quotes
    - Answer questions from document content
    - Maintain high accuracy with source citations
    
    **💻 Code Files:**
    - Debug and explain code
    - Suggest improvements
    - Answer functionality questions
    - Identify issues
    """)

# Footer
st.divider()
st.markdown("Built with LangChain, FAISS, and Claude Sonnet 4")