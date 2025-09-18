# LangChain RAG Lab 🧠📚

A comprehensive demonstration project showcasing **Retrieval-Augmented Generation (RAG)** implementation using LangChain, OpenAI embeddings, and FAISS vector store. This project demonstrates how to build a question-answering system that can retrieve relevant information from documents and generate contextually accurate responses.

## 🎯 Project Overview

This project implements a complete RAG (Retrieval-Augmented Generation) pipeline that allows you to:
- Load and process text documents
- Create semantic embeddings for efficient similarity search
- Store document vectors in a FAISS vector database
- Retrieve relevant context based on user queries
- Generate intelligent responses using OpenAI's GPT models

### What is RAG?

RAG combines two key components:
- **Retrieval**: Finding relevant information from your document collection using semantic similarity
- **Generation**: Using an LLM to generate answers based on the retrieved context

This approach allows LLMs to work with external knowledge dynamically, without loading everything into the model's memory, making it perfect for:
- Document Q&A systems
- Knowledge base querying
- Content-aware chatbots
- Research assistance tools

## 🏗️ Technical Architecture

### RAG Pipeline Components

```
1. Document Loading → DocumentLoader
2. Text Splitting → TextSplitter  
3. Text Embedding → Embeddings
4. Vector Storage → VectorStore (FAISS)
5. Retrieval → Retriever
6. LLM Integration → RetrievalQA Chain
```

### Detailed Workflow

1. **Document Ingestion & Splitting**
   - Documents are loaded using `TextLoader`
   - Large documents are split into manageable chunks (e.g., 10,000-word doc → 20 chunks of 500 words each)
   - Each chunk is small enough for embeddings and context windows

2. **Embedding**
   - Each text chunk is converted into a high-dimensional vector using `OpenAIEmbeddings`
   - Vectors represent semantic meaning, enabling similarity search (not exact text matching)

3. **Vector Store/Indexing**
   - All vectors are stored in FAISS (Facebook AI Similarity Search) vector database
   - Enables fast retrieval of most relevant chunks for any query

4. **Query & Retrieval**
   - User questions are embedded into vectors
   - Vector store finds closest matching document chunks using semantic similarity
   - This constitutes the "retrieval" component of RAG

5. **Generation (LLM)**
   - Retrieved chunks are sent as context to the LLM (`ChatOpenAI`)
   - LLM generates answers using the question + retrieved context
   - This constitutes the "generation" component of RAG

## 🛠️ Technical Specifications

### Dependencies

- **Python**: ≥3.10
- **LangChain**: ≥0.3.27 (Core framework for LLM applications)
- **LangChain Community**: ≥0.3.29 (Community integrations)
- **LangChain OpenAI**: ≥0.3.33 (OpenAI integrations)
- **FAISS**: ≥1.12.0 (Vector similarity search)
- **OpenAI**: ≥1.108.0 (OpenAI API client)
- **TikToken**: ≥0.11.0 (Token counting for OpenAI models)

### Key Components

| Component | Purpose | Implementation |
|-----------|---------|----------------|
| `TextLoader` | Document loading | Loads text files into LangChain documents |
| `RecursiveCharacterTextSplitter` | Text chunking | Splits documents with configurable size and overlap |
| `OpenAIEmbeddings` | Vector embeddings | Converts text to semantic vectors |
| `FAISS` | Vector storage | In-memory vector database for similarity search |
| `RetrievalQA` | RAG chain | Combines retrieval and generation |
| `ChatOpenAI` | Language model | GPT-4o-mini for response generation |

## 📦 Installation and Setup

### Prerequisites

- Python 3.10 or higher
- OpenAI API key
- UV package manager (recommended) or pip

### Step 1: Install UV Package Manager

**macOS/Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows:**
```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Keep UV updated:**
```bash
uv self update
```

### Step 2: Setup Project

```bash
cd langchain-rag-lab
```

### Step 3: Install Dependencies

```bash
uv sync
```

### Step 4: Activate Virtual Environment

**macOS/Linux:**
```bash
source .venv/bin/activate
```

**Windows:**
```bash
.venv\Scripts\activate
```

### Step 5: Configure OpenAI API Key

**macOS/Linux:**
```bash
export OPENAI_API_KEY="your_api_key_here"
```

**Windows PowerShell:**
```powershell
$env:OPENAI_API_KEY="your_api_key_here"
```

**Alternative: Create `.env` file**
```bash
echo "OPENAI_API_KEY=your_api_key_here" > .env
```

## 🚀 Usage Guidelines

### Basic Usage

Run the demo with the provided sample document:

```bash
uv run python main.py
```

### Understanding the Code

The `main.py` file demonstrates a complete RAG implementation:

```python
# 1. Load documents
loader = TextLoader("my_docs.txt")
docs = loader.load()

# 2. Split documents into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
splits = splitter.split_documents(docs)

# 3. Create embeddings
embeddings = OpenAIEmbeddings()

# 4. Build vector store
vectorstore = FAISS.from_documents(splits, embeddings)

# 5. Create retriever
retriever = vectorstore.as_retriever()

# 6. Build RAG chain
llm = ChatOpenAI(model="gpt-4o-mini")
qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# 7. Query the system
result = qa.run("What is this document about?")
```

### Custom Document Processing

To use your own documents:

1. **Replace the document file:**
   ```python
   loader = TextLoader("path/to/your/document.txt")
   ```

2. **Support multiple file formats:**
   ```python
   from langchain_community.document_loaders import PyPDFLoader, CSVLoader
   
   # For PDF files
   loader = PyPDFLoader("document.pdf")
   
   # For CSV files
   loader = CSVLoader("data.csv")
   ```

3. **Load multiple documents:**
   ```python
   from langchain_community.document_loaders import DirectoryLoader
   
   loader = DirectoryLoader("./docs", glob="*.txt")
   docs = loader.load()
   ```

## ⚙️ Configuration Options

### Text Splitting Configuration

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,        # Maximum chunk size in characters
    chunk_overlap=50,      # Overlap between chunks for context preservation
    length_function=len,   # Function to measure chunk length
    separators=["\n\n", "\n", " ", ""]  # Hierarchy of split points
)
```

### Embedding Configuration

```python
embeddings = OpenAIEmbeddings(
    model="text-embedding-ada-002",  # Embedding model
    openai_api_key="your-key",       # API key (optional if set in env)
    chunk_size=1000,                 # Batch size for API calls
    max_retries=3                    # Retry attempts for failed requests
)
```

### FAISS Vector Store Configuration

```python
vectorstore = FAISS.from_documents(
    documents=splits,
    embedding=embeddings,
    distance_strategy=DistanceStrategy.COSINE  # Similarity metric
)
```

### Retriever Configuration

```python
retriever = vectorstore.as_retriever(
    search_type="similarity",        # Search strategy
    search_kwargs={"k": 4}          # Number of chunks to retrieve
)

# Alternative: Similarity with score threshold
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.5, "k": 4}
)
```

### LLM Configuration

```python
llm = ChatOpenAI(
    model="gpt-4o-mini",        # Model name
    temperature=0.7,            # Creativity (0-1)
    max_tokens=1000,           # Maximum response length
    openai_api_key="your-key"  # API key (optional if set in env)
)
```

### RAG Chain Configuration

```python
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",         # How to combine retrieved docs
    retriever=retriever,
    return_source_documents=True,  # Include source references
    verbose=True               # Show intermediate steps
)
```

## 💾 Persistent Vector Storage

By default, the FAISS vector store exists only in memory. To persist it:

### Save Vector Store

```python
# Save to disk
vectorstore.save_local("faiss_index")
```

### Load Vector Store

```python
# Load from disk
new_vectorstore = FAISS.load_local(
    "faiss_index", 
    embeddings, 
    allow_dangerous_deserialization=True
)
```

This creates a `faiss_index/` directory in your project folder containing the serialized vector database.

## 🔧 Advanced Configuration

### Custom Prompt Templates

```python
from langchain.prompts import PromptTemplate

template = """Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

{context}

Question: {question}
Helpful Answer:"""

QA_CHAIN_PROMPT = PromptTemplate.from_template(template)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
)
```

### Memory and Conversation History

```python
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

qa = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory
)
```

### Multiple Document Types

```python
from langchain_community.document_loaders import (
    TextLoader, PyPDFLoader, CSVLoader, UnstructuredWordDocumentLoader
)

def load_documents(file_path):
    if file_path.endswith('.txt'):
        return TextLoader(file_path).load()
    elif file_path.endswith('.pdf'):
        return PyPDFLoader(file_path).load()
    elif file_path.endswith('.csv'):
        return CSVLoader(file_path).load()
    elif file_path.endswith('.docx'):
        return UnstructuredWordDocumentLoader(file_path).load()
```

## 🔍 Example Queries

Based on the included sample document about Japanese mythology:

```python
queries = [
    "What is this document about?",
    "Who are Izanagi and Izanami?",
    "How were the Japanese islands created?",
    "What happened when Izanagi went to the underworld?",
    "Who are the three most important deities born from Izanagi?",
    "What is the significance of Amaterasu in Japanese culture?"
]

for query in queries:
    result = qa.run(query)
    print(f"Q: {query}")
    print(f"A: {result}\n")
```

## 🚨 Error Handling and Troubleshooting

### Common Issues

1. **OpenAI API Key not set:**
   ```
   Error: You didn't provide an API key
   ```
   **Solution:** Set the `OPENAI_API_KEY` environment variable

2. **Memory issues with large documents:**
   ```
   Error: Out of memory
   ```
   **Solution:** Reduce `chunk_size` or process documents in batches

3. **FAISS installation issues:**
   ```
   Error: No module named 'faiss'
   ```
   **Solution:** Install with `uv add faiss-cpu` or `uv add faiss-gpu`

### Performance Optimization

- **Batch processing:** Process multiple documents simultaneously
- **Chunk size tuning:** Balance between context and performance
- **Model selection:** Use appropriate embedding and LLM models for your use case
- **Caching:** Implement caching for repeated queries

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [LangChain](https://langchain.com/) for the excellent RAG framework
- [OpenAI](https://openai.com/) for embeddings and language models
- [Facebook Research](https://github.com/facebookresearch/faiss) for FAISS vector search
- [Astral](https://astral.sh/) for the UV package manager

## 📚 Additional Resources

- [LangChain Documentation](https://python.langchain.com/docs/get_started/introduction)
- [OpenAI API Documentation](https://platform.openai.com/docs)
- [FAISS Documentation](https://github.com/facebookresearch/faiss/wiki)
- [RAG Best Practices](https://python.langchain.com/docs/use_cases/question_answering)

---

**Built with ❤️ using LangChain and OpenAI**
