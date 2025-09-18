# Install dependencies
# pip install langchain faiss-cpu openai tiktoken

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import TextLoader

# 1. Load documents
loader = TextLoader("my_docs.txt")  # replace with your file
docs = loader.load()

# 2. Split documents
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
splits = splitter.split_documents(docs)

# 3. Embed documents
embeddings = OpenAIEmbeddings()

# 4. Store in vector DB
vectorstore = FAISS.from_documents(splits, embeddings)

# 5. Create retriever
retriever = vectorstore.as_retriever()

# 6. Build RAG chain
llm = ChatOpenAI(model="gpt-4o-mini")
qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# 7. Ask questions
query = "What is this document about?"
result = qa.run(query)
print("Answer:", result)
