import os
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
import openai

from dotenv import load_dotenv
load_dotenv()

# -----------------------------
# Azure OpenAI environment setup
# -----------------------------
os.environ["OPENAI_API_KEY"] = os.getenv("AZURE_OPENAI_KEY")
os.environ["OPENAI_API_TYPE"] = "azure"
os.environ["OPENAI_API_BASE"] = os.getenv("AZURE_OPENAI_BASE")
os.environ["OPENAI_API_VERSION"] = os.getenv("AZURE_OPENAI_API_VERSION", "2023-07-01-preview")

AZURE_EMBEDDINGS_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT")  # e.g., "text-embedding-3-large"
AZURE_CHAT_DEPLOYMENT = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")  # e.g., "gpt-4.1"

# -----------------------------
# Document class replacement
# -----------------------------
class Document:
    def __init__(self, page_content, metadata=None, embedding=None):
        self.page_content = page_content
        self.metadata = metadata or {}
        self.embedding = embedding

# -----------------------------
# Step 1: Load documents
# -----------------------------
urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

docs = [WebBaseLoader(url).load() for url in urls]
docs_list = [item for sublist in docs for item in sublist]

# -----------------------------
# Step 2: Split documents
# -----------------------------
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=250,
    chunk_overlap=0
)
doc_splits = text_splitter.split_documents(docs_list)

# -----------------------------
# Step 3: Azure embeddings function
# -----------------------------
def get_embeddings(texts):
    response = openai.Embedding.create(
        input=texts,
        engine=AZURE_EMBEDDINGS_DEPLOYMENT
    )
    return [item["embedding"] for item in response["data"]]

# -----------------------------
# Step 4: Build vector store
# -----------------------------
vectorstore = InMemoryVectorStore()
for doc in doc_splits:
    embedding = get_embeddings([doc.page_content])[0]
    vectorstore.add_documents([Document(page_content=doc.page_content, metadata=doc.metadata, embedding=embedding)])

# -----------------------------
# Step 5: Create retriever
# -----------------------------
retriever = vectorstore.as_retriever(k=6)

# -----------------------------
# Step 6: Azure Chat LLM wrapper
# -----------------------------
def azure_chat(messages, deployment_name=AZURE_CHAT_DEPLOYMENT, temperature=0):
    response = openai.ChatCompletion.create(
        engine=deployment_name,
        temperature=temperature,
        messages=messages
    )
    return response.choices[0].message.content.strip()

# -----------------------------
# Step 7: RAG query function
# -----------------------------
def rag_query(query):
    # Retrieve top relevant documents
    relevant_docs = retriever.get_relevant_documents(query)
    # Combine content as context
    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    # Prompt the Azure LLM
    messages = [
        {"role": "system", "content": "You are a helpful assistant that answers questions based on the provided context."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
    ]
    return azure_chat(messages)

# -----------------------------
# Step 8: Test the RAG pipeline
# -----------------------------
question = "What is an agent in AI?"
answer = rag_query(question)
print("Question:", question)
print("Answer:", answer)