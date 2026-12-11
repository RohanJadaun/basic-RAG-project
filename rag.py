import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("API ke is not found")

# initialise LLM
llm = ChatGroq(
    model = "openai/gpt-oss-20b",
    api_key=api_key,
    temperature=0.7
)

#pdf - loader
loader = TextLoader("notes.txt", encoding="utf-8")
documents = loader.load()

# split doc into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 50
)

chunks = splitter.split_documents(documents)

#5 initialise embedding model
embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

#6 store chunks in chroma
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings
)

#7 create Retriever
retriever = vectorstore.as_retriever(
    search_kwargs = {"k" : 3}
)

# 8. Create prompt
prompt = ChatPromptTemplate.from_template("""
Answer the question using only the context provided.

If the answer is not available in the context,
say that you could not find it in the document.

Context:
{context}

Question:
{question}

Answer:
""")

# 9. Format retrieved documents
def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )

# 10. Build RAG chain
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# 11. Ask questions
while True:
    question = input("\nAsk about your PDF (type exit to stop): ")

    if question.lower() == "exit":
        break

    response = rag_chain.invoke(question)

    print("\nAI Answer:\n")
    print(response)


