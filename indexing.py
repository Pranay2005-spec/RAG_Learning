from langchain_chroma import Chroma
from embedding import chunks, embeddings

# Store documents in ChromaDB
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    ids=[str(i) for i in range(len(chunks))],
    persist_directory="./chroma_db",
)

print("Database created successfully!")
print("Total records:", vector_store._collection.count())
