from langchain_chroma import Chroma
from embedding import embeddings

# Connect to the existing ChromaDB
vector_store = Chroma(
    collection_name="python_notes",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

# Ask a question
question = "What are Python dictionaries?"

# Retrieve the 3 most relevant chunks
results = vector_store.similarity_search(query=question, k=3)

# Print retrieved results
for i, document in enumerate(results):
    print(f"\nResult {i + 1}")
    print("Content:", document.page_content)
    print("Metadata:", document.metadata)
    print("-" * 50)
