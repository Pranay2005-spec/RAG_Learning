import time
from langchain_chroma import Chroma
from embedding import chunks, embeddings

# Create / connect to ChromaDB
vector_store = Chroma(
    collection_name="python_notes",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

# Process chunks in batches
batch_size = 40

for start in range(0, len(chunks), batch_size):
    batch = chunks[start : start + batch_size]

    ids = [str(i) for i in range(start, start + len(batch))]

    vector_store.add_documents(documents=batch, ids=ids)

    print(f"Indexed {start + len(batch)} / {len(chunks)} chunks")

    # Wait between batches to respect API rate limits
    if start + batch_size < len(chunks):
        print("Waiting 30 seconds...")
        time.sleep(30)

print("\nDatabase created successfully!")
print("Total records:", vector_store._collection.count())
