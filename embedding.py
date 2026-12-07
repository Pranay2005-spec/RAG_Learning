from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# Load PDF
loader = PyPDFLoader("documents/python_notes.pdf")
pages = loader.load()

# Split PDF into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

chunks = splitter.split_documents(pages)

# Initialize embedding model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

print("Total chunks:", len(chunks))


# Example: Generate an embedding for a custom sentence

text = "Python dictionaries store data in key-value pairs."

vector = embeddings.embed_query(text)

print("\nOriginal text:", text)
print("Vector dimensions:", len(vector))
print("First 10 vector values:", vector[:10])
