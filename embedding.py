from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

# 1. Load PDF
loader = PyPDFLoader("documents/python_notes.pdf")
pages = loader.load()

# 2. Split PDF into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

chunks = splitter.split_documents(pages)

# 3. Initialize Gemini embedding model
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

print("Total pages:", len(pages))
print("Total chunks:", len(chunks))
