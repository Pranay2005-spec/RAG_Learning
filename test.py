from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

text = "Python dictionaries store data in key-value pairs."

vector = embeddings.embed_query(text)

print("Original text:", text)
print("Vector dimensions:", len(vector))
print("First 10 values:", vector[:10])
