from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

from embedding import embeddings

load_dotenv()

# 1. Connect to ChromaDB
vector_store = Chroma(
    collection_name="python_notes",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

# 2. Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_retries=0)

# 3. Create prompt template
prompt = ChatPromptTemplate.from_template("""
You are a helpful Python study assistant.

Answer the question using only the provided context.

If the answer is not available in the context,
say that the information is not available in the PDF.

Context:
{context}

Question:
{question}

Give a clear, structured and beginner-friendly answer.
""")

# 4. Get question from user
question = input("\nAsk your Python question: ")

# 5. Retrieve relevant chunks
results = vector_store.similarity_search(query=question, k=3)

# 6. Combine retrieved chunks into context
context = "\n\n".join(document.page_content for document in results)

# 7. Insert context and question into prompt
formatted_prompt = prompt.invoke({"context": context, "question": question})

# 8. Send prompt to Gemini
response = llm.invoke(formatted_prompt)

# 9. Extract generated answer
content = response.content

if isinstance(content, list):
    answer = "\n".join(
        block["text"]
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )
else:
    answer = content

# 10. Display answer
print("\n" + "=" * 55)
print("             PYTHON STUDY ASSISTANT")
print("=" * 55)
print("\n" + answer)
print("\n" + "=" * 55)
