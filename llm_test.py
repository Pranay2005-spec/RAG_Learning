from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_retries=0)

prompt = """
Explain Python dictionaries in simple language.

Follow this format:
1. Use a clear heading.
2. Explain the concept in a short paragraph.
3. Give one simple Python code example.
4. Explain the example.
5. Use bullet points for important features.

Keep the answer neat, structured and beginner-friendly.
"""

try:
    response = llm.invoke(prompt)

    print("\n" + "=" * 55)
    print("             PYTHON STUDY ASSISTANT")
    print("=" * 55 + "\n")

    content = response.content

    if isinstance(content, list):
        for block in content:
            if block.get("type") == "text":
                print(block["text"])
    else:
        print(content)

    print("\n" + "=" * 55)

except Exception as e:
    print("Error:", e)
