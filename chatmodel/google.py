from langchain_google_genai import ChatGoogleGenerativeAI 
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=2, max_output_tokens=30)
result = model.invoke("Hello, be creative and advice me how to study better")
print(result)
print(result.content)