from langchain_openai  import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model="gpt-4.1-2025-04-14" , temperature=0.7, max_tokens=30)

result = model.invoke("Hello, write a poem on my wife her name is Afra Anjum")

print(result.content)