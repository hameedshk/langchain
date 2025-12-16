from langchain_openai import OpenAIEmbeddings

from dotenv import load_dotenv

load_dotenv()

docs = ["hi my name is hameed","I want very good salary"]
embeddings = OpenAIEmbeddings( model="text-embedding-3-large" , dimensions=32 )

result =embeddings.embed_documents(docs)

print (str(result))

print(result.__len__())