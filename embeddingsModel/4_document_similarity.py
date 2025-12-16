from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=300)

document = [
    "Rohit Sharma – An accomplished opening batsman known for elegant stroke play and record-breaking double centuries in limited-overs cricket.",

"Virat Kohli – A highly consistent top-order batsman recognized for exceptional run-scoring ability across all formats.",

"Jasprit Bumrah – A fast bowler distinguished by unorthodox action, accuracy, and effectiveness in all phases of the game.",

"Ravindra Jadeja – A versatile all-rounder contributing with disciplined spin bowling, reliable batting, and elite fielding.",

"KL Rahul – A technically sound batsman capable of adapting to multiple roles across formats, including wicketkeeping duties."
]

query=str(input("Enter cricketer name "))

doc_embeddings = embeddings.embed_documents(document)

query_embeddings = embeddings.embed_query(query)

#[[0.38665824 0.36657023 0.3751353  0.36589659 0.46838587]]
scores = cosine_similarity([query_embeddings], doc_embeddings)[0] # return is 2D list but we need simple list so [0]

# sort the score by 2nd argument and get the highest value

index,score = sorted(list(enumerate(scores)),key=lambda x:x[1])[-1]

print(document[index])

print("score ",score)



