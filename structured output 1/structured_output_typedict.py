from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.7,
    max_tokens=500
)

 # schema 
class review(TypedDict):
    summary:str
    sentiment:str

structured_model = model.with_structured_output(
    review,
    method="json_schema"
)

result=structured_model.invoke(
    "I have been using these earbuds for a few weeks now, and overall, I'm quite satisfied with the purchase. The sound quality is good, bass is decent, and battery backup is impressive. They are comfortable to wear for long periods, and the connectivity is quick. The only downside is that the microphone quality could be better during calls. Considering the price, these are a good option for everyday use. Worth buying!"
)
print(result)