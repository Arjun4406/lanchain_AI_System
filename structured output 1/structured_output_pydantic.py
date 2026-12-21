from langchain_groq import ChatGroq
from dotenv import load_dotenv
from pydantic import BaseModel,Field
from typing import Optional,Literal


load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.7,
    max_tokens=500
)

class review(BaseModel):
    name:Optional[str]=Field(default=None,description=" name of the reviewer")
    summary :str=Field(...,description="generate a summary of the review")
    sentiments:Literal["positive","negative","Nutral"]=Field(...,description="tell the sentiment of the review")

structured_model = model.with_structured_output(
    review,
    method="json_schema"
)

result=structured_model.invoke(
    """ am extremely satisfied with this product. The quality is excellent, it is easy to use, and it offers great value for money. I would definitely recommend it to others."""
)
print(result.sentiments)