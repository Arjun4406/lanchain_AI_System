from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.7,
    max_tokens=500
)
# schema
json_schema = {
  "title": "Review",
  "type": "object",
  "properties": { 
    "summary": {
      "type": "string",
      "description": "A brief summary of the review"
    },
    "sentiment": {
      "type": "string",
      "enum": ["positive", "negetive","nutral"],
      "description": "Return sentiment of the review either negative, positive or neutral"
    },
    "name": {
      "type": ["string", "null"],
      "description": "Write the name of the reviewer"
    }
  },
  "required": ["summary", "sentiment"]
}


structured_model = model.with_structured_output(json_schema)

result=structured_model.invoke(
    """ I am extremely satisfied with this product. The quality is excellent, it is easy to use, and it offers great value for money. I would definitely recommend it to others."""
)
print(result['sentiment'])