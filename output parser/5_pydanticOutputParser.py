from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel,Field
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.5,
    max_tokens=2000,
    include_reasoning=True
)

class person(BaseModel):

    name:str=Field(description="name of the person")
    age:int=Field(gt=0,le=100,description=" age of the person")
    city:str=Field(description=" name of the sity person belong")


parser=PydanticOutputParser(pydantic_object=person)

template1=PromptTemplate(
    template="generate the name ,age and city of a fictional {place} person \n {format_instruction}",
    input_variables=['place'],

    partial_variables={'format_instruction':parser.get_format_instructions()}
)

prompt1=template1.invoke({'place':"indian"})
print(prompt1)

result=model.invoke(prompt1)

final_res= parser.parse(result.content)

print(final_res)
