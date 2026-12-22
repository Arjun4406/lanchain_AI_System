from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.5,
    max_tokens=2000,
    # include_reasoning=False
)

template1=PromptTemplate(
    template="write a detail report on {topic} in paragraphs about 100-150 words",
    input_variables=['topic']
)

template2=PromptTemplate(
    template="summarize the text below in 30-35 words \n{text}",
    input_variables=['text']
)
parser=StrOutputParser()
chain=template1|model|parser|template2|model|parser

result= chain.invoke({'topic':'education'})

print(result)