
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.5,
    max_tokens=2000,
    include_reasoning=False
)

# First LLM call
template1 = PromptTemplate(
    template="Explain {topic} in detail.",
    input_variables=["topic"]
)

prompt1 = template1.format(topic="radiation")

result = model.invoke(prompt1)

print("FIRST RESPONSE:")
print(repr(result.content))


# Second LLM call
template2 = PromptTemplate(
    template="Summarize the following text in 30 words:\n{text}",
    input_variables=["text"]
)

prompt2 = template2.format(text=result.content)


answer = model.invoke(prompt2)

print("\nSECOND RESPONSE:")
print(repr(answer.content))
