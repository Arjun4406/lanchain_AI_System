from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.5,
    max_tokens=2000,
    include_reasoning=True
)

# schema creation

schema = [
    ResponseSchema(
        name="summary",
        description="A short summary of the product review"
    ),
    ResponseSchema(
        name="sentiment",
        description="Sentiment: Positive, Negative, Neutral, or Mixed"
    )
]

parser = StructuredOutputParser.from_response_schemas(schema)


input="""Very disappointing experience. The mouse frequently disconnects, the buttons sometimes stop responding, and battery life is much shorter than advertised. I expected much better quality. Would not recommend it."""

template=PromptTemplate(
    template="""
    Analyze the following product review.

    Extract:
    1. A short summary.
    2. The sentiment (Positive, Negative, Neutral, or Mixed).

    Do not respond to the customer.
    Only analyze the review.

    Review: {review}

    {format_instruction}
    """,
    input_variables=['review'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

chain=template|model|parser

result=chain.invoke({'review':input})

print(result)

#limitation-->NO data validation , for that we use PydanticOutputParser