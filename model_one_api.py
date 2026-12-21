from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()
 
model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.7,
    max_tokens=500
)
while(True):

    user_input=input("enter query: ")
    turn_off=["bye","exit","close","terminate"]
    if user_input.strip().lower() in turn_off:
        print("session terminated")
        break
    result = model.invoke(user_input)

    print(result.content)
