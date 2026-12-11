# import os
# from dotenv import load_dotenv
# from langchain_groq import ChatGroq

# load_dotenv()

# api_key = os.getenv("GROQ_API_KEY")

# llm = ChatGroq(
#     model = "openai/gpt-oss-20b",
#     temperature= 0.7,
#     api_key=api_key
# )

# response = llm.invoke("who is Iron Man?")
# print(response.content)
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import (ChatPromptTemplate, MessagesPlaceholder)
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("api key not found")

llm = ChatGroq(
    model = "openai/gpt-oss-20b",
    api_key=api_key,
    temperature=0.7
)

prompt = ChatPromptTemplate.from_messages([
    ("system","""
        You are an AI Study Assistant.
        Explain technical concepts in simple language.
        Remember the previous conversation when answering.
    """),

    MessagesPlaceholder(variable_name="chat_history"),
    ("human","{question}")
])

chain = prompt | llm | StrOutputParser()

chat_history = []

print("AI Study Assistant started!")
print("Type 'exit' to stop.\n")

while True:
    question = input("You: ")

    if(question.lower() == 'exit'):
        break

    response = chain.invoke({
        "question" : question,
        "chat_history" : chat_history
    })

    print("\nAI:", response, "\n")

    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=response))

