
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.3,
    api_key=os.getenv("GROQ_API_KEY")
)

# Define output structure using Field
class Quiz(BaseModel):
    question: str = Field(description="The quiz question")
    options: list[str] = Field(description="Exactly four answer options")
    correct_answer: str = Field(description="The correct option")
    explanation: str = Field(description="Explanation of the correct answer")

# Structured output
structured_llm = llm.with_structured_output(Quiz)

# Generate quiz
result = structured_llm.invoke(
    "Generate one beginner-level MCQ about Python decorators "
    "with exactly four options."
)

print("Question:", result.question)

print("\nOptions:")
for option in result.options:
    print("-", option)

print("\nCorrect Answer:", result.correct_answer)
print("\nExplanation:", result.explanation)
