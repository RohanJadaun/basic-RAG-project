from langchain_core.runnables import RunnableParallel, RunnableLambda


def count_words(text):
    return len(text.split())

def make_upper(text):
    return text.upper()

parallel_chain = RunnableParallel({
    "word count: ": RunnableLambda(count_words),
    "upper case: ": RunnableLambda(make_upper)
})

result = parallel_chain.invoke("Learning LangChain step by step")

print(result)