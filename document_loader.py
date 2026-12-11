from langchain_community.document_loaders import TextLoader

loader = TextLoader("notes.txt")

documents = loader.load()
for doc in documents:
    print("Content:", doc.page_content)
    print("Metadata:", doc.metadata)