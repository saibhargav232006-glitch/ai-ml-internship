from langchain_community.document_loaders import PyPDFLoader
docs = PyPDFLoader("sample.pdf").load()
print(docs[0].page_content[:200])