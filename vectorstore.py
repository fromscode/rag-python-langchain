from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS

from lc_ingest import prepare_documents

def vectorize(file_path:str):
    chunks = prepare_documents(file_path)

    return FAISS.from_documents(documents=chunks, embedding=FastEmbedEmbeddings())

if __name__ == '__main__':
    store = vectorize('data.txt')
    