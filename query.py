import sys
from vectorstore import vectorize

def main():
    store = vectorize('data.txt')
    query = " ".join(sys.argv[1:])
    top_k = store.similarity_search(query, k=2)
    return top_k


if __name__ == "__main__":
    top_k = main()
    for doc in top_k:
        print(doc.page_content)