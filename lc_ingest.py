from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def prepare_documents(file_path: str):
    print(f"Loading document {file_path}")

    loader = TextLoader(file_path)
    raw_document = loader.load()

    print(f"Loaded {len(raw_document)} documents")
    print(f"Total characters: {len(raw_document[0].page_content)}")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=150,
        chunk_overlap=30,
        length_function=len,
        is_separator_regex=False
    )

    chunks = text_splitter.split_documents(raw_document)
    print(f"Succesfully splitted into {len(chunks)} chunks")
    return chunks


if __name__ == "__main__":
    docs = prepare_documents('data.txt')
    print("\n-------------Chunk Inspection-------------")
    for i, doc in enumerate(docs):
        print(f"Chunk {i+1}: {doc.page_content}")
