from dotenv import load_dotenv
from langchain_community.document_loaders import (
    CSVLoader,
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
)

from utils.timer import timer

# Load environment variables from .env file
load_dotenv()


def textLoader():
    """Loads and prints content from a text file."""
    loader = TextLoader("data/14_rag_doc.txt")
    docs = loader.load()
    print(docs)
    print(type(docs))
    print(docs[0].page_content)
    print(docs[0].metadata)


def pdfLoader():
    """Loads and prints content from a PDF file."""
    loader = PyPDFLoader("data/2312.10997v5.pdf")
    docs = loader.load()
    print(docs)


def directoryLoader():
    """Loads and prints metadata from all PDF files in a directory."""
    loader = DirectoryLoader(path="data", glob="*.pdf", loader_cls=PyPDFLoader)
    docs = loader.lazy_load()
    for documents in docs:
        print(documents.metadata)


def webLoader():
    """Loads and prints content from a web page."""
    url = "https://faiss.ai/index.html"
    loader = WebBaseLoader(url)
    docs = loader.load()
    print(docs)


def csvLoader():
    """Loads and prints data from a CSV file."""
    loader = CSVLoader(file_path="data/summary.csv")
    data = loader.load()
    print(data)


@timer
def main():
    """Main function to execute all loaders."""
    print(f"{' textLoader ':-^40}")
    textLoader()
    print(f"{' pdfLoader ':-^40}")
    pdfLoader()
    print(f"{' directoryLoader ':-^40}")
    directoryLoader()
    print(f"{' webLoader ':-^40}")
    webLoader()
    print(f"{' csvLoader ':-^40}")
    csvLoader()


if __name__ == "__main__":
    main()
