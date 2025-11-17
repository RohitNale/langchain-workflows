from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.schema import Document
from langchain_huggingface import HuggingFaceEmbeddings

from utils.timer import timer

# Load environment variables from .env file
load_dotenv()


@timer
def main():
    # Initialize embeddings using a pre-trained model from Hugging Face
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Define documents with content and metadata
    doc1 = Document(
        page_content="Virat Kohli is one of the most successful and consistent batsmen in IPL history. Known for his aggressive batting style and fitness, he has led the Royal Challengers Bangalore in multiple seasons.",
        metadata={"team": "Royal Challengers Bangalore"},
    )

    doc2 = Document(
        page_content="Rohit Sharma is the most successful captain in IPL history, leading Mumbai Indians to five titles. He's known for his calm demeanor and ability to play big innings under pressure.",
        metadata={"team": "Mumbai Indians"},
    )

    doc3 = Document(
        page_content="MS Dhoni, famously known as Captain Cool, has led Chennai Super Kings to multiple IPL titles. His finishing skills, wicketkeeping, and leadership are legendary.",
        metadata={"team": "Chennai Super Kings"},
    )

    doc4 = Document(
        page_content="Jasprit Bumrah is considered one of the best fast bowlers in T20 cricket. Playing for Mumbai Indians, he is known for his yorkers and death-over expertise.",
        metadata={"team": "Mumbai Indians"},
    )

    doc5 = Document(
        page_content="Ravindra Jadeja is a dynamic all-rounder who contributes with both bat and ball. Representing Chennai Super Kings, his quick fielding and match-winning performances make him a key player.",
        metadata={"team": "Chennai Super Kings"},
    )

    docs = [doc1, doc2, doc3, doc4, doc5]

    # Initialize the vector store with the embedding function and persistence settings
    vector_store = Chroma(
        embedding_function=embeddings,
        persist_directory="chroma_db",
        collection_name="sample",
    )
    # Add documents to the vector store
    vector_store.add_documents(docs)
    # Retrieve and print stored documents, embeddings, and metadata
    vector_store.get(include=["documents", "embeddings", "metadatas"])

    # Define a query to search for bowlers in the documents
    query = "Who among these are bowlers?"
    # Perform a similarity search in the vector store
    result = vector_store.similarity_search(query=query, k=3)
    print(result)
    print("-" * 30)
    # Perform a similarity search with scores
    result = vector_store.similarity_search_with_score(query=query, k=3)
    print(result)


if __name__ == "__main__":
    main()
