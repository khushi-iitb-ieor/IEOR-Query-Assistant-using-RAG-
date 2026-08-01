from src.helper import load_pdf, text_split, download_hugging_face_embeddings
from pinecone.grpc import PineconeGRPC as PineconeGRPC
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv
import os

load_dotenv()

PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY')


extracted_data = load_pdf("_bot/data/")
text_chunks = text_split(extracted_data)
embeddings = download_hugging_face_embeddings()


# creating index and storing chunks
pc = Pinecone(api_key = PINECONE_API_KEY)

index_name = "ieorbot7"

pc.create_index(
    name= index_name,
    dimension = 384,
    metric = "cosine",
    spec = ServerlessSpec(
    cloud = 'aws',
    region = 'us-east-1'
    )
)


docsearch = PineconeVectorStore.from_documents(
    documents=text_chunks,
    embedding=embeddings,
    index_name=index_name
)

