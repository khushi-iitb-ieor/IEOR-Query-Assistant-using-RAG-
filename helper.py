import warnings
warnings.filterwarnings("ignore")
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings


#Extract data from the PDF
# def load_pdf(data):
#     loader = DirectoryLoader(data,
#                     glob="*.pdf",
#                     loader_cls=PyPDFLoader)
    
#     documents = loader.load()

#     return documents
import re

def clean_text(text):
    text = text.encode("utf-8", "ignore").decode("utf-8")   # remove broken unicode
    text = re.sub(r"[^\x00-\x7F]+", " ", text)              # remove non-ascii
    text = re.sub(r"\s+", " ", text)                        # normalize spaces
    return text.strip()

def load_pdf(data):
    loader = DirectoryLoader(data, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()

    for doc in documents:
        text = doc.page_content

        # remove weird artifacts
        text = re.sub(r'GEM.*Page \d+', '', text)

        # fix broken words
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)

        # normalize spaces
        text = re.sub(r'\s+', ' ', text)

        text = clean_text(text)

        doc.page_content = text

    return documents


#Create text chunks
def text_split(extracted_data):
    # text_splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap = 20)
    text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
    separators=["\n\n", "\n", ".", " "]
)
    text_chunks = text_splitter.split_documents(extracted_data)
    for chunk in text_chunks:
        chunk.page_content = clean_text(chunk.page_content)
    
    return text_chunks



#download embedding model
def download_hugging_face_embeddings():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return embeddings