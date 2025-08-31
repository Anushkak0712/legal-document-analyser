import pytesseract
from pdf2image import convert_from_path
from langchain_core.documents import Document
from langchain_community.document_loaders import Docx2txtLoader

def load_contract(path: str):
    docs = []
    if path.endswith(".pdf"):
        images = convert_from_path(path)
        for i, img in enumerate(images):
            text = pytesseract.image_to_string(img, lang="eng")
            docs.append(Document(page_content=text, metadata={"page": i+1}))
    elif path.endswith(".docx"):
        loader = Docx2txtLoader(path)
        docs = loader.load()
    else:
        raise ValueError("Only PDF and DOCX supported")
    return docs
