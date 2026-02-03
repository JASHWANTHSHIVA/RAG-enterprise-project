import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

load_dotenv()


class EnterpriseRAG:
    def __init__(self, data_dir="data", db_dir="vector_db"):
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = os.path.join(self.base_dir, data_dir)
        self.db_dir = os.path.join(self.base_dir, db_dir, "chroma_db")
        
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.db_dir), exist_ok=True)
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.vector_store = None

    def load_documents(self, force_rebuild=False):
        if os.path.exists(self.db_dir) and not force_rebuild:
            print(f"Loading existing vector store from {self.db_dir}")
            self.vector_store = Chroma(
                persist_directory=self.db_dir,
                embedding_function=self.embeddings
            )
            count = self.vector_store._collection.count()
            print(f"Vector store loaded with {count} documents")
            return
        
        print(f"Loading documents from {self.data_dir}")
        
        loader = DirectoryLoader(
            self.data_dir,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={'encoding': 'utf-8', 'autodetect_encoding': True}
        )
        
        try:
            documents = loader.load()
        except Exception as e:
            print(f"Error loading documents: {e}")
            documents = []
            for root, dirs, files in os.walk(self.data_dir):
                for file in files:
                    if file.endswith('.txt'):
                        try:
                            file_path = os.path.join(root, file)
                            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                                text = f.read()
                            documents.append(Document(
                                page_content=text,
                                metadata={"source": file_path, "filename": file}
                            ))
                        except Exception:
                            continue
        
        if not documents:
            print(f"No documents found in {self.data_dir}")
            return
        
        print(f"Loaded {len(documents)} documents")
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100
        )
        chunks = text_splitter.split_documents(documents)
        
        for chunk in chunks:
            source = chunk.metadata.get('source', '')
            chunk.metadata['document'] = os.path.basename(source).replace('.txt', '')
        
        print(f"Split into {len(chunks)} chunks")
        
        self.vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.db_dir
        )
        print(f"Vector store created at {self.db_dir}")

    def query(self, question, k=3):
        if not self.vector_store:
            raise ValueError("Load documents first")
        
        print(f"\nQuestion: {question}")
        
        # Retrieve relevant documents
        docs = self.vector_store.similarity_search(question, k=k)
        
        # Display results
        print(f"\nFound {len(docs)} relevant documents:\n")
        for i, doc in enumerate(docs, 1):
            doc_name = doc.metadata.get('document', 'Unknown')
            preview = doc.page_content[:300].replace('\n', ' ')
            print(f"[{i}] Document: {doc_name}")
            print(f"    Content: {preview}...")
            print()
        
        return docs

    def interactive(self):
        print("\nEnterprise RAG - Interactive Mode")
        print("Type 'quit' to exit\n")
        
        while True:
            question = input("Your question: ").strip()
            if question.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            if not question:
                continue
            try:
                self.query(question)
            except Exception as e:
                print(f"Error: {e}")


def main():
    print("=" * 60)
    print("Enterprise RAG Knowledge Base - CLI Mode")
    print("=" * 60)
    
    rag = EnterpriseRAG()
    
    print("\n[1] Loading documents...")
    rag.load_documents()
    
    if not rag.vector_store:
        print("\nNo documents loaded. Please add .txt files to the 'data' folder.")
        return
    
    print("\n[2] Ready to answer questions!")
    rag.interactive()


if __name__ == "__main__":
    main()
