import os
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from pypdf import PdfReader

load_dotenv()


class SimpleTextSplitter:
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def split_text(self, text: str) -> List[str]:
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start += (self.chunk_size - self.chunk_overlap)
        
        return chunks
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        split_docs = []
        for doc in documents:
            chunks = self.split_text(doc.page_content)
            for i, chunk in enumerate(chunks):
                split_docs.append(Document(
                    page_content=chunk,
                    metadata={**doc.metadata, "chunk": i}
                ))
        return split_docs


class EnterpriseRAGEngine:
    """RAG Engine with LLM integration and citation support"""
    
    def __init__(self, data_dir="data", db_dir="vector_db"):
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = os.path.join(self.base_dir, data_dir)
        self.db_dir = os.path.join(self.base_dir, db_dir, "chroma_db")
        
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.db_dir), exist_ok=True)
        
        # Use HuggingFace embeddings for vector similarity search
        from langchain_community.embeddings import HuggingFaceEmbeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.demo_mode = False  # Use vector search, not keyword search
        self.llm = None
        
        print("Using HuggingFace embeddings with vector similarity search")
        
        self.vector_store = None
        self.documents = []
    
    def _initialize_llm_and_embeddings(self):
        """Initialize LLM and embeddings on demand"""
        if self.llm is not None and self.embeddings is not None:
            return
        
        # Always use free HuggingFace embeddings (no API limits)
        from langchain_community.embeddings import HuggingFaceEmbeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        if self.openai_api_key:
            from langchain_openai import ChatOpenAI
            self.llm = ChatOpenAI(
                model="gpt-3.5-turbo",
                api_key=self.openai_api_key,
                temperature=0.3
            )
            print("Initialized OpenAI GPT-3.5-turbo with HuggingFace embeddings")
        elif self.gemini_api_key:
            from langchain_google_genai import ChatGoogleGenerativeAI
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-1.5-flash",
                google_api_key=self.gemini_api_key,
                temperature=0.3
            )
            print("Initialized Google Gemini with HuggingFace embeddings")
        else:
            raise ValueError("Please set either OPENAI_API_KEY or Gemini_API_key in .env file")
    
    def _demo_mode_query(self, question: str) -> Dict[str, Any]:
        """Keyword-based search for demo mode"""
        if not self.documents:
            return {
                'question': question,
                'answer': "No documents loaded. Please add documents to the 'data' folder.",
                'citations': []
            }
        
        question_lower = question.lower()
        # Extract all meaningful words, including shorter ones
        keywords = [word for word in question_lower.split() if len(word) > 2]
        
        # Also check for common variations and synonyms
        keyword_expansions = {
            'equipment': ['equipment', 'laptop', 'monitor', 'keyboard', 'mouse', 'hardware'],
            'performance': ['performance', 'review', 'feedback', 'evaluation'],
            'leave': ['leave', 'vacation', 'time off', 'pto', 'holiday'],
            'salary': ['salary', 'compensation', 'pay', 'bonus'],
            'remote': ['remote', 'work from home', 'wfh', 'telecommute'],
            'benefits': ['benefits', 'insurance', 'health', '401k', 'retirement']
        }
        
        # Expand keywords based on common terms
        expanded_keywords = keywords.copy()
        for keyword in keywords:
            if keyword in keyword_expansions:
                expanded_keywords.extend(keyword_expansions[keyword])
        
        scored_docs = []
        for doc in self.documents:
            content_lower = doc.page_content.lower()
            # Score based on keyword matches, with bonus for exact phrase matches
            score = 0
            for keyword in expanded_keywords:
                count = content_lower.count(keyword)
                score += count * 2 if len(keyword) > 5 else count
            
            # Bonus for matching question phrase
            if question_lower in content_lower:
                score += 10
            
            if score > 0:
                scored_docs.append((score, doc))
        
        scored_docs.sort(reverse=True, key=lambda x: x[0])
        source_docs = [doc for score, doc in scored_docs[:4]]
        
        if not source_docs:
            return {
                'question': question,
                'answer': "No relevant information found. Try rephrasing your question or using different keywords.",
                'citations': []
            }
        
        answer_parts = ["Based on the available documents:\n"]
        citations = []
        
        for i, doc in enumerate(source_docs, 1):
            doc_name = doc.metadata.get('document', 'Unknown')
            page = doc.metadata.get('page')
            
            content = doc.page_content
            content_lower = content.lower()
            
            # Find the best matching section
            best_pos = 0
            best_score = 0
            for keyword in expanded_keywords:
                pos = content_lower.find(keyword)
                if pos != -1:
                    # Prefer matches near the start of lines (likely headers)
                    line_start = content_lower.rfind('\n', 0, pos)
                    if pos - line_start < 30:  # Within 30 chars of line start
                        best_pos = max(line_start, 0)
                        best_score = 10
                        break
                    elif best_score < 5:
                        best_pos = pos
                        best_score = 5
            
            # Find a good chunk around the match
            start = max(0, best_pos - 150)
            end = min(len(content), best_pos + 500)
            
            if start > 0:
                while start < len(content) and content[start] not in ' \n\t':
                    start += 1
                start += 1
            
            if end < len(content):
                while end < len(content) and content[end] not in ' \n\t.!?':
                    end += 1
            
            excerpt = content[start:end].strip()
            if start > 0:
                excerpt = "..." + excerpt
            if end < len(content):
                excerpt = excerpt + "..."
            
            answer_parts.append(f"\n[{i}] From {doc_name}:")
            answer_parts.append(f"   {excerpt}\n")
            
            citation = {
                'document': doc_name,
                'page': page if page is not None else None,
                'excerpt': excerpt,
                'full_content': content
            }
            citations.append(citation)
        
        answer = "".join(answer_parts)
        
        return {
            'question': question,
            'answer': answer,
            'citations': citations
        }

    def load_documents(self, force_rebuild=False):
        """Load documents from data directory and create vector store"""
        # Check if vector store already exists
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
        all_documents = []
        
        for root, dirs, files in os.walk(self.data_dir):
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    if file.endswith('.txt'):
                        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                            text = f.read()
                        all_documents.append(Document(
                            page_content=text,
                            metadata={"source": file_path, "filename": file, "document": file.replace('.txt', ''), "type": "text"}
                        ))
                        print(f"Loaded {file}")
                    elif file.endswith('.pdf'):
                        # Suppress PDF parsing warnings
                        import warnings
                        import logging
                        warnings.filterwarnings('ignore')
                        logging.getLogger('pypdf').setLevel(logging.ERROR)
                        
                        try:
                            pdf_reader = PdfReader(file_path)
                            pages_loaded = 0
                            for page_num, page in enumerate(pdf_reader.pages):
                                try:
                                    text = page.extract_text()
                                    if text and text.strip():  # Only add pages with actual text
                                        all_documents.append(Document(
                                            page_content=text,
                                            metadata={"source": file_path, "filename": file, "document": file.replace('.pdf', ''), "type": "pdf", "page": page_num}
                                        ))
                                        pages_loaded += 1
                                except:
                                    continue  # Skip problematic pages silently
                            
                            if pages_loaded > 0:
                                print(f"Loaded {pages_loaded} pages from {file}")
                            else:
                                print(f"Warning: Could not extract text from {file} (corrupted PDF)")
                        except Exception as pdf_error:
                            print(f"Skipping {file}: PDF is corrupted or unreadable")
                            continue
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
                    continue
        
        if not all_documents:
            print("No documents found")
            return
        
        print(f"Loaded {len(all_documents)} documents")
        
        # Split documents into chunks
        text_splitter = SimpleTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(all_documents)
        print(f"Split into {len(chunks)} chunks")
        
        # Create vector store
        self.vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.db_dir
        )
        print(f"Vector store created at {self.db_dir}")

    def search_documents(self, question: str, k: int = 4) -> List[Dict[str, Any]]:
        for root, dirs, files in os.walk(self.data_dir):
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    if file.endswith('.txt'):
                        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                            text = f.read()
                        documents.append(Document(
                            page_content=text,
                            metadata={"source": file_path, "filename": file, "type": "text"}
                        ))
                    elif file.endswith('.pdf'):
                        # Load PDF without heavy dependencies
                        pdf_reader = PdfReader(file_path)
                        for page_num, page in enumerate(pdf_reader.pages):
                            text = page.extract_text()
                            documents.append(Document(
                                page_content=text,
                                metadata={"source": file_path, "filename": file, "type": "pdf", "page": page_num}
                            ))
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
                    continue
        
        if not documents:
            print(f"No documents found in {self.data_dir}")
            return
        
        print(f"Loaded {len(documents)} documents")
        
        # Split documents into chunks using our lightweight splitter
        text_splitter = SimpleTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)
        
        # Add metadata for citations
        for chunk in chunks:
            source = chunk.metadata.get('source', '')
            chunk.metadata['document'] = os.path.basename(source).replace('.txt', '').replace('.pdf', '')
        
        print(f"Split into {len(chunks)} chunks")
        
        # Create vector store
        self.vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.db_dir
        )
        print(f"Vector store created at {self.db_dir}")

    def query(self, question: str) -> Dict[str, Any]:
        """Query the RAG system using vector similarity search"""
        if not self.vector_store:
            return {
                'question': question,
                'answer': "No documents loaded. Please add documents to the 'data' folder.",
                'citations': []
            }
        
        print(f"\nQuestion: {question}")
        
        # Retrieve relevant documents using vector similarity
        source_docs = self.vector_store.similarity_search(question, k=3)
        
        if not source_docs:
            return {
                'question': question,
                'answer': "No relevant information found.",
                'citations': []
            }
        
        # Build answer from retrieved documents
        answer_parts = ["Based on the available documents:\n"]
        citations = []
        
        for i, doc in enumerate(source_docs, 1):
            doc_name = doc.metadata.get('document', 'Unknown')
            page = doc.metadata.get('page')
            content = doc.page_content
            
            # Show relevant excerpt
            preview = content[:400].replace('\n', ' ').strip()
            if len(content) > 400:
                preview += "..."
            
            answer_parts.append(f"\n[{i}] From {doc_name}:")
            answer_parts.append(f"   {preview}\n")
            
            citation = {
                'document': doc_name,
                'page': page if page is not None else None,
                'excerpt': preview,
                'full_content': content
            }
            citations.append(citation)
        
        answer = "".join(answer_parts)
        
        return {
            'question': question,
            'answer': answer,
            'citations': citations
        }

    def search_documents(self, question: str, k: int = 4) -> List[Dict[str, Any]]:
        """Search for relevant documents"""
        if not self.vector_store:
            return []
        
        docs = self.vector_store.similarity_search(question, k=k)
        results = []
        for doc in docs:
            results.append({
                'document': doc.metadata.get('document', 'Unknown'),
                'content': doc.page_content,
                'metadata': doc.metadata
            })
        return results

    def add_document_from_file(self, file_path: str, filename: str) -> bool:
        """Add a new document to the knowledge base"""
        try:
            # Determine file type and load
            documents = []
            if filename.endswith('.pdf'):
                pdf_reader = PdfReader(file_path)
                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    documents.append(Document(
                        page_content=text,
                        metadata={"source": filename, "document": filename, "page": page_num, "type": "pdf"}
                    ))
            elif filename.endswith('.txt'):
                with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                    text = f.read()
                documents = [Document(
                    page_content=text,
                    metadata={"source": filename, "document": filename, "type": "text"}
                )]
            else:
                return False
            
            # Split into chunks
            text_splitter = SimpleTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = text_splitter.split_documents(documents)
            
            # Add metadata
            for chunk in chunks:
                chunk.metadata['document'] = filename.replace('.txt', '').replace('.pdf', '')
            
            # Add to vector store or documents list (demo mode)
            if self.demo_mode:
                # Demo mode: add to documents list
                self.documents.extend(chunks)
                print(f"Added {len(chunks)} chunks from {filename} (Demo Mode)")
                return True
            elif self.vector_store:
                self.vector_store.add_documents(chunks)
                print(f"Added {len(chunks)} chunks from {filename}")
                return True
            else:
                print("Vector store not initialized")
                return False
                
        except Exception as e:
            print(f"Error adding document: {e}")
            return False

    def search_documents(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Search for relevant documents without generating an answer"""
        if self.demo_mode:
            # Demo mode keyword search
            query_lower = query.lower()
            keywords = [word for word in query_lower.split() if len(word) > 3]
            
            scored_docs = []
            for doc in self.documents:
                content_lower = doc.page_content.lower()
                score = sum(1 for keyword in keywords if keyword in content_lower)
                if score > 0:
                    scored_docs.append((score, doc))
            
            scored_docs.sort(reverse=True, key=lambda x: x[0])
            docs = [doc for score, doc in scored_docs[:k]]
        else:
            if not self.vector_store:
                raise ValueError("Load documents first")
            docs = self.vector_store.similarity_search(query, k=k)
        
        results = []
        for doc in docs:
            results.append({
                'document': doc.metadata.get('document', 'Unknown'),
                'page': doc.metadata.get('page', None),
                'content': doc.page_content,
                'filename': doc.metadata.get('filename', 'Unknown')
            })
        
        return results
