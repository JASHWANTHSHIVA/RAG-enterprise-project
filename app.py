import os
import shutil
from typing import Optional
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import uvicorn
from rag_engine import EnterpriseRAGEngine
from dotenv import load_dotenv

load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="Enterprise RAG Knowledge Base",
    description="Upload documents and ask questions with AI-powered answers and citations",
    version="2.0.0"
)

# Setup templates
templates = Jinja2Templates(directory="templates")

# Initialize RAG engine
rag_engine = EnterpriseRAGEngine()

# Initialize Firecrawl (optional - for web scraping)
firecrawl_api_key = os.getenv("FIRECRAWL_API_KEY")
firecrawl_app = None
if firecrawl_api_key:
    try:
        from firecrawl import FirecrawlApp
        firecrawl_app = FirecrawlApp(api_key=firecrawl_api_key)
        print("Firecrawl initialized successfully")
    except Exception as e:
        print(f"Firecrawl initialization failed: {e}")


# Pydantic models
class QueryRequest(BaseModel):
    question: str
    k: Optional[int] = 4


class QueryResponse(BaseModel):
    question: str
    answer: str
    citations: list


class ScrapeRequest(BaseModel):
    url: str
    save_to_kb: bool = True


@app.on_event("startup")
async def startup_event():
    """Load documents on startup"""
    try:
        rag_engine.load_documents()
        print("RAG engine initialized successfully")
    except Exception as e:
        print(f"Error initializing RAG engine: {e}")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Render home page"""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document"""
    if not file.filename.endswith(('.pdf', '.txt')):
        raise HTTPException(
            status_code=400, 
            detail="Only PDF and TXT files are supported"
        )
    
    try:
        file_path = os.path.join(rag_engine.data_dir, file.filename)
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        success = rag_engine.add_document_from_file(file_path, file.filename)
        
        if success:
            return JSONResponse(
                status_code=200,
                content={
                    "message": f"Successfully uploaded and processed {file.filename}",
                    "filename": file.filename
                }
            )
        else:
            raise HTTPException(status_code=500, detail="Failed to process document")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error uploading file: {str(e)}")


@app.post("/api/query", response_model=QueryResponse)
async def query_knowledge_base(query_request: QueryRequest):
    """Query the knowledge base"""
    try:
        if not (rag_engine.vector_store or rag_engine.documents):
            raise HTTPException(
                status_code=400, 
                detail="No documents loaded. Please upload documents first."
            )
        
        result = rag_engine.query(query_request.question)
        return QueryResponse(**result)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@app.post("/api/search")
async def search_documents(query_request: QueryRequest):
    """Search for relevant documents"""
    try:
        if not (rag_engine.vector_store or rag_engine.documents):
            raise HTTPException(
                status_code=400,
                detail="No documents loaded. Please upload documents first."
            )
        
        results = rag_engine.search_documents(query_request.question, k=query_request.k)
        return {"results": results, "count": len(results)}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error searching documents: {str(e)}")


@app.post("/api/scrape")
async def scrape_website(scrape_request: ScrapeRequest):
    """Scrape website content"""
    if not firecrawl_app:
        raise HTTPException(
            status_code=400,
            detail="Firecrawl is not configured. Add FIRECRAWL_API_KEY to .env file"
        )
    
    try:
        result = firecrawl_app.scrape_url(scrape_request.url, params={'formats': ['markdown']})
        
        if not result or 'markdown' not in result:
            raise HTTPException(status_code=500, detail="Failed to scrape website")
        
        content = result['markdown']
        
        if scrape_request.save_to_kb:
            filename = scrape_request.url.replace('https://', '').replace('http://', '').replace('/', '_')
            filename = filename[:100] + '.txt'
            
            file_path = os.path.join(rag_engine.data_dir, filename)
            
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(f"Source: {scrape_request.url}\n\n{content}")
            
            success = rag_engine.add_document_from_file(file_path, filename)
            
            return JSONResponse(
                status_code=200,
                content={
                    "message": "Successfully scraped and added to knowledge base",
                    "url": scrape_request.url,
                    "filename": filename,
                    "preview": content[:500]
                }
            )
        else:
            return JSONResponse(
                status_code=200,
                content={
                    "message": "Successfully scraped website",
                    "url": scrape_request.url,
                    "content": content
                }
            )
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error scraping website: {str(e)}")


@app.get("/api/status")
async def get_status():
    """
    Get the current status of the knowledge base
    """
    try:
        doc_count = 0
        if rag_engine.vector_store:
            doc_count = rag_engine.vector_store._collection.count()
        
        # List uploaded files
        files = []
        if os.path.exists(rag_engine.data_dir):
            for file in os.listdir(rag_engine.data_dir):
                if file.endswith(('.pdf', '.txt')):
                    file_path = os.path.join(rag_engine.data_dir, file)
                    size = os.path.getsize(file_path)
                    files.append({
                        "filename": file,
                        "size": f"{size / 1024:.2f} KB"
                    })
        
        return {
            "status": "running",
            "vector_store_initialized": rag_engine.vector_store is not None,
            "document_count": doc_count,
            "uploaded_files": files,
            "firecrawl_enabled": firecrawl_app is not None
        }
        
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/api/rebuild")
async def rebuild_vector_store():
    """
    Rebuild the vector store from scratch
    """
    try:
        rag_engine.load_documents(force_rebuild=True)
        return {"message": "Vector store rebuilt successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error rebuilding vector store: {str(e)}")


if __name__ == "__main__":
    # Create templates directory if it doesn't exist
    os.makedirs("templates", exist_ok=True)
    
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
