# Enterprise RAG Knowledge Base

A simple Retrieval-Augmented Generation (RAG) system built with LangChain, ChromaDB, and FastAPI. Upload your documents and ask questions to get AI-powered answers with citations.

## Features

- 📄 **Document Upload**: Support for PDF and TXT files
- 🔍 **Semantic Search**: Uses HuggingFace embeddings for intelligent document retrieval
- 💬 **Interactive Web Interface**: Clean, user-friendly UI for querying your knowledge base
- 📚 **Citation Support**: All answers include source documents for verification
- 🚀 **No API Keys Required**: Runs completely offline with free embeddings

## Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd enterprise_rag_project
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:

**Web Interface (Recommended):**
```bash
python app.py
```
Then open your browser at: `http://localhost:8000`

**Command Line Interface:**
```bash
python main.py
```
Interactive CLI mode for quick queries

## Usage

### Adding Documents

1. Place your `.txt` or `.pdf` files in the `data/` folder
2. The system will automatically load and index them on startup
3. Or use the web interface to upload documents

### Querying

1. Open the web interface at `http://localhost:8000`
2. Type your question in the search box
3. Get answers with relevant excerpts from your documents

### Example Queries

Based on the included sample documents:
- "What are the performance review criteria?"
- "Tell me about the equipment policy"
- "What is the remote work policy?"
- "How many leave days do employees get?"

## Project Structure

```
enterprise_rag_project/
├── app.py                 # FastAPI web application
├── main.py                # CLI version for terminal usage
├── rag_engine.py          # RAG logic and document processing
├── requirements.txt       # Python dependencies
├── .env.example          # Environment variables template
├── data/                 # Document storage
│   ├── employee_handbook.txt
│   └── hr_policy.txt
├── templates/            # HTML templates
│   └── index.html
└── vector_db/           # ChromaDB storage (auto-generated)
```

## Technical Details

### Stack

- **Framework**: FastAPI
- **Vector Database**: ChromaDB
- **Embeddings**: HuggingFace (sentence-transformers/all-MiniLM-L6-v2)
- **Document Processing**: LangChain, pypdf
- **Frontend**: HTML, JavaScript, CSS

### How It Works

1. Documents are loaded from the `data/` folder
2. Text is split into chunks (1000 characters with 200 overlap)
3. Chunks are embedded using HuggingFace's sentence transformers
4. Embeddings are stored in ChromaDB vector database
5. User queries are embedded and matched against stored documents
6. Top relevant chunks are returned with citations

## Configuration

Create a `.env` file for optional configuration:

```env
# Optional: Add if you want to enable API-based features
# OPENAI_API_KEY=your_key_here
# GEMINI_API_KEY=your_key_here
```

Currently, the system works entirely offline without any API keys.

## API Endpoints

- `GET /` - Web interface
- `POST /api/upload` - Upload a document
- `POST /api/query` - Query the knowledge base
- `POST /api/search` - Search for relevant documents
- `GET /api/status` - Get system status
- `POST /api/rebuild` - Rebuild vector database

## Sample Documents

The project includes sample HR documents:
- `employee_handbook.txt` - Company policies and procedures
- `hr_policy.txt` - Leave, remote work, and benefits policies

## Troubleshooting

### Vector database not loading
```bash
# Delete and rebuild the vector database
rm -rf vector_db/
# Restart the application
python app.py
```

### Documents not being found
- Ensure documents are in the `data/` folder
- Check that files are `.txt` or `.pdf` format
- Restart the application to reload documents

## License

MIT License - feel free to use this project for your own purposes.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- Built with [LangChain](https://github.com/langchain-ai/langchain)
- Vector database by [ChromaDB](https://www.trychroma.com/)
- Embeddings by [HuggingFace](https://huggingface.co/)

