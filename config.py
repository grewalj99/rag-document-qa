
# Embedding model 
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# LLM 
LLM_MODEL = "gpt-4o-mini"          
LLM_TEMPERATURE = 0.2              

# Chunking 
CHUNK_SIZE    = 500
CHUNK_OVERLAP = 100

# Retrieval 
RETRIEVER_K      = 4        
MMR_FETCH_K      = 20       
MMR_LAMBDA       = 0.6      

# Paths
VECTORSTORE_DIR  = "vectorstore"
MANIFEST_PATH    = "vectorstore/manifest.json"
DATA_DIR         = "data"

# Supported file types 
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}
