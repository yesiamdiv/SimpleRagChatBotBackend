import asyncio
import os
from contextlib import asynccontextmanager
from typing import List, Optional

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag_agent import RAGAgent, init_data_sources

# Load environment variables
load_dotenv()

# Global state
request_queue: asyncio.Queue = None
rag_agent: RAGAgent = None
salaries_df: pd.DataFrame = None


class ChatRequest(BaseModel):
    message: str
    user_id: str
    model_id: str
    use_memory: bool = False
    history: Optional[List[dict]] = None


class ChatResponse(BaseModel):
    response: str
    tool_used: Optional[str] = None


class ConfigResponse(BaseModel):
    models: List[str]
    users: List[str]
    features: List[str]


def get_available_models():
    """
    Dynamically detect available models from environment variables.
    
    Looks for patterns like:
    - MODELNAME_URL
    - MODELNAME_KEY
    - MODELNAME_MODEL
    """
    models = []
    env_vars = os.environ
    
    # Find all variables ending with _URL
    for key in env_vars.keys():
        if key.endswith('_URL'):
            model_name = key[:-4]  # Remove '_URL' suffix
            
            # Check if corresponding KEY and MODEL exist
            key_var = f"{model_name}_KEY"
            model_var = f"{model_name}_MODEL"
            
            if key_var in env_vars and model_var in env_vars:
                # Use capitalized version for display (e.g., GPT4 -> Gpt4)
                display_name = model_name.capitalize()
                models.append(display_name)
    
    return models if models else ["Ollama", "Gpt4"]  # Fallback


async def process_queue():
    """Background worker that processes requests from the queue sequentially."""
    global request_queue, rag_agent
    
    print("🔄 Queue processor started")
    
    while True:
        try:
            # Wait for a request from the queue
            request_data = await request_queue.get()
            
            if request_data is None:  # Shutdown signal
                break
            
            chat_req, future = request_data
            
            try:
                print(f"📥 Processing request for user: {chat_req.user_id}")
                
                # Process the request with the agent
                response, tool_used = await rag_agent.process_request(
                    message=chat_req.message,
                    user_id=chat_req.user_id,
                    model_id=chat_req.model_id,
                    use_memory=chat_req.use_memory,
                    history=chat_req.history or []
                )
                
                # Set the result
                future.set_result((response, tool_used))
                print(f"✅ Request completed for user: {chat_req.user_id}")
                
            except Exception as e:
                print(f"❌ Error processing request: {str(e)}")
                future.set_exception(e)
            finally:
                request_queue.task_done()
                
        except Exception as e:
            print(f"❌ Queue processor error: {str(e)}")
            await asyncio.sleep(1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager for startup and shutdown."""
    global request_queue, rag_agent, salaries_df
    
    print("🚀 Starting HR RAG Backend...")
    
    # Initialize queue
    request_queue = asyncio.Queue()
    
    # Initialize data sources
    print("📂 Initializing data sources...")
    chroma_collection, dataframes = init_data_sources()
    
    # Store salaries_df for config endpoint
    salaries_df = dataframes.get('salaries', pd.DataFrame())
    
    # Initialize RAG agent
    print("🤖 Initializing RAG Agent...")
    rag_agent = RAGAgent(chroma_collection, dataframes)
    
    # Start background queue processor
    queue_task = asyncio.create_task(process_queue())
    
    print("✅ Application started successfully")
    print(f"📋 Available models: {get_available_models()}")
    
    yield
    
    # Shutdown
    print("🛑 Shutting down...")
    await request_queue.put(None)  # Signal shutdown
    await queue_task
    print("✅ Shutdown complete")


app = FastAPI(
    title="HR RAG Backend",
    description="High-Autonomy RAG Backend with Agentic Capabilities",
    version="1.0.0",
    lifespan=lifespan
)

# CORS Configuration
origins = [
    "http://localhost:5173",
    "http://localhost:3000",  # Additional common dev port
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Health check endpoint."""
    return {"status": "healthy", "service": "HR RAG Backend"}


@app.get("/config", response_model=ConfigResponse)
async def get_config():
    """
    Returns available models and dynamically fetched users from salaries.csv.
    
    Dynamic Logic: Reads salaries.csv on each call and extracts unique user names.
    Models are detected from environment variables.
    """
    global salaries_df
    
    try:
        # Dynamically read salaries.csv to get current users
        csv_path = "data/salaries.csv"
        
        if not os.path.exists(csv_path):
            raise HTTPException(status_code=500, detail="Salaries data file not found")
        
        # Read CSV and extract unique users
        df = pd.read_csv(csv_path)
        
        if "Name" not in df.columns:
            raise HTTPException(status_code=500, detail="Name column not found in salaries.csv")
        
        # Get unique users from the Name column
        users = df["Name"].dropna().unique().tolist()
        users = sorted(users)  # Sort alphabetically for consistency
        
        # Get available models from environment
        models = get_available_models()
        
        return ConfigResponse(
            models=models,
            users=users,
            features=["memory_toggle"]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading config: {str(e)}")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Processes a chat request through the queue system.
    
    Requests are buffered and processed sequentially by the background worker.
    """
    global request_queue
    
    if request_queue is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    # Validate model_id exists in environment
    available_models = get_available_models()
    if request.model_id not in available_models:
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid model_id. Must be one of: {', '.join(available_models)}"
        )
    
    # Create a future to hold the result
    loop = asyncio.get_event_loop()
    future = loop.create_future()
    
    # Add request to queue
    await request_queue.put((request, future))
    
    print(f"📨 Request queued for user: {request.user_id}")
    
    try:
        # Wait for the result with timeout
        response, tool_used = await asyncio.wait_for(future, timeout=120.0)
        return ChatResponse(response=response, tool_used=tool_used)
        
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Request timeout")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=True,
        log_level="info"
    )