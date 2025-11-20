import os
from typing import List, Tuple

import chromadb
import pandas as pd
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.tools import Tool
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI


def init_data_sources() -> Tuple[chromadb.Collection, pd.DataFrame]:
    """
    Initialize data sources on startup.
    
    Returns:
        Tuple of (ChromaDB collection, Pandas DataFrame)
    """
    # Ensure data directory exists
    os.makedirs("data", exist_ok=True)
    
    # Initialize ChromaDB
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    
    # Create or get collection
    try:
        collection = chroma_client.get_collection("hr_policies")
        print("📚 Loaded existing ChromaDB collection")
    except Exception:
        collection = chroma_client.create_collection("hr_policies")
        print("📚 Created new ChromaDB collection")
        
        # Load handbook.txt if it exists
        handbook_path = "data/handbook.txt"
        if os.path.exists(handbook_path):
            with open(handbook_path, "r") as f:
                content = f.read()
            
            # Split into chunks (simple paragraph-based splitting)
            chunks = [chunk.strip() for chunk in content.split("\n\n") if chunk.strip()]
            
            # Add to ChromaDB
            collection.add(
                documents=chunks,
                ids=[f"chunk_{i}" for i in range(len(chunks))],
                metadatas=[{"source": "handbook.txt", "chunk_id": i} for i in range(len(chunks))]
            )
            print(f"📄 Loaded {len(chunks)} chunks from handbook.txt")
        else:
            print("⚠️  Warning: handbook.txt not found")
    
    # Load salaries.csv
    salaries_path = "data/salaries.csv"
    if os.path.exists(salaries_path):
        salaries_df = pd.read_csv(salaries_path)
        print(f"💰 Loaded salaries.csv with {len(salaries_df)} records")
    else:
        # Create empty DataFrame with expected schema
        salaries_df = pd.DataFrame(columns=["Name", "Department", "Salary", "Role"])
        print("⚠️  Warning: salaries.csv not found, created empty DataFrame")
    
    return collection, salaries_df


class RAGAgent:
    """
    LangChain-based agent with full autonomy over tool usage.
    """
    
    def __init__(self, chroma_collection: chromadb.Collection, salaries_df: pd.DataFrame):
        self.chroma_collection = chroma_collection
        self.salaries_df = salaries_df
        
        # Define tools
        self.tools = [
            Tool(
                name="policy_search",
                func=self._policy_search,
                description="Search the company HR policy handbook. Input should be a search query string. Returns relevant policy information."
            ),
            Tool(
                name="payroll_lookup",
                func=self._payroll_lookup,
                description="Query the payroll database. Input should be a query description (e.g., 'all employees', 'salary for Alice', 'employees in Engineering'). Returns employee salary information including Name, Department, Salary, and Role."
            ),
            Tool(
                name="send_email",
                func=self._send_email,
                description="Send an email. Input should be a JSON string with 'to' (recipient) and 'body' (email content) fields. Example: {\"to\": \"alice@company.com\", \"body\": \"Your message here\"}"
            )
        ]
    
    def _policy_search(self, query: str) -> str:
        """Search ChromaDB for policy information."""
        try:
            results = self.chroma_collection.query(
                query_texts=[query],
                n_results=3
            )
            
            if not results["documents"] or not results["documents"][0]:
                return "No relevant policy information found."
            
            # Combine results
            documents = results["documents"][0]
            combined = "\n\n".join(documents)
            
            return f"Policy Information:\n{combined}"
            
        except Exception as e:
            return f"Error searching policies: {str(e)}"
    
    def _payroll_lookup(self, query: str) -> str:
        """
        Direct interface to payroll data.
        
        The agent has full autonomy to interpret the query and decide how to use the data.
        No filtering logic is applied here - the agent must specify what it needs.
        """
        try:
            if self.salaries_df.empty:
                return "No payroll data available."
            
            # Return the entire dataset as a string representation
            # The agent will interpret and filter based on its understanding of the query
            result = self.salaries_df.to_string(index=False)
            
            return f"Payroll Data:\n{result}\n\nNote: This is the complete payroll dataset. Use the information relevant to your query: '{query}'"
            
        except Exception as e:
            return f"Error accessing payroll data: {str(e)}"
    
    def _send_email(self, email_json: str) -> str:
        """Send an email (simulated via console output)."""
        try:
            import json
            email_data = json.loads(email_json)
            
            to = email_data.get("to", "unknown")
            body = email_data.get("body", "")
            
            # Print to console
            print("\n" + "="*60)
            print("📧 EMAIL SENT")
            print("="*60)
            print(f"To: {to}")
            print(f"Body:\n{body}")
            print("="*60 + "\n")
            
            return f"Email successfully sent to {to}"
            
        except Exception as e:
            return f"Error sending email: {str(e)}"
    
    def _create_llm(self, model_id: str):
        """Create LLM instance based on model_id."""
        if model_id == "GPT-4":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in environment")
            
            return ChatOpenAI(
                model="gpt-4",
                temperature=0,
                openai_api_key=api_key
            )
        
        elif model_id == "Ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            
            return ChatOllama(
                model="llama2",
                base_url=base_url,
                temperature=0
            )
        
        else:
            raise ValueError(f"Unknown model_id: {model_id}")
    
    async def process_request(
        self,
        message: str,
        user_id: str,
        model_id: str,
        use_memory: bool,
        history: List[dict]
    ) -> str:
        """
        Process a chat request with full agent autonomy.
        
        Args:
            message: User's message
            user_id: ID of the user making the request
            model_id: Model to use ("Ollama" or "GPT-4")
            use_memory: Whether to use conversation memory
            history: Previous conversation history
            
        Returns:
            Agent's response string
        """
        try:
            # Create LLM
            llm = self._create_llm(model_id)
            
            # Create system prompt
            system_prompt = f"""You are a helpful HR Assistant acting on behalf of {user_id}.

You have access to the following tools:
- policy_search: Search company HR policies and handbook
- payroll_lookup: Query employee salary and department information
- send_email: Send emails to employees

You are trusted to use these tools autonomously to answer the user's request. 
Use your judgment to decide which tools to use and how to use them.
Always be helpful, accurate, and professional.

Important: When using payroll_lookup, you will receive the complete dataset. 
You must interpret and filter the data yourself based on what the user is asking for."""
            
            # Create prompt template
            prompt = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                MessagesPlaceholder(variable_name="chat_history", optional=True),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad")
            ])
            
            # Create agent
            agent = create_openai_tools_agent(llm, self.tools, prompt)
            
            # Create executor
            agent_executor = AgentExecutor(
                agent=agent,
                tools=self.tools,
                verbose=True,
                handle_parsing_errors=True,
                max_iterations=10
            )
            
            # Prepare input
            agent_input = {"input": message}
            
            # Add chat history if memory is enabled
            if use_memory and history:
                chat_history = []
                for msg in history:
                    role = msg.get("role")
                    content = msg.get("content")
                    if role == "user":
                        chat_history.append(("human", content))
                    elif role == "assistant":
                        chat_history.append(("ai", content))
                
                agent_input["chat_history"] = chat_history
            
            # Execute agent
            result = await agent_executor.ainvoke(agent_input)
            
            return result["output"]
            
        except Exception as e:
            print(f"❌ Agent error: {str(e)}")
            import traceback
            traceback.print_exc()
            return f"I apologize, but I encountered an error: {str(e)}"