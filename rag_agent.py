import os
from typing import List, Tuple, Optional, Dict
import glob

import chromadb
import pandas as pd
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.tools import Tool
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI


def init_data_sources() -> Tuple[chromadb.Collection, Dict[str, pd.DataFrame]]:
    """
    Initialize all data sources on startup.
    
    Returns:
        Tuple of (ChromaDB collection, dict of DataFrames)
    """
    # Ensure data directory exists
    os.makedirs("data", exist_ok=True)
    
    # ========== CHROMADB - Unstructured Text Documents ==========
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    
    try:
        collection = chroma_client.get_collection("hr_documents")
        print("📚 Loaded existing ChromaDB collection")
    except Exception:
        collection = chroma_client.create_collection("hr_documents")
        print("📚 Created new ChromaDB collection")
        
        # Load all .txt files from data directory
        txt_files = glob.glob("data/*.txt")
        
        for txt_file in txt_files:
            try:
                with open(txt_file, "r", encoding="utf-8") as f:
                    content = f.read()
                
                # Split into chunks (paragraph-based)
                chunks = [chunk.strip() for chunk in content.split("\n\n") if chunk.strip()]
                
                if not chunks:
                    print(f"⚠️  {txt_file} is empty or has no paragraphs")
                    continue
                
                # Get filename without path
                filename = os.path.basename(txt_file)
                
                # Add to ChromaDB
                collection.add(
                    documents=chunks,
                    ids=[f"{filename}_chunk_{i}" for i in range(len(chunks))],
                    metadatas=[{"source": filename, "chunk_id": i} for i in range(len(chunks))]
                )
                print(f"📄 Loaded {len(chunks)} chunks from {filename}")
                
            except Exception as e:
                print(f"❌ Error loading {txt_file}: {str(e)}")
        
        if not txt_files:
            print("⚠️  No .txt files found in data/ directory")
    
    # ========== PANDAS - Structured CSV Data ==========
    dataframes = {}
    
    csv_files = {
        'employees': 'data/employees.csv',
        'salaries': 'data/salaries.csv',
        'performance': 'data/performance.csv',
        'attendance': 'data/attendance.csv',
        'benefits': 'data/benefits.csv'
    }
    
    for name, path in csv_files.items():
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                dataframes[name] = df
                print(f"💼 Loaded {name}.csv with {len(df)} records")
            except Exception as e:
                print(f"❌ Error loading {path}: {str(e)}")
        else:
            print(f"⚠️  {path} not found - tool will return empty data")
            dataframes[name] = pd.DataFrame()
    
    return collection, dataframes


class RAGAgent:
    """
    Bare-bones RAG agent with multiple data sources.
    LLM has full autonomy - no hardcoded restrictions.
    """
    
    def __init__(self, chroma_collection: chromadb.Collection, dataframes: Dict[str, pd.DataFrame]):
        self.chroma_collection = chroma_collection
        self.dataframes = dataframes
        self.last_tool_used = None
        
        # Define tools - one per data source
        self.tools = [
            Tool(
                name="search_policies",
                func=self._search_policies,
                description="Search company policy documents (handbook, benefits guide, code of conduct, etc.). Input: search query string. Returns: relevant text passages from documents."
            ),
            Tool(
                name="query_employees",
                func=self._query_employees,
                description="Query employee directory data. Returns: Name, Email, Phone, Department, Role, Manager, Start_Date, Location. Input: description of what you need (e.g., 'all employees', 'employees in Engineering', 'Alice's manager')."
            ),
            Tool(
                name="query_salaries",
                func=self._query_salaries,
                description="Query salary and compensation data. Returns: Name, Base_Salary, Bonus, Stock_Options, Last_Raise_Date. Input: description of what you need (e.g., 'Alice's salary', 'all salaries', 'salaries over 100k')."
            ),
            Tool(
                name="query_performance",
                func=self._query_performance,
                description="Query performance review data. Returns: Name, Rating, Review_Date, Reviewer, Comments, Goals. Input: description of what you need (e.g., 'Alice's reviews', 'latest reviews', 'all ratings')."
            ),
            Tool(
                name="query_attendance",
                func=self._query_attendance,
                description="Query leave and attendance data. Returns: Name, Leave_Type, Start_Date, End_Date, Status, Days_Used, Days_Remaining. Input: description of what you need (e.g., 'Alice's PTO', 'pending leave requests', 'vacation days')."
            ),
            Tool(
                name="query_benefits",
                func=self._query_benefits,
                description="Query benefits enrollment data. Returns: Name, Health_Plan, Dental, Vision, 401k_Contribution, FSA. Input: description of what you need (e.g., 'Alice's benefits', 'all health plans', '401k contributions')."
            ),
            Tool(
                name="send_email",
                func=self._send_email,
                description="Send an email to an employee. Input: JSON string with 'to' (recipient email) and 'body' (message content). Example: {\"to\": \"alice@company.com\", \"body\": \"Your message\"}"
            )
        ]
    
    def _search_policies(self, query: str) -> str:
        """Search all text documents in ChromaDB."""
        self.last_tool_used = "search_policies"
        try:
            results = self.chroma_collection.query(
                query_texts=[query],
                n_results=5
            )
            
            if not results["documents"] or not results["documents"][0]:
                return "No relevant policy documents found."
            
            # Combine results with source attribution
            output = []
            for doc, metadata in zip(results["documents"][0], results["metadatas"][0]):
                source = metadata.get("source", "unknown")
                output.append(f"[From {source}]\n{doc}\n")
            
            return "\n".join(output)
            
        except Exception as e:
            return f"Error searching policies: {str(e)}"
    
    def _query_employees(self, query: str) -> str:
        """Query employee directory data."""
        self.last_tool_used = "query_employees"
        return self._query_dataframe('employees', query)
    
    def _query_salaries(self, query: str) -> str:
        """Query salary data."""
        self.last_tool_used = "query_salaries"
        return self._query_dataframe('salaries', query)
    
    def _query_performance(self, query: str) -> str:
        """Query performance review data."""
        self.last_tool_used = "query_performance"
        return self._query_dataframe('performance', query)
    
    def _query_attendance(self, query: str) -> str:
        """Query attendance/leave data."""
        self.last_tool_used = "query_attendance"
        return self._query_dataframe('attendance', query)
    
    def _query_benefits(self, query: str) -> str:
        """Query benefits enrollment data."""
        self.last_tool_used = "query_benefits"
        return self._query_dataframe('benefits', query)
    
    def _query_dataframe(self, df_name: str, query: str) -> str:
        """
        Generic dataframe query method.
        Returns the entire dataset - LLM decides how to interpret it.
        """
        try:
            df = self.dataframes.get(df_name)
            
            if df is None or df.empty:
                return f"No {df_name} data available."
            
            # Return complete dataset as string
            result = df.to_string(index=False)
            
            return f"{df_name.upper()} DATA:\n{result}\n\nQuery context: {query}"
            
        except Exception as e:
            return f"Error accessing {df_name} data: {str(e)}"
    
    def _send_email(self, email_json: str) -> str:
        """Send an email (simulated via console output)."""
        self.last_tool_used = "send_email"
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
    
    def _get_model_config(self, model_id: str) -> Tuple[str, str, str, str]:
        """
        Get model configuration from environment variables.
        
        Args:
            model_id: Model identifier (e.g., "Gpt4", "Llama31", "Gemini")
            
        Returns:
            Tuple of (url, api_key, model_name, model_type)
        """
        model_prefix = model_id.upper()
        
        url = os.getenv(f"{model_prefix}_URL")
        api_key = os.getenv(f"{model_prefix}_KEY")
        model_name = os.getenv(f"{model_prefix}_MODEL")
        model_type = os.getenv(f"{model_prefix}_TYPE", "auto")  # Default to auto-detection
        
        if not all([url, api_key, model_name]):
            raise ValueError(
                f"Model '{model_id}' not properly configured. "
                f"Required env variables: {model_prefix}_URL, {model_prefix}_KEY, {model_prefix}_MODEL"
            )
        
        return url, api_key, model_name, model_type
    
    def _create_llm(self, model_id: str):
        """
        Create LLM instance based on model_id and environment configuration.
        
        Uses explicit TYPE identifier or falls back to URL-based detection.
        """
        try:
            url, api_key, model_name, model_type = self._get_model_config(model_id)
            
            # Normalize model_type
            model_type = model_type.lower()
            
            # Determine if this is Ollama
            is_ollama = False
            
            if model_type == "ollama":
                # Explicit Ollama identifier
                is_ollama = True
            elif model_type == "auto":
                # Fallback: Auto-detect from URL
                if "localhost" in url or "127.0.0.1" in url:
                    is_ollama = True
            
            # Create appropriate LLM instance
            if is_ollama:
                print(f"🦙 Using Ollama: {model_name} at {url}")
                return ChatOllama(
                    model=model_name,
                    base_url=url,
                    temperature=0
                )
            else:
                # OpenAI-compatible API (OpenAI, Gemini, Claude, etc.)
                print(f"🤖 Using OpenAI-compatible API: {model_name} at {url}")
                return ChatOpenAI(
                    model=model_name,
                    temperature=0,
                    openai_api_key=api_key,
                    openai_api_base=url if url != "https://api.openai.com/v1" else None
                )
            
        except ValueError as e:
            raise ValueError(f"Failed to initialize model '{model_id}': {str(e)}")
    
    async def process_request(
        self,
        message: str,
        user_id: str,
        model_id: str,
        use_memory: bool,
        history: List[dict]
    ) -> Tuple[str, Optional[str]]:
        """
        Process a chat request with full agent autonomy.
        
        Args:
            message: User's message
            user_id: ID of the user making the request
            model_id: Model to use
            use_memory: Whether to use conversation memory
            history: Previous conversation history
            
        Returns:
            Tuple of (response_text, tool_used)
        """
        self.last_tool_used = None
        
        try:
            llm = self._create_llm(model_id)
            
            # Strict anti-hallucination system prompt
            system_prompt = f"""You are an HR Assistant for {user_id}.

You have access to these data sources via tools:
- search_policies: Search text documents (handbook, policies, guides)
- query_employees: Employee directory (name, email, department, role, manager, etc.)
- query_salaries: Compensation data (salary, bonus, stock, raises)
- query_performance: Performance reviews (ratings, comments, goals)
- query_attendance: Leave/PTO data (vacation, sick days, requests)
- query_benefits: Benefits enrollment (health, dental, 401k, etc.)
- send_email: Send emails to employees

CRITICAL EXECUTION RULES:
1. You MUST use the tools to get data. You do not know any answers without tools.
2. Do NOT invent or guess numbers, names, or policies.
3. If a tool returns data, rely ONLY on that data.
4. If you cannot find the answer in the tool output, say "I don't know."

Use these tools to answer questions accurately. Format responses in Markdown when helpful (tables, lists, bold)."""
            
            prompt = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                MessagesPlaceholder(variable_name="chat_history", optional=True),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad")
            ])
            
            agent = create_openai_tools_agent(llm, self.tools, prompt)
            
            agent_executor = AgentExecutor(
                agent=agent,
                tools=self.tools,
                verbose=True,
                handle_parsing_errors=True,
                max_iterations=15
            )
            
            agent_input = {"input": message}
            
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
            
            result = await agent_executor.ainvoke(agent_input)
            
            return result["output"], self.last_tool_used
            
        except Exception as e:
            print(f"❌ Agent error: {str(e)}")
            import traceback
            traceback.print_exc()
            return f"Error: {str(e)}", None