import os
import glob
from operator import add as add_messages
from typing import TypedDict, Annotated, Sequence

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from langchain_groq.chat_models import ChatGroq
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, ToolMessage
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

app = FastAPI(title="PYQ RAG Assistant")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY"),
)
#asigning things that we will use later
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
pyq_dir = r"C:\Users\kamle\OneDrive\Desktop\pyqs"
persist_directory = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_pyqs")  # fixed variable name to match Chroma
collection_name = "pyq_papers"

#checking if path exists
if os.path.exists(persist_directory) and os.listdir(persist_directory):
    #exists=yes
    print("Loading existing ChromaDB vector store...")
    vectorstore = Chroma(
        persist_directory=persist_directory,  # fixed typo from persist_dictionary
        embedding_function=embeddings,
        collection_name=collection_name,
    )
else:
    if not os.path.exists(pyq_dir):
        #exists=no
        raise FileNotFoundError(f"PYQ folder not found: {pyq_dir}")

    pdf_files = sorted(glob.glob(os.path.join(pyq_dir, "*.pdf")))
    if not pdf_files:
        #is there any pdf files?=no
        raise FileNotFoundError(f"No PDF files found in: {pyq_dir}")

    pages = []
    for pdf_path in pdf_files:
        #loading pdf to document
        try:
            loader = PyPDFLoader(pdf_path)
            loaded_page = loader.load()
            for p in loaded_page:
                p.metadata["source_file"] = os.path.basename(pdf_path)
            pages.extend(loaded_page)
            print(f"Loaded {len(loaded_page)} pages from {os.path.basename(pdf_path)}")
        #for any error
        except Exception as e:
            print(f"Error loading {pdf_path}: {e}")
            raise

    print(f"Total pages loaded across {len(pdf_files)} PYQ PDFs: {len(pages)}")
    #splitting text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    pages_split = text_splitter.split_documents(pages)  # fixed split_document -> split_documents #done

    os.makedirs(persist_directory, exist_ok=True)  # fixed os.mkdir -> os.makedirs
    #storing the splitted  texts
    vectorstore = Chroma.from_documents(
        documents=pages_split,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
    print("Created ChromaDB vector store for PYQs!")

retriever = vectorstore.as_retriever(  # fixed as_retriver / retriver typos
    search_type="similarity",
    search_kwargs={"k": 5},
)

#defining tools for llm
@tool
def retriver_tool(querry:str)->str:
    """searches and return relevant questions and topics from the previous year papers"""
    docs = retriever.invoke(querry)
    if not docs:
        return "I found no relevant information in the PYQ papers."
    results = []
    for i,doc in enumerate(docs):
        source = doc.metadata.get("source_file", "Unknown Paper")
        page = doc.metadata.get("page", "N/A")
        page_num = page + 1 if isinstance(page, int) else page
        results.append(
            f"Document {i+1} [File: {source} | Page: {page_num}]:\n{doc.page_content}"
        )
    return "\n\n".join(results)

tools=[retriver_tool]
llm_with_tools=llm.bind_tools(tools)
tool_dict={our_tool.name: our_tool for our_tool in tools}

class AgentState(TypedDict):
    messages:Annotated[Sequence[BaseMessage],add_messages]

def should_continue(state:AgentState):
    """checks if last message had any tool calls"""
    result = state["messages"][-1]
    return hasattr(result, "tool_calls") and len(result.tool_calls) > 0

system_prompt = """
You are a helpful AI study assistant that answers questions based on Previous Year Question (PYQ) papers loaded into your knowledge base.
Use the retriever tool to find past questions, exam patterns, recurring topics, and relevant context. You can make multiple tool calls if needed.
Always cite the specific PYQ file name and page number from the retrieved chunks in your answers. If something is not present in the papers, say so clearly rather than guessing.
"""

def call_llm(state:AgentState)->AgentState:
    """function to call llm with current state"""
    messages=[SystemMessage(content=system_prompt) + list(state["messages"])]
    message=llm_with_tools.invoke(messages)
    return {"messages": [message]}

def take_action(state:AgentState)->AgentState:
    """Execute tool calls from the LLM's response."""
    tool_calls=state["messages"][-1].tool_calls
    result=[]
    for t in tool_calls:
        print(f"Calling Tool: {t['name']} with query: {t['args'].get('query', 'No query provided')}")

        if t['name'] not in tool_dict:
            print(f"\n {t['name']} do nt exists in function list")
            result = "Incorrect Tool Name, Please Retry and Select tool from List of Available tools."
        else:
            result = tool_dict[t["name"]].invoke(t["args"].get("query", ""))
            print(f"Result length: {len(str(result))}")
        result.append(ToolMessage(tool_call_id=t["id"], name=t["name"], content=str(result)))

    print("Tools Execution Complete. Back to the model!")
    return {"messages": result}

graph=StateGraph(AgentState)
graph.add_node("llm",call_llm)
graph.add_node("retriver_agent",retriver_tool)
graph.add_conditional_edges(
    "llm",
    should_continue,
    {True: "retriever_agent", False: END},
)
graph.add_edge("retriver_agent","llm")
graph.set_entry_point("llm")

rag_agent=graph.compile()

#API
class ChatRequest(BaseModel):
    question: str

@app.post("/chat")
async def chat_endpoint(req:ChatRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        result=rag_agent.invoke({"messages":HumanMessage(content=req.question)})
        return {"answer": result["messages"][-1].content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def serve_home():
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "practice.html")
    return FileResponse(html_path)
