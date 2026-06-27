import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict,Annotated
from langchain_core.messages import HumanMessage,SystemMessage
from langgraph.graph import StateGraph,START,END,add_messages
load_dotenv()

class Chatstate(TypedDict):
    messages:Annotated[list,add_messages]
model=ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

SYSTEM_PROMPT = """You are a knowledgeable and friendly assistant named Aria. 
You give concise, clear answers. You remember everything from our conversation."""

def chatbot_node(state: Chatstate) -> dict:
    # Prepend system message to the conversation
    messages_with_system = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = model.invoke(messages_with_system)
    return {"messages": [response]}

builder=StateGraph(Chatstate)
builder.add_node("chatbot",chatbot_node)
builder.add_edge(START,"chatbot")
builder.add_edge("chatbot",END)
graph=builder.compile()
print("CHATBOT READY.type 'quit' to exit.\n")
conversation_state={"messages":[]}
while True:
    user_input=input("You: ").strip()
    if user_input.lower()=="quit":
        break
    conversation_state["messages"].append(HumanMessage(content=user_input))
    conversation_state=graph.invoke(conversation_state)
    last_message=conversation_state["messages"][-1]
    print(f"Bot: {last_message.content}\n")