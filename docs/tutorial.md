# Getting Started with AI Agents using LangChain and LangGraph

Welcome! This tutorial is designed for beginners who want to learn how to build simple AI agents using Python, LangChain, and LangGraph. No prior experience with AI or machine learning is required. We will walk through the code in `test.ipynb` step by step, explaining every concept in detail.

## What is an AI Agent?
An AI agent is a program that can make decisions, interact with users, and perform tasks using artificial intelligence. In this tutorial, our agent will use a language model (like ChatGPT) to have conversations and analyze responses.

## What are LangChain and LangGraph?
- **LangChain** is a Python library that makes it easy to work with language models (like OpenAI's GPT models) in your own applications.
- **LangGraph** is a library that helps you build workflows (graphs) where each step can use a language model or other logic. It lets you chain together different actions, like asking a question and then analyzing the answer.

---

## Step 1: Setting Up Your Environment

Before running the code, make sure you have:
- Python 3.8 or newer
- The required packages installed (see `requirments.txt`)
- An OpenAI API key (get one from https://platform.openai.com/)
- A `.env` file in your project folder with this line:
  ```
  OPENAI_API_KEY="your-api-key-here"
  ```

---

## Step 2: Loading Environment Variables

```python
from dotenv import load_dotenv
import os
load_dotenv()
```
**Explanation:**
- Loads your API key and other settings from the `.env` file so you don't have to put secrets in your code.

---

## Step 3: Checking the API Key

```python
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is missing in your .env")
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
```
**Explanation:**
- Gets your API key from the environment.
- Stops the program if the key is missing, so you don't get confusing errors later.

---

## Step 4: Importing LangChain

```python
from langchain_openai import ChatOpenAI
```
**Explanation:**
- Imports the class that lets you talk to OpenAI's language models.

---

## Step 5: Creating a Chat Model

```python
chat_model = ChatOpenAI(model="gpt-4o-mini", temperature=0.9)
```
**Explanation:**
- Sets up a chatbot using OpenAI's GPT-4o-mini model.
- `temperature=0.9` means the bot will be creative and varied in its answers.

---

## Step 6: Testing the Model

```python
chat_model.invoke("Hello, how are you?").content
```
**Explanation:**
- Sends a message to the AI and prints the response.

---

## Step 7: Defining the Graph State

```python
from typing import Annotated, TypedDict
from operator import add
from langchain_core.messages import AnyMessage, AIMessage, HumanMessage

class GraphState(TypedDict):
    messages: Annotated[list[AnyMessage], add]
    lim_calls: int
```
**Explanation:**
Think of the "graph state" as a notebook or a logbook that keeps track of everything that happens in your AI workflow. In our case, it stores:
- The conversation history (all the messages exchanged so far)
- A counter for how many steps or actions have been taken

This is like keeping a chat transcript and a step counter so you always know what has happened and how many times you've interacted with the AI. This makes it possible for the workflow to remember previous messages and make decisions based on the conversation so far.

**Example:**
If you send two messages to the AI, the state might look like this:
```
{
    "messages": [
        HumanMessage(content="Hello!"),
        AIMessage(content="Hi there! How can I help?")
    ],
    "lim_calls": 2
}
```

---

## Step 8: Creating Node Functions

### 8.1: LLM Call Node
```python
def llm_call(state: GraphState) -> dict:
    """Call the LLM using conversational messages and append AI response."""
    responce = chat_model.invoke(state['messages'])
    return {
        "messages": responce
    }
```

In LangGraph, a "node" is like a step or a station in a workflow. Each node does a specific job. You can think of it like a recipe, where each step (node) does something with the ingredients (data/state) and passes it on.

### 8.1: LLM Call Node
```python
def llm_call(state: GraphState) -> dict:
    """Call the LLM using conversational messages and append AI response."""
    responce = chat_model.invoke(state['messages'])
    return {
        "messages": responce
    }
```
**Explanation:**
This function is a node that talks to the AI. It takes the current conversation (the state), sends it to the AI model, and gets a new response. It then returns the new message so it can be added to the conversation history.

**Analogy:**
Imagine you are texting a friend. You send a message, and your friend replies. This function is like the friend who reads your message and sends a reply back.

**Example:**
If the conversation so far is:
```
messages = [HumanMessage(content="What's the weather?")]
```
The function will send this to the AI, and the AI might reply:
```
AIMessage(content="It's sunny today!")
```
The new state will include both messages.

### 8.2: Token Counter Node
```python
def token_counter(state: GraphState) -> dict:
    """Count tokens (simple word count) in the last AI message."""
    last_meg = state["messages"][-1]
    text = last_meg.content
    tocken_number = len(text.split())
    summery = f"Total token number in generated answer (word count) is {tocken_number}"
    return{
        "messages": [AIMessage(content=summery)]
    }
```

### 8.2: Token Counter Node
```python
def token_counter(state: GraphState) -> dict:
    """Count tokens (simple word count) in the last AI message."""
    last_meg = state["messages"][-1]
    text = last_meg.content
    tocken_number = len(text.split())
    summery = f"Total token number in generated answer (word count) is {tocken_number}"
    return{
        "messages": [AIMessage(content=summery)]
    }
```
**Explanation:**
This function is another node in the workflow. Its job is to look at the last message from the AI, count how many words ("tokens") are in it, and then add a new message to the conversation with that count.

**Analogy:**
Imagine you have a friend who, after every reply, tells you how many words they just used. This function does exactly that for the AI's response.

**Example:**
If the last AI message was:
```
AIMessage(content="It's sunny today!")
```
The function will count 3 words and add a message:
```
AIMessage(content="Total token number in generated answer (word count) is 3")
```

---

## Step 9: Building the Workflow Graph

```python
from langgraph.graph import StateGraph
builder = StateGraph(GraphState)

# Add nodes
builder.add_node("llm_call", llm_call)
builder.add_node("tocken_count", token_counter)

# Set entry and finish points
builder.set_entry_point("llm_call")
builder.add_edge("llm_call", "tocken_count")
builder.set_finish_point("tocken_count")

# Compile the graph
app = builder.compile()
```

## Step 9: Building the Workflow Graph

Now that we have our nodes (steps), we need to connect them into a workflow. This is like drawing a flowchart where each box is a step, and arrows show the order.

```python
from langgraph.graph import StateGraph
builder = StateGraph(GraphState)

# Add nodes (steps) to the graph
builder.add_node("llm_call", llm_call)         # Step 1: Get AI response
builder.add_node("tocken_count", token_counter) # Step 2: Count words in the response

# Set where the workflow starts
builder.set_entry_point("llm_call")

# Connect the steps: after getting the AI response, go to the word counter
builder.add_edge("llm_call", "tocken_count")

# Set where the workflow ends
builder.set_finish_point("tocken_count")

# Compile the graph to finalize the workflow
app = builder.compile()
```
**Explanation:**
This code builds the workflow:
- First, the AI responds to the user's message.
- Then, the workflow moves to the token counter, which analyzes the AI's reply.
- The workflow ends after the word count is added.

**Analogy:**
Think of this like a relay race: the first runner (AI) finishes and hands the baton to the second runner (token counter), who then finishes the race.

**Example:**
If you start the workflow with the message "Hello!", the AI will reply, and then the token counter will tell you how many words were in the AI's reply.

---

## Step 10: Visualizing the Graph

```python
from IPython.display import display, Image

display(Image(app.get_graph().draw_mermaid_png()))
```
**Explanation:**
- Shows a diagram of the workflow so you can see how the steps connect.

---

## Next Steps
- Try changing the prompt or adding more nodes to the graph.
- Explore LangChain and LangGraph documentation for more advanced features.

Congratulations! You have built your first AI agent workflow using LangChain and LangGraph.
