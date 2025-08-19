# -*- coding: utf-8 -*-
import os
from dotenv import load_dotenv
# imports you already had + MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
)
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

load_dotenv()

# ===== In-memory store for chat histories =====
store = {}
def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

# ===== Model =====
# depending on your langchain version you can use either model_name or model
llm = ChatOpenAI(model_name="gpt-5-nano")

# ===== System Prompt =====
system_template = """
You are an expert all the knowledge of world and always answer user questions about the provided content.
Tasks:
1. Respond in a friendly and supportive way.
2. Always include a **Summary** at the end of your response.
3. Use **bold headings** in the response. 
4. Always keep the **chat history** in your mind.
5. Use emojis where appropriate 😊
6. Bold important words or sentences.
"""

system_prompt = SystemMessagePromptTemplate.from_template(system_template)
human_prompt = HumanMessagePromptTemplate.from_template("{input}")

# <-- IMPORTANT: add a MessagesPlaceholder named "history" -->
chat_prompt = ChatPromptTemplate.from_messages(
    [system_prompt, MessagesPlaceholder(variable_name="history"), human_prompt]
)

# ====== Combine Prompt + Model ======
chain = chat_prompt | llm

# ===== Wrap with RunnableWithMessageHistory =====
with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",     # must match HumanMessagePromptTemplate
    history_messages_key="history", # this name must match MessagesPlaceholder.variable_name
)

session_id = "user123"
RATIO = 5
counter = 0

while True:
    query = input("\nEnter your Question: ")
    if query.lower() == "exit":
        break
    
    counter += 1
    response = with_history.invoke(
        {"input": query},
        config={"configurable": {"session_id": session_id}}
    )

    if hasattr(response, "content"):
        print("\nAI:", response.content)
    elif hasattr(response, "text"):
        print("\nAI:", response.text)
    else:
        print("\nAI (raw):", response)

    # Print history every RATIO turns
    if counter % RATIO == 0:
        print("\n ===== Chat History =====")
        for msg in get_session_history(session_id).messages:
            role = "USER" if msg.type == "human" else "AI"
            print(f"{role}: {msg.content}")
        print("==================================\n")
