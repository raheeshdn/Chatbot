
import os
import json
import time
import hashlib
from pathlib import Path

import streamlit as st
import chromadb

from dotenv import load_dotenv
# from google import genai
from pypdf import PdfReader
from groq import Groq


# 1. BASIC SETTINGS


st.set_page_config(
    page_title="Personal AI Chatbot",
    page_icon="🤖",
    layout="wide"
)

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CHAT_FILE = DATA_DIR / "conversations.json"
CHROMA_DIR = DATA_DIR / "chroma_db"

DATA_DIR.mkdir(exist_ok=True)

MODEL_NAME = "openai/gpt-oss-120b"



# 2. GROQ API CONNECTION

@st.cache_resource
def get_client():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        return None

    return Groq(api_key=api_key)


def generate_response(prompt):

    client = get_client()

    if client is None:
        raise ValueError("Groq API key missing. Check .env file.")

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.7
    )

    return response.choices[0].message.content



# 3. JSON CONVERSATION STORAGE

def load_chats():

    if not CHAT_FILE.exists():
        return {}

    try:
        with open(CHAT_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except Exception:
        st.error("Unable to read chat history.")
        return {}


def save_chats(chats):

    try:
        with open(CHAT_FILE, "w", encoding="utf-8") as file:
            json.dump(
                chats,
                file,
                indent=4,
                ensure_ascii=False
            )

    except Exception as error:
        st.error(f"Chat saving error: {error}")


def create_chat():

    chat_id = str(time.time_ns())

    chats = load_chats()

    chats[chat_id] = {
        "title": "New Conversation",
        "messages": []
    }

    save_chats(chats)

    return chat_id


# 4. CHROMADB SETUP


@st.cache_resource
def get_database():

    database = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    memory_collection = database.get_or_create_collection(
        name="user_memories"
    )

    document_collection = database.get_or_create_collection(
        name="documents"
    )

    return memory_collection, document_collection



# 5. LONG-TERM MEMORY EXTRACTION


def extract_memories(user_message):

    prompt = f"""
You are a user memory extraction assistant.

Identify important information that may be useful
in future conversations.

Examples:
- User name
- Interests
- Learning goals
- Career goals
- Stable preferences

Do not save:
- Normal questions
- Temporary information
- Passwords or API keys
- Sensitive personal information

Return ONLY JSON:

{{"memories": ["memory 1", "memory 2"]}}

If no important information is found:

{{"memories": []}}

User message:
{user_message}
"""

    try:

        result = generate_response(prompt)

        cleaned = result.replace("```json", "").replace("```", "").strip()

        start = cleaned.find("{")
        end = cleaned.rfind("}") + 1

        if start == -1 or end == 0:
            return []

        data = json.loads(cleaned[start:end])

        return data.get("memories", [])

    except Exception:
        return []


def save_memories(user_message):

    memory_collection, _ = get_database()

    memories = extract_memories(user_message)

    for memory in memories:

        memory = str(memory).strip()

        if not memory:
            continue

        memory_id = hashlib.sha256(
            memory.lower().encode()
        ).hexdigest()

        # Avoid duplicate memories
        existing = memory_collection.get(
            ids=[memory_id]
        )

        if not existing["ids"]:

            memory_collection.add(
                ids=[memory_id],
                documents=[memory]
            )


# ==========================================
# 6. RETRIEVE LONG-TERM MEMORIES
# ==========================================

def retrieve_memories(question):

    memory_collection, _ = get_database()

    if memory_collection.count() == 0:
        return []

    results = memory_collection.query(
        query_texts=[question],
        n_results=min(3, memory_collection.count())
    )

    return results["documents"][0]



# 7. DOCUMENT UPLOAD AND TEXT EXTRACTION

def extract_document_text(uploaded_file):

    if uploaded_file.name.lower().endswith(".txt"):

        return uploaded_file.getvalue().decode(
            "utf-8",
            errors="ignore"
        )

    elif uploaded_file.name.lower().endswith(".pdf"):

        pdf = PdfReader(uploaded_file)

        text = ""

        for page in pdf.pages:
            text += page.extract_text() or ""

        return text

    return ""


# ==========================================
# 8. DOCUMENT CHUNKING
# ==========================================

def split_text(text):

    chunk_size = 800
    overlap = 100

    text = " ".join(text.split())

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunks.append(text[start:end])

        start += chunk_size - overlap

    return chunks


# ==========================================
# 9. SAVE DOCUMENTS IN CHROMADB
# ==========================================

def save_document(uploaded_file):

    _, document_collection = get_database()

    file_bytes = uploaded_file.getvalue()

    file_hash = hashlib.sha256(file_bytes).hexdigest()

    existing = document_collection.get(
        where={"file_hash": file_hash},
        include=[]
    )

    if existing["ids"]:
        return "Document already uploaded."

    text = extract_document_text(uploaded_file)

    if not text.strip():
        return "No readable text found in document."

    chunks = split_text(text)

    ids = []
    metadatas = []

    for index, chunk in enumerate(chunks):

        ids.append(f"{file_hash}_{index}")

        metadatas.append({
            "file_hash": file_hash,
            "file_name": uploaded_file.name,
            "chunk_number": index
        })

    document_collection.add(
        ids=ids,
        documents=chunks,
        metadatas=metadatas
    )

    return f"{uploaded_file.name} uploaded successfully!"


# ==========================================
# 10. RETRIEVE DOCUMENT INFORMATION
# ==========================================

def retrieve_documents(question):

    _, document_collection = get_database()

    if document_collection.count() == 0:
        return []

    results = document_collection.query(
        query_texts=[question],
        n_results=min(3, document_collection.count())
    )

    return results["documents"][0]


# ==========================================
# 11. PROMPT ENGINEERING AND RAG
# ==========================================

def chatbot_response(question, history):

    memories = retrieve_memories(question)

    documents = retrieve_documents(question)

    memory_context = "\n".join(memories)

    document_context = "\n".join(documents)

    if not memory_context:
        memory_context = "No relevant user memories found."

    if not document_context:
        document_context = "No relevant document information found."

    history_text = ""

    for message in history[-12:]:

        history_text += (
            f'{message["role"]}: {message["content"]}\n'
        )

    prompt = f"""
You are a helpful personal AI assistant.

Follow these rules:

1. Answer the current user question.
2. Always reply in English..
3. Use conversation history when relevant.
4. Use relevant long-term memories.
5. Use uploaded document information when relevant.
6. Never invent information from documents or memories.
7. If a document question cannot be answered
   from retrieved content, clearly say so.
8. You may use general knowledge for unrelated
   questions, but do not pretend it came from a document.
9. Give clear and beginner-friendly answers.


LONG-TERM USER MEMORIES:
{memory_context}

UPLOADED DOCUMENT INFORMATION:
{document_context}

CURRENT CONVERSATION HISTORY:
{history_text}

CURRENT USER QUESTION:
{question}

ANSWER:
"""

    return generate_response(prompt)


# ==========================================
# 12. STREAMLIT USER INTERFACE
# ==========================================

st.title("🤖 Personal AI Chatbot")

st.caption(
    "Multi Chat Memory | Groq API | ChromaDB | Document RAG"
)

if get_client() is None:
    st.error("Groq API key missing. Check your .env file.")
    st.stop()


# ==========================================
# 13. SESSION STATE
# ==========================================

if "selected_chat" not in st.session_state:

    chats = load_chats()

    if chats:

        st.session_state.selected_chat = list(chats.keys())[-1]

    else:

        st.session_state.selected_chat = create_chat()


# ==========================================
# 14. SIDEBAR - CHAT MANAGEMENT
# ==========================================

with st.sidebar:

    st.header("💬 Conversations")

    if st.button("➕ New Conversation", use_container_width=True):

        st.session_state.selected_chat = create_chat()

        st.rerun()

    st.divider()

    chats = load_chats()

    for chat_id in list(chats.keys())[::-1]:

        title = chats[chat_id]["title"]

        col1, col2 = st.columns([5, 1])

        with col1:

            if st.button(
                title[:25],
                key=f"chat_{chat_id}",
                use_container_width=True
            ):

                st.session_state.selected_chat = chat_id

                st.rerun()

        with col2:

            if st.button("🗑️", key=f"delete_{chat_id}"):

                chats.pop(chat_id)

                save_chats(chats)

                if st.session_state.selected_chat == chat_id:

                    if chats:

                        st.session_state.selected_chat = list(chats.keys())[-1]

                    else:

                        st.session_state.selected_chat = create_chat()

                st.rerun()

    st.divider()

    st.header("📄 Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if uploaded_files:

        for uploaded_file in uploaded_files:

            try:

                message = save_document(uploaded_file)

                st.success(message)

            except Exception as error:

                st.error(f"Upload error: {error}")


# ==========================================
# 15. DISPLAY SELECTED CONVERSATION
# ==========================================

chats = load_chats()

selected_id = st.session_state.selected_chat

if selected_id not in chats:

    selected_id = create_chat()

    st.session_state.selected_chat = selected_id

    chats = load_chats()

current_chat = chats[selected_id]

st.subheader(current_chat["title"])

for message in current_chat["messages"]:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==========================================
# 16. USER INPUT AND CHAT RESPONSE
# ==========================================

user_question = st.chat_input("Ask me anything...")

if user_question:

    current_chat["messages"].append({
        "role": "user",
        "content": user_question
    })

    if current_chat["title"] == "New Conversation":

        current_chat["title"] = user_question[:30]

    chats[selected_id] = current_chat

    save_chats(chats)

    with st.chat_message("user"):

        st.markdown(user_question)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                # Pass previous messages from this conversation
                history = current_chat["messages"][:-1]

                answer = chatbot_response(
                    user_question,
                    history
                )

                st.markdown(answer)

                current_chat["messages"].append({
                    "role": "assistant",
                    "content": answer
                })

                chats[selected_id] = current_chat

                save_chats(chats)

                # Save important information separately
                try:
                    save_memories(user_question)

                except Exception as memory_error:
                    st.warning(
                        f"Memory saving failed: {memory_error}"
                    )

            except Exception as error:

                st.error(f"Chat error: {error}")
