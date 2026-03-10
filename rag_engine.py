import os
from groq import Groq
from database import search_knowledge
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def generate_answer(user_question: str):
    """Generate answer using RAG"""
    
    # Search knowledge
    docs = search_knowledge(user_question, top_k=3)
    
    if not docs:
        return {
            "response": "I don't have information about that. Please contact our team!",
            "sources_count": 0
        }
    
    # Build context
    context = "\n\n".join([doc['text'] for doc in docs])
    
    # Create prompt
    prompt = f"""You are a helpful assistant for a 3D modeling business.

Answer based on this information:
{context}

Rules:
- Be friendly and professional
- Keep answers short (2-3 sentences)
- If info not in context, say "I don't have that info"

Question: {user_question}"""
    
    # Generate answer
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=300
    )
    
    return {
        "response": response.choices[0].message.content,
        "sources_count": len(docs)
    }