import os
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

print("\n" + "="*60)
print("INITIALIZING FREE AI CHATBOT SYSTEM")
print("="*60)

# Load FREE embedding model
print("\n[1/3] Loading FREE embedding model...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
print("✅ Embedding model loaded (dimension: 384)")

# Connect to Pinecone
print("\n[2/3] Connecting to Pinecone...")
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = os.getenv("PINECONE_INDEX_NAME", "chatbot-3d")

# Create index if needed
existing_indexes = pc.list_indexes().names()
if index_name not in existing_indexes:
    print(f"[3/3] Creating index '{index_name}'...")
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
    print(f"✅ Index '{index_name}' created!")
else:
    print(f"✅ Index '{index_name}' already exists")

index = pc.Index(index_name)
stats = index.describe_index_stats()
print(f"\n📊 Current Stats: {stats['total_vector_count']} knowledge items")
print("="*60 + "\n")

def get_embedding(text: str):
    """Convert text to numbers"""
    return embedding_model.encode(text).tolist()

def add_knowledge(content: str, doc_id: str, category: str = "general"):
    """Add knowledge to database"""
    embedding = get_embedding(content)
    index.upsert(vectors=[{
        "id": doc_id,
        "values": embedding,
        "metadata": {"text": content, "category": category}
    }])
    return True

def search_knowledge(query: str, top_k: int = 3):
    """Search for relevant knowledge"""
    query_embedding = get_embedding(query)
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )
    return [
        {"text": match['metadata']['text'], "score": match['score']}
        for match in results['matches']
    ]

def get_all_knowledge():
    """Get stats"""
    stats = index.describe_index_stats()
    return {
        "total_vectors": stats['total_vector_count'],
        "dimension": stats['dimension']
    }

def delete_knowledge(doc_id: str):
    """Delete item"""
    index.delete(ids=[doc_id])
    return True

def clear_all_knowledge():
    """Clear everything"""
    index.delete(delete_all=True)
    return True