from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from models import ChatMessage, ChatResponse, KnowledgeItem, UploadResponse
from rag_engine import generate_answer
from database import add_knowledge, get_all_knowledge, delete_knowledge, clear_all_knowledge
import uuid

app = FastAPI(title="3D Chatbot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store items in memory for listing
knowledge_items = {}

@app.get("/")
async def root():
    return {"status": "running", "message": "3D Chatbot API is live!"}

@app.post("/chat", response_model=ChatResponse)
async def chat(message: ChatMessage):
    try:
        result = generate_answer(message.text)
        return ChatResponse(
            response=result['response'],
            sources_count=result['sources_count']
        )
    except Exception as e:
        print(f"❌ Chat error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/admin/knowledge", response_model=UploadResponse)
async def add_knowledge_item(item: KnowledgeItem):
    try:
        doc_id = item.id or str(uuid.uuid4())
        
        # Add to Pinecone
        add_knowledge(item.content, doc_id, item.category)
        
        # Store in memory for listing
        knowledge_items[doc_id] = {
            "id": doc_id,
            "content": item.content,
            "category": item.category
        }
        
        print(f"✅ Added knowledge: {doc_id}")
        
        return UploadResponse(
            success=True,
            message="Knowledge added successfully!",
            items_added=1
        )
    except Exception as e:
        print(f"❌ Error adding: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.put("/admin/knowledge/{doc_id}")
async def update_knowledge_item(doc_id: str, item: KnowledgeItem):
    """Update existing knowledge item"""
    try:
        # Delete old from Pinecone
        delete_knowledge(doc_id)
        
        # Add updated version to Pinecone
        add_knowledge(item.content, doc_id, item.category)
        
        # Update in memory
        knowledge_items[doc_id] = {
            "id": doc_id,
            "content": item.content,
            "category": item.category
        }
        
        print(f"✅ Updated knowledge: {doc_id}")
        
        return {"success": True, "message": "Knowledge updated successfully"}
        
    except Exception as e:
        print(f"❌ Update error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/admin/upload-file")
async def upload_file(file: UploadFile = File(...)):
    try:
        content = await file.read()
        text = content.decode('utf-8')
        chunks = [c.strip() for c in text.split('\n\n') if c.strip()]
        
        for i, chunk in enumerate(chunks):
            doc_id = f"file_{i}_{uuid.uuid4()}"
            add_knowledge(chunk, doc_id, "uploaded")
            
            # Store in memory
            knowledge_items[doc_id] = {
                "id": doc_id,
                "content": chunk,
                "category": "uploaded"
            }
        
        print(f"✅ Uploaded {len(chunks)} chunks")
        
        return UploadResponse(
            success=True,
            message=f"Uploaded {len(chunks)} items",
            items_added=len(chunks)
        )
    except Exception as e:
        print(f"❌ Upload error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/admin/knowledge")
async def get_knowledge():
    """Get knowledge stats and list"""
    try:
        stats = get_all_knowledge()
        
        # Return stats + items list
        return {
            "stats": stats,
            "items": list(knowledge_items.values())
        }
    except Exception as e:
        print(f"❌ Get knowledge error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/admin/knowledge/{doc_id}")
async def delete_knowledge_item(doc_id: str):
    """Delete specific knowledge item"""
    try:
        # Delete from Pinecone
        delete_knowledge(doc_id)
        
        # Remove from memory
        if doc_id in knowledge_items:
            del knowledge_items[doc_id]
        
        print(f"✅ Deleted: {doc_id}")
        
        return {"success": True, "message": "Knowledge deleted"}
        
    except Exception as e:
        print(f"❌ Delete error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/admin/knowledge")
async def clear_knowledge():
    """Clear entire knowledge base"""
    try:
        # Clear Pinecone
        clear_all_knowledge()
        
        # Clear memory
        knowledge_items.clear()
        
        print("✅ All knowledge cleared")
        
        return {"success": True, "message": "All knowledge cleared"}
        
    except Exception as e:
        print(f"❌ Clear error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))