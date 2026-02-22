

# from fastapi import FastAPI

# app = FastAPI()

# @app.get("/status")
# def get_status():
#     return {"status": "Floor manager assigned & server is running and is ready to recieve requests"}



from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict,Optional

#import factory machines
from src.data_loader import load_store_summary
from src.row_to_text import row_to_text
from src.embedding import EmbeddingEngine
from src.vector_store import add_to_vector_store, reset_collection

#All sql & rag retriver machines are inside hybrid executor
from src.hybrid_executor import HybridExecutor
from src.final_llm_ans_gen import HybridLLMAnswerGenerator


#step2, initialzise the factory , keep it running 
reset_collection() #if any embedding there delete it
df = load_store_summary() #load the raw csv data
texts,metadatas,ids = [],[],[]
for idx,row in df.iterrows():
    texts.append(row_to_text(row))
    metadatas.append({
            "store" : row["store"],
            "article": row["article"],
            "month" : row["month"],
            })
    ids.append(f"row_{idx}")

#convert list of texts in to embeddings
embedder = EmbeddingEngine()
embeddings = embedder.embed_texts(texts)

#store inthe Vector DB
add_to_vector_store(
        texts = texts,
        embeddings = embeddings,
        metadatas = metadatas,
        ids = ids)
    
#Iniitialize Hybrid Executor
executor = HybridExecutor()#query router class object is inside this 
final_answer_generator = HybridLLMAnswerGenerator()
    
app = FastAPI(title="Retail Supply Chain Hybrid RAG API")

########################################################################
#request/response models
class AskRequest(BaseModel):
    question: str
    filters: Optional[Dict[str,str]] = None

class AskResponse(BaseModel):
    route_type: str
    answer: str
    rag_result: Optional[Dict] = None
    sql_result: Optional[Dict] = None

########################################################################

#endpoint to check server status
@app.get("/ping")
def ping():
    return {"status": "Floor manager assigned & server is running and is ready to recieve requests"}

#Main end point post /ask
@app.post("/ask",response_model=AskResponse)
def ask(request: AskRequest):
    query = request.question
    filters = request.filters or {}

    output = executor.execute(query, filters)
    final_answer = final_answer_generator.generate_answer(question=query,output=output)

    return AskResponse(
        route_type=output["route_type"],
        answer=final_answer,
        rag_result=output.get("rag_result"),
        sql_result=output.get("sql_result")
    )