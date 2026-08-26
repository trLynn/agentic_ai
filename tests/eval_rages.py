import os
from dotenv import load_dotenv
load_dotenv()

from ragas import evaluate
from ragas.metrics import Faithfulness, AnswerRelevancy
from datasets import Dataset
from langchain_groq import ChatGroq
from langchain_community.embeddings import FastEmbedEmbeddings
from app.agent.graph import research_agent

def run_evaluation():
    topic = "Recent advances in edge-based federated learning"
    config = {"configurable": {"thread_id": "eval_test_1"}}
    
    # 1. Agent Graph ကို စတင် Run ပါ
    res = research_agent.invoke({"topic": topic}, config=config)
    final_res = research_agent.invoke(None, config=config)
    
    # 2. Evaluation Dataset ပြင်ဆင်ပါ
    data_sample = {
        'question': [topic],
        'answer': [final_res.get('final_report', '')],
        'contexts': [[d['content'] for d in final_res.get('retrieved_docs', [])]]
    }
    dataset = Dataset.from_dict(data_sample)
    
    # 3. Free Evaluator LLM & Embeddings Setup
    evaluator_llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY")
    )
    evaluator_embeddings = FastEmbedEmbeddings()

    # 4. Metric Object များကို Class Name (Uppercase) ဖြင့် Instantiate လုပ်၍ LLM/Embedding များကို တိုက်ရိုက် သတ်မှတ်ပါ
    metrics = [
        Faithfulness(llm=evaluator_llm),
        AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)
    ]
    
    # 5. Ragas Evaluation စတင်ပါ
    score = evaluate(
        dataset=dataset, 
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings
    )
    
    print("\n=== RAGAS EVALUATION METRICS ===")
    print(score)

if __name__ == "__main__":
    run_evaluation()