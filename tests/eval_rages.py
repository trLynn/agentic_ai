from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevance
from datasets import Dataset
from app.agent.graph import research_agent

def evaluate_agent_quality(topic: str):
    res = research_agent.invoke({"topic": topic})
    
    data_sample = {
        'question': [topic],
        'answer': [res['final_report']],
        'contexts': [[d['content'] for d in res['retrieved_docs']]]
    }
    
    dataset = Dataset.from_dict(data_sample)
    score = evaluate(dataset, metrics=[faithfulness, answer_relevance])
    print("Agent Evaluation Score:", score)

if __name__ == "__main__":
    evaluate_agent_quality("Recent advances in edge-based federated learning")