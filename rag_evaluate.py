import os
from dotenv import load_dotenv
load_dotenv()

# LangSmith API key
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY")
os.environ["LANGSMITH_TRACING"] = "true"

# Azure OpenAI environment variables
os.environ["OPENAI_API_KEY"] = os.getenv("AZURE_OPENAI_KEY")
os.environ["OPENAI_API_TYPE"] = "azure"
os.environ["OPENAI_API_BASE"] = os.getenv("AZURE_OPENAI_BASE")  # e.g., https://<your-resource>.openai.azure.com/
os.environ["OPENAI_API_VERSION"] = os.getenv("AZURE_OPENAI_API_VERSION", "2023-07-01-preview")

import openai
from langsmith import Client

# Initialize LangSmith client
client = Client()

from langsmith import Client

client = Client()

# Define dataset: these are your test cases
dataset_name = "Chatbots Evaluation"
# dataset = client.create_dataset(dataset_name)
# client.create_examples(
#     dataset_id=dataset.id,
#     examples=[
#         {
#             "inputs": {"question": "What is LangChain?"},
#             "outputs": {"answer": "A framework for building LLM applications"},
#         },
#         {
#             "inputs": {"question": "What is LangSmith?"},
#             "outputs": {"answer": "A platform for observing and evaluating LLM applications"},
#         },
#         {
#             "inputs": {"question": "What is OpenAI?"},
#             "outputs": {"answer": "A company that creates Large Language Models"},
#         },
#         {
#             "inputs": {"question": "What is Google?"},
#             "outputs": {"answer": "A technology company known for search"},
#         },
#         {
#             "inputs": {"question": "What is Mistral?"},
#             "outputs": {"answer": "A company that creates Large Language Models"},
#         }
#     ]
# )

# Azure deployment name for your model
AZURE_DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT")

# Evaluation instructions
eval_instructions = "You are an expert professor specialized in grading students' answers to questions."

def correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> bool:
    user_content = f"""You are grading the following question:
                    {inputs['question']}
                    Here is the real answer:
                    {reference_outputs['answer']}
                    You are grading the following predicted answer:
                    {outputs['response']}
                    Respond with CORRECT or INCORRECT:
                    Grade:"""
    
    response = openai.ChatCompletion.create(
        engine=AZURE_DEPLOYMENT_NAME,  # Azure deployment
        temperature=0,
        messages=[
            {"role": "system", "content": eval_instructions},
            {"role": "user", "content": user_content}
        ]
    ).choices[0].message.content.strip()

    return response.upper() == "CORRECT"

def concision(outputs: dict, reference_outputs: dict) -> bool:
    return len(outputs["response"]) < 2 * len(reference_outputs["answer"])

default_instructions = "Respond to the user's question in a short, concise manner (one short sentence)."

def my_app(question: str, instructions: str = default_instructions) -> str:
    response = openai.ChatCompletion.create(
        engine=AZURE_DEPLOYMENT_NAME,
        temperature=0,
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": question},
        ]
    )
    return response.choices[0].message.content.strip()

def ls_target(inputs: str) -> dict:
    return {"response": my_app(inputs["question"])}

# Run evaluation
experiment_results = client.evaluate(
    ls_target,
    data=dataset_name,
    evaluators=[correctness, concision],
    experiment_prefix="azure-openai-chatbot"
)


