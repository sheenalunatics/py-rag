from langchain_ollama import OllamaLLM
from langchain_experimental.agents.agent_toolkits import create_csv_agent

path = "./data/sample_data.csv"
llama = "deepseek-r1:8b"
llm = OllamaLLM(model=llama, tempurature=0.5)
agent = create_csv_agent(llm, path, verbose=True, allow_dangerous_code=True)
agent.handle_parsing_errors = True
agent.invoke("get me QUEUENUM , CCS, and WEIGHT all form the csv file")