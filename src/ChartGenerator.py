from pandasai import SmartDataframe
from pandasai_litellm.litellm import LiteLLM
import pandas as pd

from src.logger import Logger
from src.Settings import settings


class ChartGenerator:
    def __init__(self, logger: Logger, df: pd.DataFrame):
        
        # initiate logger.
        self.logger = logger

        # setup llm for pandas AI.
        # self.ollama_llm = LocalLLM(
        #     api_base=settings.openai_api_base, 
        #     model=settings.model_name,
        #     api_key=settings.openai_api_key
        # )
        
        self.ollama_llm = LiteLLM(
            model="ollama/qwen2.5:7b",
            
        )
        self.sdf = SmartDataframe(
            df=df,
            config={"llm": self.ollama_llm}
        )
        
    def generate_chart(self, goal: str):
        return self.sdf.chat(query=goal)