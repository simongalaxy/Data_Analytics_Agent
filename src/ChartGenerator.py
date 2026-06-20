from pandasai import SmartDataframe
from pandasai.llm.base import LLM
import pandas as pd

from src.logger import Logger
from src.Settings import settings


class ChartGenerator:
    def __init__(self, logger: Logger, df: pd.DataFrame):
        
        # initiate logger.
        self.logger = logger

        # setup llm for pandas AI.
        self.ollama_llm = LLM(
            api_base=settings.openai_api_base, 
            model=settings.model_name
        )
        self.sdf = SmartDataframe(
            df=df,
            config={"llm": self.ollama_llm}
        )
        
    def generate_chart(self, goal: str):
        return self.sdf.chat(query=goal)