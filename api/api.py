from fastapi import FastAPI
from pydantic import BaseModel
from service.agent.agent import ask

app = FastAPI()


class Question(BaseModel):
    question: str


@app.post("/")
def get_data(question: Question):
    answer = ask(question.question)
    return answer
