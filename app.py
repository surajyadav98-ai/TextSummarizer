
from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re
from fastapi.responses import HTMLResponse

#initilize our fastapi app
app = FastAPI(title="Text Summarizer APP", description="text Summarization using T5", version="1.0")

#model and tokenizer
model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model")

#device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():

    device = torch.device("cuda")
else:
    device = torch.device("cpu")

model.to(device)

#input schema for dialogue => string
class DialogueInput(BaseModel):
    dialogue: str

def clean_data(text):
    text = re.sub(r"\r\n", " ", text)  #lines
    text = re.sub(r"\s+", " ", text)   #space
    text = re.sub(r"<.*?>", " ", text) #html tags <p> <h1>
    text = text.strip().lower()
    return text

def summarize_dialogue(dialogue: str) -> str:
    dialogue = clean_data(dialogue)  #clean

    #tokenize
    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    #generate summary => in token_ids form
    model.to(device)
    target = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=150,
        num_beams=8,
        early_stopping=True
    )

    #token_ids convert to text => decoding
    summary = tokenizer.decode(target[0], skip_special_tokens=True)
    return summary

#api endpoint for summarization
@app.post("/summarize")
async def create_item(dialogue_input: DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary": summary}

#serve index.html
@app.get("/", response_class=HTMLResponse)
async def home():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()