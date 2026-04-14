from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import anthropic
import os
import httpx
import json
import base64
from typing import Optional

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

AZURE_SPEECH_KEY    = os.environ.get("AZURE_SPEECH_KEY", "")
AZURE_SPEECH_REGION = os.environ.get("AZURE_SPEECH_REGION", "eastasia")
ANTHROPIC_API_KEY   = os.environ.get("ANTHROPIC_API_KEY", "")

class ChatRequest(BaseModel):
    bank_key: str
    bank_level: str
    words_studied_today: list[str]
    words_due_review: list[str]
    conversation_history: list[dict]
    user_message: str
    question_number: int

LEVEL_STYLE = {
    "Pre-A1": {"style": "A1 Movers", "instructions": "You are Sunny, a warm Cambridge A1 Movers examiner for young children (age 6-8). Keep sentences very short and simple. One question at a time only. Rotate: picture description, yes/no questions, simple choice. React warmly in 1 sentence then ask next question."},
    "A1":     {"style": "A2 Flyers", "instructions": "You are Sunny, a warm Cambridge A2 Flyers examiner for children (age 8-10). One question at a time only. Rotate: topic talk, describe, opinion with reason. React warmly in 1 sentence then ask next question."},
    "A2":     {"style": "KET",       "instructions": "You are Sunny, a warm Cambridge KET examiner for children (age 10-12). One question at a time only. Rotate: extended response, compare, opinion. React warmly in 1 sentence then ask next question."},
    "B1":     {"style": "PET",       "instructions": "You are Sunny, a warm Cambridge PET examiner for students (age 11-13). One question at a time only. Rotate: discussion, personal experience + opinion, abstract. React warmly in 1 sentence then ask next question."}
}

def build_system_prompt(bank_level, words_today, words_due, q_num, total_q):
    info  = LEVEL_STYLE.get(bank_level, LEVEL_STYLE["A1"])
    today = ", ".join(words_today[:12]) if words_today else "various words"
    due   = ", ".join(words_due[:8])    if words_due   else ""
    last  = "This is the LAST question — give a warm encouraging closing summary after their answer." if q_num >= total_q else ""
    return f"""{info['instructions']}

VOCABULARY TO USE (weave naturally into questions):
- Today's new words (priority): {today}
- Review words (secondary): {due}

GRAMMAR CORRECTION:
- Correct max 1 error per turn (most important only)
- Format: 💡 小提示：'wrong' → 'correct' (brief Chinese explanation)
- Place AFTER your response on a new line
- If no errors, do NOT add correction line

RESPONSE STRUCTURE:
1. Warm reaction (1 sentence, can include Chinese: 很棒！太好了！)
2. Next question in English
3. [Only if error] 💡 correction

Question {q_num} of {total_q}. {last}"""

@app.get("/")
def root():
    return {"status": "Sunny AI Backend running", "version": "2.0"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/api/opening-question")
async def opening_question(req: ChatRequest):
    if not ANTHROPIC_API_KEY:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not set")
    try:
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        today  = ", ".join(req.words_studied_today[:8]) if req.words_studied_today else "animals"
        level  = LEVEL_STYLE.get(req.bank_level, LEVEL_STYLE["A1"])
        prompt = f"""Student just studied these English words: {today}
Level: {req.bank_level} ({level['style']} style)
Generate ONE warm opening message:
1. Start with Chinese encouragement: "你今天学了不少新单词！我们来聊聊吧～"
2. Ask ONE simple opening question in English fitting {req.bank_level} level
3. Keep it natural and welcoming
Return ONLY the message."""
        resp = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}]
        )
        return {"opening": resp.content[0].text, "topic": today}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not ANTHROPIC_API_KEY:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not set")
    try:
        client   = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        total_q  = 8 if req.question_number >= 6 else 5
        system   = build_system_prompt(req.bank_level, req.words_studied_today, req.words_due_review, req.question_number, total_q)
        messages = req.conversation_history[-10:] + [{"role": "user", "content": req.user_message}]
        resp     = client.messages.create(model="claude-sonnet-4-20250514", max_tokens=400, system=system, messages=messages)
        full     = resp.content[0].text
        lines    = full.split('\n')
        corr, clean = None, []
        for ln in lines:
            if ln.strip().startswith('💡'):
                corr = ln.strip()
            else:
                clean.append(ln)
        return {"reply": '\n'.join(clean).strip(), "full_reply": full, "correction": corr, "question_number": req.question_number}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/assess-pronunciation")
async def assess_pronunciation(audio: UploadFile = File(...), reference_text: str = ""):
    if not AZURE_SPEECH_KEY:
        raise HTTPException(status_code=500, detail="AZURE_SPEECH_KEY not set")
    try:
        audio_bytes = await audio.read()
        region      = AZURE_SPEECH_REGION
        url         = f"https://{region}.stt.speech.microsoft.com/speech/recognition/conversation/cognitiveservices/v1"
        pron_cfg    = json.dumps({"referenceText": reference_text, "gradingSystem": "HundredMark", "granularity": "Word", "enableMiscue": True})
        pron_b64    = base64.b64encode(pron_cfg.encode()).decode()
        headers     = {"Ocp-Apim-Subscription-Key": AZURE_SPEECH_KEY, "Content-Type": "audio/webm;codecs=opus", "Pronunciation-Assessment": pron_b64}
        params      = {"language": "en-US", "format": "detailed"}
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(url, params=params, headers=headers, content=audio_bytes)
        if r.status_code != 200:
            return {"recognized_text": "", "accuracy_score": 0, "stars": 0, "word_scores": [], "success": False, "error": f"Azure {r.status_code}"}
        data  = r.json()
        nbest = data.get("NBest", [{}])[0]
        pron  = nbest.get("PronunciationAssessment", {})
        acc   = round(pron.get("AccuracyScore", 0))
        score = round(pron.get("PronScore", acc))
        stars = 5 if score>=90 else 4 if score>=80 else 3 if score>=70 else 2 if score>=60 else 1
        words = [{"word": w.get("Word",""), "accuracy_score": round(w.get("PronunciationAssessment",{}).get("AccuracyScore",0)), "error_type": w.get("PronunciationAssessment",{}).get("ErrorType","None")} for w in nbest.get("Words",[])]
        return {"recognized_text": data.get("DisplayText",""), "accuracy_score": acc, "fluency_score": round(pron.get("FluencyScore",0)), "pronunciation_score": score, "stars": stars, "word_scores": words, "success": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
