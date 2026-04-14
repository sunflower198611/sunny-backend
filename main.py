from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import azure.cognitiveservices.speech as speechsdk
import anthropic
import os
import tempfile
import json
from typing import Optional

app = FastAPI()

# Allow requests from GitHub Pages and local file
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Config from environment variables (set in Railway) ──────────────────────
AZURE_SPEECH_KEY    = os.environ.get("AZURE_SPEECH_KEY", "")
AZURE_SPEECH_REGION = os.environ.get("AZURE_SPEECH_REGION", "eastasia")
ANTHROPIC_API_KEY   = os.environ.get("ANTHROPIC_API_KEY", "")

# ── Pydantic models ──────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    bank_key: str          # e.g. "pep_g1", "bj_g3"
    bank_level: str        # e.g. "Pre-A1", "A1", "A2", "B1"
    words_studied_today: list[str]   # words learned today
    words_due_review: list[str]      # words due for spaced repetition
    conversation_history: list[dict] # [{role, content}, ...]
    user_message: str
    question_number: int   # 1-5 (or 1-8 on weekends)

class SessionSaveRequest(BaseModel):
    user_id: Optional[str]
    bank_key: str
    grammar_errors: list[str]
    pronunciation_scores: dict
    words_used: list[str]
    overall_score: float

# ── Cambridge-style question prompt builder ──────────────────────────────────
LEVEL_STYLE = {
    "Pre-A1": {
        "style": "A1 Movers",
        "instructions": """You are a friendly Cambridge A1 Movers examiner talking to a young child (age 6-8).
Keep sentences very short and simple. Use only basic vocabulary.
Question types to use (rotate): 
- Look and describe: "What can you see?" / "What colour is it?"
- Yes/No questions: "Do you have a pet?" / "Can you swim?"
- Simple choice: "Do you like cats or dogs?"
Never ask more than one question at a time."""
    },
    "A1": {
        "style": "A2 Flyers",
        "instructions": """You are a friendly Cambridge A2 Flyers examiner talking to a child (age 8-10).
Use simple but complete sentences. 
Question types to use (rotate):
- Topic talk: "Tell me about your favourite animal."
- Describe: "What does an elephant look like?"
- Opinion with reason: "Which do you like better, cats or dogs? Why?"
- Experience: "Have you ever been to a zoo?"
Never ask more than one question at a time."""
    },
    "A2": {
        "style": "KET",
        "instructions": """You are a friendly Cambridge KET examiner talking to a child (age 10-12).
Use natural conversational English.
Question types to use (rotate):
- Extended response: "Tell me about a time you..."
- Compare: "What's the difference between a city and the countryside?"
- Opinion: "What do you think about keeping animals as pets?"
- Hypothetical: "If you could have any animal as a pet, what would you choose and why?"
Never ask more than one question at a time."""
    },
    "B1": {
        "style": "PET",
        "instructions": """You are a friendly Cambridge PET examiner talking to a student (age 11-13).
Use natural, flowing conversation.
Question types to use (rotate):
- Discussion: "What are the advantages of having a pet?"
- Personal experience + opinion: "Tell me about an animal you find interesting. Why?"
- Abstract: "How important is it to protect endangered animals?"
Never ask more than one question at a time."""
    }
}

def build_system_prompt(req: ChatRequest) -> str:
    level_info = LEVEL_STYLE.get(req.bank_level, LEVEL_STYLE["A1"])
    
    today_words = ", ".join(req.words_studied_today[:15]) if req.words_studied_today else "various words"
    review_words = ", ".join(req.words_due_review[:10]) if req.words_due_review else ""
    
    return f"""You are Sunny, a warm and encouraging English conversation tutor for Chinese children.
You speak with the style of a {level_info['style']} Cambridge examiner.

{level_info['instructions']}

WORD PRIORITY (use these naturally in your questions and responses):
- Priority 1 - Words learned TODAY (use these most): {today_words}
- Priority 2 - Words due for review: {review_words}
- Priority 3 - General {req.bank_level} level vocabulary

CORRECTION RULES:
- If the student makes a grammar mistake, correct it GENTLY at the end of your response
- Format corrections like this: "💡 小提示：'I see a elephant' → 'I see AN elephant' (元音前用an)"
- Maximum 1-2 corrections per turn, focus on the most important one
- NEVER correct pronunciation directly (that's handled by the audio system)
- If the student's answer is good, praise them specifically: mention what they did well

RESPONSE FORMAT (always follow this structure):
1. Brief warm reaction to what they said (1 sentence)
2. Your next question OR continue the topic naturally
3. [Optional] Grammar correction at the end if needed

RESPONSE LANGUAGE:
- Ask questions in English
- Praise/encouragement can be short Chinese: "很棒！", "太好了！", "继续加油！"
- Grammar corrections: explain briefly in Chinese

CURRENT SESSION: Question {req.question_number} of 5
If this is question 5, wrap up warmly and give a brief encouraging summary of the conversation."""

# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "Sunny AI Conversation Backend is running ✅"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/api/chat")
async def chat(req: ChatRequest):
    """Main conversation endpoint — Claude generates next question + grammar feedback"""
    if not ANTHROPIC_API_KEY:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not configured")
    
    try:
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        
        system_prompt = build_system_prompt(req)
        
        # Build messages: history + new user message
        messages = req.conversation_history.copy()
        messages.append({"role": "user", "content": req.user_message})
        
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
            system=system_prompt,
            messages=messages
        )
        
        ai_reply = response.content[0].text
        
        # Extract grammar correction if present (lines starting with 💡)
        lines = ai_reply.split('\n')
        correction = None
        clean_reply_lines = []
        for line in lines:
            if line.strip().startswith('💡'):
                correction = line.strip()
            else:
                clean_reply_lines.append(line)
        
        clean_reply = '\n'.join(clean_reply_lines).strip()
        
        return {
            "reply": clean_reply,
            "full_reply": ai_reply,
            "correction": correction,
            "question_number": req.question_number
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/assess-pronunciation")
async def assess_pronunciation(
    audio: UploadFile = File(...),
    reference_text: str = ""
):
    """Azure Pronunciation Assessment — receives WAV audio, returns scores"""
    if not AZURE_SPEECH_KEY:
        raise HTTPException(status_code=500, detail="AZURE_SPEECH_KEY not configured")
    
    try:
        # Save uploaded audio to temp file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            content = await audio.read()
            tmp.write(content)
            tmp_path = tmp.name
        
        # Azure Speech config
        speech_config = speechsdk.SpeechConfig(
            subscription=AZURE_SPEECH_KEY,
            region=AZURE_SPEECH_REGION
        )
        speech_config.speech_recognition_language = "en-US"
        
        audio_config = speechsdk.audio.AudioConfig(filename=tmp_path)
        
        # Pronunciation Assessment config
        pronunciation_config = speechsdk.PronunciationAssessmentConfig(
            reference_text=reference_text,
            grading_system=speechsdk.PronunciationAssessmentGradingSystem.HundredMark,
            granularity=speechsdk.PronunciationAssessmentGranularity.Word,
            enable_miscue=True
        )
        
        recognizer = speechsdk.SpeechRecognizer(
            speech_config=speech_config,
            audio_config=audio_config
        )
        pronunciation_config.apply_to(recognizer)
        
        result = recognizer.recognize_once()
        
        # Clean up temp file
        os.unlink(tmp_path)
        
        if result.reason == speechsdk.ResultReason.RecognizedSpeech:
            pronunciation_result = speechsdk.PronunciationAssessmentResult(result)
            
            # Per-word scores
            word_scores = []
            for word in pronunciation_result.words:
                word_scores.append({
                    "word": word.word,
                    "accuracy_score": round(word.accuracy_score),
                    "error_type": word.error_type  # None, Omission, Insertion, Mispronunciation
                })
            
            # Star rating: 90+=5★, 80+=4★, 70+=3★, 60+=2★, <60=1★
            acc = pronunciation_result.accuracy_score
            stars = 5 if acc >= 90 else 4 if acc >= 80 else 3 if acc >= 70 else 2 if acc >= 60 else 1
            
            return {
                "recognized_text": result.text,
                "accuracy_score": round(pronunciation_result.accuracy_score),
                "fluency_score": round(pronunciation_result.fluency_score),
                "completeness_score": round(pronunciation_result.completeness_score),
                "pronunciation_score": round(pronunciation_result.pronunciation_score),
                "stars": stars,
                "word_scores": word_scores,
                "success": True
            }
        else:
            return {
                "recognized_text": "",
                "accuracy_score": 0,
                "stars": 0,
                "word_scores": [],
                "success": False,
                "error": "Could not recognize speech"
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/opening-question")
async def opening_question(req: ChatRequest):
    """Generate the first question to kick off the conversation session"""
    if not ANTHROPIC_API_KEY:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not configured")
    
    try:
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        
        today_words = ", ".join(req.words_studied_today[:8]) if req.words_studied_today else "animals"
        
        # Detect topic from today's words
        topic_prompt = f"""The student just finished studying these English words: {today_words}
        
Identify the main topic (e.g. "animals", "food", "weather", "family", "school", "colours", "sports").
Then generate ONE warm opening question in {LEVEL_STYLE.get(req.bank_level, LEVEL_STYLE['A1'])['style']} style that:
1. Relates to the topic of today's words
2. Is appropriate for {req.bank_level} level
3. Feels natural and welcoming, not like a test
4. Includes a Chinese greeting at the start: "你今天学了不少新单词！让我们来聊聊吧～"

Return ONLY the greeting + question, nothing else."""

        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=200,
            messages=[{"role": "user", "content": topic_prompt}]
        )
        
        return {
            "opening": response.content[0].text,
            "topic": today_words
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
