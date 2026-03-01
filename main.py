import os
import uuid
import tempfile
import threading
import time
import pickle
import numpy as np

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq

from gtts import gTTS
from playsound import playsound
import sounddevice as sd
import scipy.io.wavfile as wavfile
from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0

# ================= CONFIG =================
GROQ_API_KEY = " api key"
if not GROQ_API_KEY:
    raise ValueError("❌ GROQ_API_KEY not set")

SCIENCE_FOLDER = "science"
HISTORY_FOLDER = "history"
HINDI_FOLDER   = "hindi"

SAMPLE_RATE = 16000
MAX_RECORD_SECONDS = 10
SILENCE_THRESHOLD = 500
SILENCE_DURATION = 0.7

client = Groq(api_key=GROQ_API_KEY)

# ================= MODEL =================
print("🔄 Loading embedding model...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# ================= PDF + INDEX =================
def load_pdf_text(path):
    reader = PdfReader(path)
    return "\n".join([p.extract_text() or "" for p in reader.pages])

def chunk_text(text, chunk_size=400, overlap=50):
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i:i+chunk_size]))
        i += chunk_size - overlap
    return chunks

def embed_texts(texts):
    return embed_model.encode(texts, show_progress_bar=False)

def save_index(path, chunks, embs):
    with open(path, "wb") as f:
        pickle.dump((chunks, embs), f)

def load_index(path):
    with open(path, "rb") as f:
        return pickle.load(f)

# ================= RAG =================
def retrieve(query, chunks, embs, top_k=3):
    q = embed_model.encode([query])[0]
    sims = cosine_similarity([q], embs)[0]
    idx = np.argsort(sims)[::-1][:top_k]
    return [chunks[i] for i in idx]

def generate_answer(question, context, lang):
    prompt = f"""
Answer concisely in language: {lang}

Context:
{context}

Question:
{question}

Give only the answer.
"""
    res = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )
    return res.choices[0].message.content.strip()

# ================= VOICE =================
def play_tts(text, lang):
    try:
        tts = gTTS(text=text, lang=lang)
        path = os.path.join(tempfile.gettempdir(), f"tts_{uuid.uuid4().hex}.mp3")
        tts.save(path)
        threading.Thread(target=playsound, args=(path,), daemon=True).start()
    except:
        pass

def record_with_vad():
    print("\n▶ Press Enter and speak...")
    input()
    frames, start = [], time.time()
    got_speech, silence_start = False, None

    def callback(indata, frames_count, time_info, status):
        nonlocal got_speech, silence_start
        frames.append(indata.copy())
        rms = np.sqrt(np.mean(np.square(indata.astype(np.int64))))
        if rms > SILENCE_THRESHOLD:
            got_speech, silence_start = True, None
        else:
            if got_speech and silence_start is None:
                silence_start = time.time()

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                        dtype="int16", callback=callback):
        while True:
            if time.time() - start > MAX_RECORD_SECONDS:
                break
            if got_speech and silence_start and \
               time.time() - silence_start > SILENCE_DURATION:
                break
            time.sleep(0.05)

    audio = np.concatenate(frames, axis=0)
    path = os.path.join(tempfile.gettempdir(), f"u_{uuid.uuid4().hex}.wav")
    wavfile.write(path, SAMPLE_RATE, audio)
    return path

def transcribe(path):
    with open(path, "rb") as f:
        txt = client.audio.transcriptions.create(
            file=f, model="whisper-large-v3", response_format="text"
        )
    return txt.strip()

# ================= QUIZ =================
def generate_quiz(text):
    text = " ".join(text.split()[:1200])
    prompt = f"""
Generate exactly 5 MCQ questions from the text.
Return ONLY valid Python list. No markdown.

[
 {{
  "q":"Question",
  "options":{{"A":"..","B":"..","C":"..","D":".."}},
  "answer":"A"
 }}
]

Text:
{text}
"""
    res = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )
    try:
        quiz = eval(res.choices[0].message.content.strip())
        return quiz if isinstance(quiz, list) else []
    except:
        print("⚠️ Quiz generation failed")
        return []

def run_quiz(quiz):
    score = 0
    for i, q in enumerate(quiz, 1):
        print(f"\nQ{i}: {q['q']}")
        for k, v in q["options"].items():
            print(f"{k}. {v}")
        ans = input("Your answer: ").strip().upper()
        print("Correct:", q["answer"])
        if ans == q["answer"]:
            score += 1
    print(f"\n🏆 Score: {score}/5")

# ================= MAIN CONTINUOUS LOOP =================
print("\n🎓 Vāani AI – Continuous Learning System\n")

while True:
    print("\nChoose Subject:")
    print("1. Science")
    print("2. History")
    print("3. Hindi")
    print("0. Exit")

    sub = input("Enter option: ").strip()
    if sub == "0":
        print("👋 Exiting Vāani AI")
        break

    SUBJECT_FOLDER = (
        SCIENCE_FOLDER if sub == "1" else
        HISTORY_FOLDER if sub == "2" else
        HINDI_FOLDER
    )

    files = sorted([f for f in os.listdir(SUBJECT_FOLDER) if f.endswith(".pdf")])
    if not files:
        print("❌ No PDFs found")
        continue

    print("\nAvailable Chapters:")
    for i, f in enumerate(files, 1):
        print(f"{i}. {f}")

    ch = int(input("\nSelect chapter number: "))
    PDF_PATH = os.path.join(SUBJECT_FOLDER, files[ch-1])

    INDEX_FILE = PDF_PATH.replace(".pdf", "_index.pkl")

    if os.path.exists(INDEX_FILE):
        print("⚡ Loading existing index...")
        chunks, chunk_embs = load_index(INDEX_FILE)
    else:
        print("🔄 Creating index (first time)...")
        text = load_pdf_text(PDF_PATH)
        chunks = chunk_text(text)
        chunk_embs = embed_texts(chunks)
        save_index(INDEX_FILE, chunks, chunk_embs)

    print(f"✅ Ready with {len(chunks)} chunks")

    while True:
        print("\nChoose Mode:")
        print("1. Question–Answer")
        print("2. Quiz")
        print("0. Back to Subject Menu")

        mode = input("Enter option: ").strip()

        if mode == "0":
            break

        if mode == "2":
            quiz = generate_quiz(" ".join(chunks))
            if quiz:
                run_quiz(quiz)
            continue

        print("\n🎤 Ask questions (say 'back' to return)\n")
        while True:
            wav = record_with_vad()
            query = transcribe(wav)
            print("You:", query)

            if query.lower() in ["back", "exit", "quit"]:
                break

            try:
                lang = detect(query)
            except:
                lang = "en"

            context = "\n\n".join(retrieve(query, chunks, chunk_embs))
            answer = generate_answer(query, context, lang)
            print("AI:", answer)
            play_tts(answer, lang)





 












