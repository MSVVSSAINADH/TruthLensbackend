from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer, util
from apscheduler.schedulers.background import BackgroundScheduler
import numpy as np
import feedparser
import urllib.parse
from datetime import datetime
import ssl
import concurrent.futures # 🚀 Enable Parallel Processing
from PIL import Image
import io
import torch
from transformers import CLIPProcessor, CLIPModel
from fastapi import UploadFile, File

# 1. SSL BYPASS (Crucial for scraping)
if hasattr(ssl, '_create_unverified_context'):
    ssl._create_default_https_context = ssl._create_unverified_context

# 2. INITIALIZE APP
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. LOAD AI MODEL
print("🧠 Loading AI Brain...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# 4. GLOBAL MEMORY
live_news_database = []
live_embeddings = None

# 5. EXPANDED SOURCE LIST (India + World)
rss_sources = [
    # --- INDIA ---
    {"name": "NDTV", "url": "https://feeds.feedburner.com/ndtvnews-top-stories"},
    {"name": "Times of India", "url": "https://timesofindia.indiatimes.com/rssfeedstopstories.cms"},
    {"name": "India Today", "url": "https://www.indiatoday.in/rss/home"},
    {"name": "The Hindu", "url": "https://www.thehindu.com/news/national/feeder/default.rss"},
    {"name": "News18", "url": "https://www.news18.com/common-rss/v1/story/rss/root/latest-news.xml"},
    {"name": "Indian Express", "url": "https://indianexpress.com/feed/"},
    {"name": "Zee News", "url": "https://zeenews.india.com/rss/india-national-news.xml"},
    
    # --- WORLD ---
    {"name": "BBC World", "url": "http://feeds.bbci.co.uk/news/world/rss.xml"},
    {"name": "CNN", "url": "http://rss.cnn.com/rss/edition.rss"},
    {"name": "Al Jazeera", "url": "https://www.aljazeera.com/xml/rss/all.xml"},
    {"name": "Reuters", "url": "https://www.reutersagency.com/feed/?best-topics=top-news&post_type=best"},
    {"name": "Sky News", "url": "https://feeds.skynews.com/feeds/rss/world.xml"},
    {"name": "CNBC Global", "url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000319"},
    
    # --- AGGREGATOR ---
    {"name": "Google News", "url": "https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en"}
]

# 6. PARALLEL FETCHER (Speeds up updates by 10x)
def fetch_feed(source):
    try:
        feed = feedparser.parse(source["url"])
        news_items = []
        # Get top 5 stories from each channel to keep memory fresh but manageable
        for entry in feed.entries[:5]:
            news_items.append({
                "source": source["name"],
                "title": entry.title,
                "link": entry.link,
                "time": entry.published if 'published' in entry else str(datetime.now()),
                "summary": entry.summary if 'summary' in entry else "Click to read full coverage."
            })
        return news_items
    except Exception as e:
        print(f"⚠️ Error fetching {source['name']}: {e}")
        return []

def update_memory():
    global live_news_database, live_embeddings
    print(f"\n🔄 Scanning {len(rss_sources)} Major Global Networks...")
    
    temp_news = []
    
    # Run fetches in parallel threads
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        results = executor.map(fetch_feed, rss_sources)
        for result in results:
            temp_news.extend(result)
    
    # Shuffle for variety in the feed
    import random
    random.shuffle(temp_news)

    live_news_database = temp_news
    
    if live_news_database:
        titles = [n['title'] for n in live_news_database]
        live_embeddings = model.encode(titles)
        print(f"✅ AI Brain Updated: Analyzing {len(live_news_database)} verified facts.")

# Start Scheduler (Updates every 2 minutes)
scheduler = BackgroundScheduler()
scheduler.add_job(update_memory, 'interval', minutes=2)
scheduler.start()
update_memory() # Run immediately on startup

# 7. CORE INTELLIGENCE CLASS
class CoreBrain:
    def process(self, text):
        verdict = self.verify(text)
        sentiment = self.get_sentiment(text)
        
        return {
            "claim": text,
            "verdict": verdict["verdict"],
            "confidence_score": verdict["score"],
            "matched_source": verdict["source"],
            "top_sources": verdict["top_sources"],
            "sentiment": sentiment
        }

    def verify(self, text):
        # A. Check Global Memory (The 15+ Channels)
        if live_embeddings is not None and len(live_news_database) > 0:
            user_vec = model.encode(text)
            scores = util.cos_sim(user_vec, live_embeddings)[0]
            
            # Find all matches above threshold to simulate "Cross-Verification"
            matches = []
            for idx, score in enumerate(scores):
                if score > 0.50:
                    matches.append({
                        "source": live_news_database[idx]["source"],
                        "score": float(score) * 100
                    })
            
            matches.sort(key=lambda x: x["score"], reverse=True)

            if matches:
                best_match = live_news_database[int(np.argmax(scores))]
                # Remove duplicates for top sources display
                unique_sources = []
                seen = set()
                for m in matches:
                    if m["source"] not in seen:
                        unique_sources.append({"source": m["source"], "match_percent": int(m["score"])})
                        seen.add(m["source"])
                    if len(unique_sources) >= 5: break
                
                return {
                    "verdict": "Verified by Network",
                    "score": int(matches[0]["score"]),
                    "source": f"{best_match['source']}: {best_match['title']}",
                    "top_sources": unique_sources
                }

        # B. Live Aggregator Search (Fallback to Google News for obscure topics)
        print(f"🕵️ Deep Search for: {text}")
        encoded = urllib.parse.quote(text)
        live_url = f"https://news.google.com/rss/search?q={encoded}&hl=en-IN&gl=IN&ceid=IN:en"
        feed = feedparser.parse(live_url)
        
        if feed.entries:
            top = feed.entries[0]
            sim_score = float(util.cos_sim(model.encode(text), model.encode(top.title))[0])
            
            # Refined Verdict Logic
            if sim_score > 0.60:
                verdict_label = "Media Coverage"
            elif sim_score > 0.35:
                verdict_label = "Related Content"
            else:
                verdict_label = "Unverified"

            if sim_score > 0.35:
                return {
                    "verdict": verdict_label,
                    "score": int(sim_score * 100),
                    "source": f"Web Archive: {top.title}",
                    "top_sources": [{"source": "Google Aggregator", "match_percent": int(sim_score * 100)}]
                }

        return {
            "verdict": "Unverified / Fake",
            "score": 10,
            "source": "No media coverage. If this is a local event, use the Incident Scanner.",
            "top_sources": []
        }

    def get_sentiment(self, text):
        neg = [
            "death", "kill", "crash", "scam", "fraud", "crisis", "fail", "fake", "ban", "loss", "war", "attack", 
            "arrest", "fight", "conflict", "danger", "risk", "warning", "murder", "thief", "steal", "corruption", 
            "protest", "riot", "accident", "emergency", "dead", "injured", "disaster", "collapse", "resign"
        ]
        pos = [
            "win", "success", "growth", "record", "profit", "launch", "safe", "peace", "award", "victory", "gain", 
            "deal", "cure", "heal", "breakthrough", "discovery", "solution", "help", "rescue", "recover", 
            "celebrate", "honor", "achieve", "benefit", "love", "happy"
        ]
        
        t = text.lower()
        # Simple negation check could be added here, but keeping it lightweight for now
        score = sum(1 for w in pos if w in t) - sum(1 for w in neg if w in t)
        return "Positive" if score > 0 else "Negative" if score < 0 else "Neutral"

brain = CoreBrain()
class Request(BaseModel): text: str

# 8. INCIDENT AWARENESS BRAIN
class IncidentBrain:
    def __init__(self):
        print("👁️ Loading Vision Brain (CLIP)...")
        # Initialize lazily or on startup - we do it on startup here
        try:
             self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
             self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        except Exception as e:
             print(f"⚠️ Error loading Vision Model: {e}")
             self.model = None

        self.labels = [
            "A photo of a fire or smoke hazard", 
            "A photo of a car crash or road accident", 
            "A photo of physical violence or fighting", 
            "A photo of a medical emergency or injury", 
            "A photo of a safe, normal scene"
        ]
        self.category_map = {
            0: {"type": "Fire Hazard", "severity": "High", "dept": "Fire Department"},
            1: {"type": "Road Accident", "severity": "High", "dept": "Police & Ambulance"},
            2: {"type": "Violence / Crime", "severity": "Critical", "dept": "Police"},
            3: {"type": "Medical Emergency", "severity": "High", "dept": "Ambulance"},
            4: {"type": "Safe / Normal", "severity": "Low", "dept": "None"}
        }

    def check_for_manipulation(self, image):
        try:
             # Basic Metadata (EXIF) Forensics
             exif = image._getexif()
             if not exif: return None
             
             # Common tags for software: 305 (Software), 316 (HostComputer), 700 (XMP)
             # We iterate all values to be safe
             suspicious_keywords = ["photoshop", "gimp", "adobe", "editor", "canvas", "paint", "edit"]
             
             for tag, value in exif.items():
                 str_val = str(value).lower()
                 if any(k in str_val for k in suspicious_keywords):
                     return f"Digital trace found: {value}"
             return None
        except:
             return None

    def analyze(self, image_bytes):
        if not self.model: return {"error": "Vision Model not loaded"}
        
        try:
            image = Image.open(io.BytesIO(image_bytes))
            
            # 1. Forensic Check
            manipulation_warning = self.check_for_manipulation(image)

            # Preprocess
            inputs = self.processor(text=self.labels, images=image, return_tensors="pt", padding=True)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits_per_image = outputs.logits_per_image
                probs = logits_per_image.softmax(dim=1)
                
            # Get top prediction
            score, idx = probs[0].topk(1)
            idx = idx.item()
            confidence = float(score.item()) * 100
            
            result = self.category_map[idx]
            
            # Add forensic flag to response
            response = {
                "incident_type": result["type"],
                "confidence": int(confidence),
                "severity": result["severity"],
                "suggestions": [f"Suggested Alert: {result['dept']}"] if result["type"] != "Safe / Normal" else ["No emergency detected."],
                "is_safe": result["type"] == "Safe / Normal",
                "manipulation_warning": manipulation_warning 
            }
            
            return response

        except Exception as e:
            return {"error": str(e)}

incident_brain = IncidentBrain()

# --- ENDPOINTS ---

@app.post("/analyze")
def analyze(r: Request):
    return brain.process(r.text)

@app.post("/analyze-incident")
async def analyze_incident(file: UploadFile = File(...)):
    contents = await file.read()
    return incident_brain.analyze(contents)

@app.get("/daily-feed")
def feed():
    return live_news_database[:20]

@app.get("/trends")
def trends():
    if not live_news_database: return {"topics": [], "sentiment_distribution": []}

    sent_counts = {"Positive": 0, "Neutral": 0, "Negative": 0}
    for news in live_news_database:
        s = brain.get_sentiment(news["title"])
        sent_counts[s] += 1
    
    keywords = {
        "Politics": ["govt", "modi", "bjp", "congress", "election", "parliament", "vote", "trump", "biden"],
        "Business": ["stock", "market", "bank", "price", "economy", "trade", "profit", "ipo"],
        "Tech": ["ai", "google", "tech", "cyber", "data", "launch", "digital", "space", "nasa"],
        "Sports": ["cricket", "match", "cup", "game", "sport", "football", "tennis"],
        "Conflict": ["war", "army", "attack", "border", "military", "gaza", "ukraine"]
    }
    
    topic_counts = {k: 0 for k in keywords}
    for news in live_news_database:
        t = news["title"].lower()
        for topic, keys in keywords.items():
            if any(k in t for k in keys): topic_counts[topic] += 1

    return {
        "topics": [{"name": k, "count": v} for k, v in topic_counts.items() if v > 0],
        "sentiment_distribution": [{"name": k, "value": v} for k, v in sent_counts.items() if v > 0]
    }