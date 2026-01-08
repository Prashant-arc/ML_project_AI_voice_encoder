import gradio as gr
import speech_recognition as sr
from groq import Groq
import os
import soundfile as sf
import json
import re

# --- CONFIGURATION ---
# 1. SETUP API (Make sure your key is correct!)
import os
GROQ_API_KEY = os.environ.get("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")
client = Groq(api_key=GROQ_API_KEY) 

def convert_to_pcm_wav(input_path):
    """Repairs the audio file to be standard WAV format"""
    output_path = "temp_fixed.wav"
    try:
        data, samplerate = sf.read(input_path)
        sf.write(output_path, data, samplerate, subtype='PCM_16')
        return output_path
    except Exception as e:
        return None

def extract_json(text):
    """Finds the JSON part of the AI's answer if it talks too much"""
    try:
        # Regex to find text between { and }
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        return json.loads(text)
    except:
        return None

def analyze_call(audio_filepath):
    if not audio_filepath:
        return "Please upload a file.", {}

    # 1. REPAIR AUDIO
    fixed_audio = convert_to_pcm_wav(audio_filepath)
    if not fixed_audio:
        return "Error: File format not supported.", {}

    # 2. TRANSCRIBE
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(fixed_audio) as source:
            audio_data = recognizer.record(source)
            transcript = recognizer.recognize_google(audio_data)
    except Exception as e:
        return f"Transcription Failed: {str(e)}", {}

    # 3. AI ANALYSIS (Using the NEW Model)
    try:
        prompt = f"""
        You are a Call Auditor. Analyze this transcript: "{transcript}"
        
        Return a valid JSON object ONLY. No other text.
        Format:
        {{
            "sentiment": "Positive/Neutral/Negative",
            "risk_score": 5,
            "summary": "One sentence summary."
        }}
        """
        
        completion = client.chat.completions.create(
            # UPDATED MODEL NAME BELOW 👇
            model="llama-3.1-8b-instant", 
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        
        raw_response = completion.choices[0].message.content
        
        # Clean the response to ensure valid JSON
        json_data = extract_json(raw_response)
        
        if json_data:
            return transcript, json_data
        else:
            return transcript, {"error": "AI returned text, not JSON", "raw": raw_response}
            
    except Exception as e:
        return transcript, {"error": str(e)}

# --- THE WEBSITE ---
demo = gr.Interface(
    fn=analyze_call,
    inputs=gr.Audio(type="filepath", label="Upload Call Recording"),
    outputs=[
        gr.Textbox(label="Transcript"),
        gr.JSON(label="AI Insights")
    ],
    title="🛡️ Microsoft Call Auditor (Llama 3.1)",
    description="Upload audio. The system auto-repairs the file and uses Llama 3.1 to generate insights."
)

demo.launch(share=True)