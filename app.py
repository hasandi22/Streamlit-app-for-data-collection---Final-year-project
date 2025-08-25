import os
import io
import uuid
from datetime import datetime

import streamlit as st
import pandas as pd
from dotenv import load_dotenv

# ElevenLabs
from elevenlabs.client import ElevenLabs

# Hugging Face Hub
from huggingface_hub import HfApi, hf_hub_download, HfFolder

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")
HF_DATASET_REPO = os.getenv("HF_DATASET_REPO")        
HF_DATASET_PATH = os.getenv("HF_DATASET_PATH", "responses.csv")  

# Basic validations
if not ELEVENLABS_API_KEY:
    st.error("Missing ELEVENLABS_API_KEY in .env")
if not HF_TOKEN:
    st.error("Missing HF_TOKEN in .env")
if not HF_DATASET_REPO:
    st.error("Missing HF_DATASET_REPO in .env")

# Init clients
client = ElevenLabs(api_key=ELEVENLABS_API_KEY)
hf_api = HfApi()
HfFolder.save_token(HF_TOKEN)

st.set_page_config(page_title="Empathetic vs. Neutral AI Voice Study", page_icon="🎙", layout="centered")

# ----------------------------------------------------
# Helpers
# ----------------------------------------------------
def play_voice(text: str, voice_name: str):
    """Generate & play audio from ElevenLabs using the updated SDK."""
    try:
        # Fetch all voices
        voices_response = client.voices.get_all()  # returns GetVoicesResponse object

        # voices_response.voices is the actual list of voices
        voice_obj = next((v for v in voices_response.voices if v.name.lower() == voice_name.lower()), None)
        if not voice_obj:
            st.error(f"Voice '{voice_name}' not found.")
            return
        
        # Generate audio
        audio = client.text_to_speech.convert(
            voice_id=voice_obj.voice_id,  # <-- use voice_id property
            model_id="eleven_flash_v2_5",
            text=text,
            output_format="mp3_22050_32"
        )
        st.audio(audio, format="audio/mpeg")
    
    except Exception as e:
        st.error(f"Voice generation failed: {e}")

def load_existing_hf_csv(repo_id: str, path_in_repo: str) -> pd.DataFrame:
    try:
        local_path = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=path_in_repo,
            token=HF_TOKEN
        )
        return pd.read_csv(local_path)
    except Exception:
        return pd.DataFrame()

def upload_csv_to_hf(df: pd.DataFrame, repo_id: str, path_in_repo: str):
    tmp_path = "responses_tmp.csv"
    df.to_csv(tmp_path, index=False)
    hf_api.upload_file(
        path_or_fileobj=tmp_path,
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="dataset",
        token=HF_TOKEN
    )

def init_state():
    defaults = {
        "consented": False,
        "step": "consent",
        "participant_id": str(uuid.uuid4()),
        "start_ts": datetime.utcnow().isoformat(),
        # Demographics
        "age": None,
        "gender": None,
        "gender_other": "",
        "education": None,
        "voice_exp": None,
        "used_assistants": None,
        "tech_comfort": None,
        # GAD-7
        "gad": {f"q{i}": None for i in range(1, 8)},
        "gad_impact": None,
        # PANAS
        "panas": {f"q{i}": None for i in range(1, 11)},
        "single_mood": None,
        # Empathetic
        "emp": {f"q{i}": None for i in range(1, 9)},
        "emp_state_anxiety": None,
        "emp_post": {f"q{i}": None for i in range(1, 8)},
        # Neutral
        "neu": {f"q{i}": None for i in range(1, 9)},
        "neu_state_anxiety": None,
        "neu_post": {f"q{i}": None for i in range(1, 8)},
        # Open-ended
        "open_emp": "",
        "open_neu": "",
        "open_compare": "",
        "open_pref": "",
        "open_empathy": "",
        "open_trust": "",
        "open_triggers": "",
        "open_improve": "",
        "open_more_1": "",
        "open_more_2": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

def section_header(text):
    st.markdown(f"### {text}")

init_state()

# -----------------------------
# CONSENT
# -----------------------------
if st.session_state["step"] == "consent":
    st.title("Empathetic vs. Neutral AI Voice Study")
    st.subheader("Informed Consent")
    st.write("""You are invited to participate in a study on how different AI voices affect emotional well-being. You will listen to two kinds of AI voices (one warm/empathetic and one neutral/robotic) and answer some questions""")
    consent = st.checkbox("I agree to participate.")
    if st.button("Continue"):
        if consent:
            st.session_state["consented"] = True
            st.session_state["step"] = "demographics"
        else:
            st.warning("You must agree to continue.")

# -----------------------------
# DEMOGRAPHICS
# -----------------------------
if st.session_state["step"] == "demographics":
    st.header("Demographic Information")
    st.session_state["age"] = st.number_input("Q1. Enter your age (years)", min_value=18, max_value=120, step=1)
    gender_choice = st.selectbox("Q2. Your gender",
                                 ["Female", "Male", "Non-binary/Other (specify)", "Prefer not to say"])
    st.session_state["gender"] = gender_choice
    if gender_choice == "Non-binary/Other (specify)":
        st.session_state["gender_other"] = st.text_input("Please specify:")
    st.session_state["education"] = st.selectbox(
        "Q3. Select your highest education level",
        ["High school or less", "Some college/Associate’s", "Bachelor’s degree", "Postgraduate degree"]
    )
    st.session_state["voice_exp"] = st.radio("Q4. Do you have any voice technology experience?", ["Yes", "No"])
    st.session_state["used_assistants"] = st.radio("Q5. Have you used voice assistants before?", ["Yes", "No"])
    st.session_state["tech_comfort"] = st.radio(
        "Q6. Comfort with technology", ["Not at all", "Slightly", "Moderately", "Very", "Extremely"])

    if st.button("Continue to Baseline"):
        st.session_state["step"] = "baseline"

# -----------------------------
# Baseline: GAD-7 + PANAS + Mood
# -----------------------------
if st.session_state["step"] == "baseline":
    st.header("Baseline Mental Health and Mood")
    section_header("Anxiety – GAD-7")
    gad_items = [
        "Feeling nervous, anxious, or on edge.",
        "Cannot stop/control worrying.",
        "Worrying too much about different things.",
        "Trouble relaxing.",
        "Being restless",
        "Becoming easily annoyed or irritable.",
        "Feeling afraid as if something awful might happen."
    ]
    gad_scale = [1, 2, 3, 4]
    for i, label in enumerate(gad_items, start=1):
        st.session_state["gad"][f"q{i}"] = st.radio(label, gad_scale, horizontal=True)
    st.session_state["gad_impact"] = st.radio("Impact on life?", ["Not difficult", "Somewhat", "Very", "Extremely"])

    section_header("Current Mood – PANAS (Short Form)")
    panas_items = ["Interested","Distressed","Excited","Upset","Strong","Guilty","Scared","Hostile","Enthusiastic","Proud"]
    five_scale = [1,2,3,4,5]
    for i, label in enumerate(panas_items,start=1):
        st.session_state["panas"][f"q{i}"] = st.radio(label, five_scale, horizontal=True)
    st.session_state["single_mood"] = st.radio("Overall mood (1=very negative, 5=very positive):", [1,2,3,4,5], horizontal=True)

    if st.button("Continue to Empathetic Voice Session"):
        st.session_state["step"] = "session_emp"

# -----------------------------
# Empathetic Voice Session
# -----------------------------
if st.session_state["step"] == "session_emp":
    st.header("Empathetic Voice Session")
    emp_script = st.text_area("Empathetic script:", "You're doing your best. Let's take a slow breath together...")
    if st.button("▶ Play Empathetic Voice"):
        play_voice(emp_script, "Rachel")
    st.write("Rate the voice (1=Strongly disagree, 5=Strongly agree)")
    five_scale = [1, 2, 3, 4, 5] 
    for i in range(1,9):
        st.session_state["emp"][f"q{i}"] = st.radio(f"Q{i}", five_scale, horizontal=True)
    st.session_state["emp_state_anxiety"] = st.radio("During-interaction anxiety", five_scale, horizontal=True)
    if st.button("Continue to Neutral Voice Session"):
        st.session_state["step"] = "session_neu"

# -----------------------------
# Neutral Voice Session
# -----------------------------
if st.session_state["step"] == "session_neu":
    st.header("Neutral / Robotic Voice Session")
    neu_script = st.text_area("Neutral script:", "Please proceed with the task. This is standard informational message.")
    if st.button("▶ Play Neutral Voice"):
        play_voice(neu_script, "Antoni")
    st.write("Rate the voice (1=Strongly disagree, 5=Strongly agree)")
    five_scale = [1, 2, 3, 4, 5] 
    for i in range(1,9):
        st.session_state["neu"][f"q{i}"] = st.radio(f"Q{i}", five_scale, horizontal=True)
    st.session_state["neu_state_anxiety"] = st.radio("During-interaction anxiety", five_scale, horizontal=True)
    if st.button("Continue to Open-Ended Feedback"):
        st.session_state["step"] = "open"

# -----------------------------
# Open-Ended Feedback
# -----------------------------
if st.session_state["step"] == "open":
    st.header("Open-Ended Qualitative Questions")
    st.session_state["open_emp"] = st.text_area("Empathetic Voice Experience:")
    st.session_state["open_neu"] = st.text_area("Neutral Voice Experience:")
    st.session_state["open_compare"] = st.text_area("Comparison of voices:")
    st.session_state["open_pref"] = st.text_area("Voice Preference:")
    st.session_state["open_empathy"] = st.text_area("Perceived Empathy:")
    st.session_state["open_trust"] = st.text_area("Trust & Usefulness:")
    st.session_state["open_triggers"] = st.text_area("Triggers & Discomfort:")
    st.session_state["open_improve"] = st.text_area("Improvement Suggestions:")
    st.session_state["open_more_1"] = st.text_area("Additional Reflections:")
    st.session_state["open_more_2"] = st.text_area("Other Thoughts:")

    if st.button("Review & Submit"):
        st.session_state["step"] = "review"

# -----------------------------
# Review & Submit
# -----------------------------
if st.session_state["step"] == "review":
    st.header("Review & Submit")
    st.write("Click **Submit** to upload your responses to the Hugging Face dataset.")
    if st.button("Submit"):
        record = {
            "participant_id": st.session_state["participant_id"], 
            "start_ts_utc": st.session_state["start_ts"], 
            "submit_ts_utc": datetime.utcnow().isoformat(),
            "age": st.session_state["age"], "gender": st.session_state["gender"], 
            "gender_other": st.session_state.get("gender_other", ""), 
            "education": st.session_state["education"],
            "voice_exp": st.session_state["voice_exp"], "used_assistants": st.session_state["used_assistants"],
            "tech_comfort": st.session_state["tech_comfort"], 
            "single_mood": st.session_state["single_mood"]
        }
        for i in range(1,8): record[f"gad_q{i}"]=st.session_state["gad"][f"q{i}"]
        record["gad_impact"]=st.session_state["gad_impact"]
        for i in range(1,11): record[f"panas_q{i}"]=st.session_state["panas"][f"q{i}"]
        for i in range(1,9): record[f"emp_q{i}"]=st.session_state["emp"][f"q{i}"]
        record["emp_state_anxiety"]=st.session_state["emp_state_anxiety"]
        for i in range(1,8): record[f"emp_post_q{i}"]=st.session_state["emp_post"][f"q{i}"]
        for i in range(1,9): record[f"neu_q{i}"]=st.session_state["neu"][f"q{i}"]
        record["neu_state_anxiety"]=st.session_state["neu_state_anxiety"]
        for i in range(1,8): record[f"neu_post_q{i}"]=st.session_state["neu_post"][f"q{i}"]
        record.update({k: st.session_state[k] for k in ["open_emp","open_neu","open_compare","open_pref",
                                                         "open_empathy","open_trust","open_triggers",
                                                         "open_improve","open_more_1","open_more_2"]})
        try:
            existing_df = load_existing_hf_csv(HF_DATASET_REPO, HF_DATASET_PATH)
            updated_df = pd.concat([existing_df,pd.DataFrame([record])],ignore_index=True)
            upload_csv_to_hf(updated_df, HF_DATASET_REPO, HF_DATASET_PATH)
            st.success("✅ Submitted successfully!")
            st.info(f"Repo: {HF_DATASET_REPO} | File: {HF_DATASET_PATH}")
        except Exception as e:
            st.error(f"Upload failed: {e}")
