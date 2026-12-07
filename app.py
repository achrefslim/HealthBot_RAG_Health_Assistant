"""
app.py - Streamlit chat interface for HealthBot.

Run:  streamlit run app.py

Design concept, "Pulse": a large blue heart with a live heartbeat is the signature of the welcome screen,
with a heartbeat line that draws and erases itself in a loop, like the small logo.
Everything around it stays calm, like a whitewashed wall. Titles: Fraunces (a soft, humane serif);
text: Atkinson Hyperlegible (designed for readability). Red is kept for emergencies only.

Layout: no sidebar. A top bar holds the brand, "How it works", "New chat", "Save" and a red
"Emergency 190" button; the emergency numbers and the explanation open as pop-up windows (st.dialog).
Each kind of answer has its own look: red emergency card, amber "see a doctor soon" banner,
quiet card for refusals, white answer card with its sources.
"""

import html
import urllib.parse
import math
import re
import time
from datetime import datetime

import streamlit as st

st.set_page_config(page_title="HealthBot, your health assistant", page_icon="🩺", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------------- Content ----------------
# Tunisian emergency numbers (checked on official / embassy pages, November 2026)
EMERGENCY_NUMBERS = [
    {"name": "SAMU", "number": "190", "tel": "190", "what": "Medical emergency and ambulance", "main": True},
    {"name": "Civil Protection", "number": "198", "tel": "198", "what": "Fire, accidents and rescue"},
    {"name": "Police", "number": "197", "tel": "197", "what": "Police emergency in towns"},
    {"name": "National Guard", "number": "193", "tel": "193", "what": "Emergency in rural areas"},
    {"name": "Anti-Poison Centre (CAMU)", "number": "71 335 500", "tel": "+21671335500",
     "what": "Poisoning, based in Tunis"},
]

EXAMPLES = [
    ("Prevention", "How can I prevent high blood pressure?"),
    ("Symptoms", "What are the symptoms of type 2 diabetes?"),
    ("Warning signs", "What are the warning signs of a stroke?"),
    ("Cancer", "What are the symptoms of breast cancer?"),
    ("Conditions", "What is chronic kidney disease?"),
    ("Healthy living", "Which foods are good for strong bones?"),
]

TOPICS = ["Heart and blood pressure", "Diabetes", "Cancer", "Infections and vaccines", "Kidneys",
          "Digestive health", "Brain and nerves", "Healthy aging", "Lungs and blood"]

OLLAMA_DOWN_MSG = (
    "**I can't reach the AI model.** Please make sure Ollama is running "
    "(open the Ollama app, or run `ollama serve` in a terminal), then reload this page."
)

# ---------------- Style ----------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:ital,wght@0,400;0,700;1,400&family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&display=swap');
:root {
  --wall: #F5F8FB; --white: #FFFFFF; --ink: #13243A; --ink-2: #44586E; --line: #DCE5EF;
  --bab: #1F5FA8; --bab-deep: #123E73; --bab-wash: #E6EFF9; --sky: #9CC3EC;
  --signal: #D33A3A; --signal-deep: #A6262A; --signal-wash: #FDEDED; --signal-line: #F3C3C3;
  --amber: #8F5300; --amber-wash: #FFF4E1; --amber-line: #F0D3A1;
  --serif: "Fraunces", Georgia, "Times New Roman", serif;
  --text: "Atkinson Hyperlegible", "Segoe UI", system-ui, sans-serif;
}
html { font-size: 17.5px; }
html, body, .stApp, .stMarkdown, button, input, textarea { font-family: var(--text); -webkit-font-smoothing: antialiased; }
.stApp { background: var(--wall); }
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(900px 420px at 85% -80px, rgba(31,95,168,.10), rgba(31,95,168,0) 70%),
    radial-gradient(700px 360px at -10% 110%, rgba(31,95,168,.06), rgba(31,95,168,0) 70%),
    var(--wall); }
header[data-testid="stHeader"] { display: none; }
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] { display: none !important; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 1080px; padding-top: 0 !important; padding-bottom: 8rem; }
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: transparent; }

/* ---- top bar ---- */
.st-key-hb_top { position: relative; z-index: 100; padding: .9rem 0 .8rem; margin-bottom: .6rem;
  background: transparent; border-bottom: 1px solid var(--line); }
.st-key-hb_top [data-testid="stHorizontalBlock"] { align-items: center; gap: .6rem; }
.hb-brand { display: flex; align-items: center; gap: .7rem; }
.hb-brand svg { width: 54px; height: 54px; flex: none; filter: drop-shadow(0 6px 10px rgba(18,62,115,.28)); }
.hb-brand .hb-beat { stroke-dasharray: 60; stroke-dashoffset: 60; animation: hb-logo 2.8s ease-in-out infinite; }
@keyframes hb-logo { 0% { stroke-dashoffset: 60; } 45%, 70% { stroke-dashoffset: 0; } 100% { stroke-dashoffset: -60; } }
.hb-brand .nm { font-family: var(--serif); font-weight: 700; font-size: 1.75rem; color: var(--ink); line-height: 1; letter-spacing: -.015em; }
.hb-brand .nm em { font-style: italic; font-weight: 600; color: var(--bab); }
.hb-brand .tg { font-size: .88rem; color: var(--ink-2); margin-top: .3rem; letter-spacing: .06em; text-transform: uppercase; }
.st-key-hb_top .stButton > button, .st-key-hb_top [data-testid="stDownloadButton"] > button {
  width: 100%; border-radius: 999px; min-height: 2.6rem; border: 1px solid var(--line); background: var(--white);
  color: var(--ink); font-weight: 700; white-space: nowrap; }
.st-key-hb_top .stButton > button:hover, .st-key-hb_top [data-testid="stDownloadButton"] > button:hover {
  border-color: var(--bab); color: var(--bab); }
.st-key-hb_top .stButton, .st-key-hb_top [data-testid="stDownloadButton"] { width: 100%; }
.st-key-btn_sos button { background: var(--signal) !important; border-color: var(--signal) !important; color: #fff !important;
  box-shadow: 0 6px 18px -8px rgba(211,58,58,.8); }
.st-key-btn_sos button:hover { background: var(--signal-deep) !important; color: #fff !important; }
.st-key-btn_sos button p::before { content: ""; display: inline-block; width: .55rem; height: .55rem; border-radius: 50%;
  background: #fff; margin-right: .5rem; vertical-align: .08rem; animation: hb-blink 1.6s ease-in-out infinite; }
@keyframes hb-blink { 50% { opacity: .25; } }

/* ---- welcome: text + the heart illustration ---- */
.hb-hero { display: flex; align-items: center; gap: 3rem; padding: 2.2rem 0 1.4rem; flex-wrap: wrap; }
.hb-hero .copy { flex: 1 1 420px; }
.hb-hero h1 { font-family: var(--serif); font-weight: 600; color: var(--ink); font-size: clamp(2.3rem, 4.2vw, 3.3rem);
  line-height: 1.05; letter-spacing: -.02em; margin: 0 0 1.1rem; padding: 0; }
.hb-hero h1 em { font-style: italic; color: var(--bab); font-weight: 500; }
.hb-hero .lede { font-size: 1.2rem; line-height: 1.65; color: var(--ink-2); max-width: 32em; margin: 0 0 1.6rem; }
.hb-trust { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; max-width: 34rem; }
.hb-trust div { border-top: 2px solid var(--bab); padding-top: .55rem; }
.hb-trust b { display: block; font-family: var(--serif); font-size: 1.15rem; color: var(--ink); font-weight: 600; }
.hb-trust span { font-size: 1rem; color: var(--ink-2); line-height: 1.4; }
.hb-art { position: relative; flex: 0 1 400px; height: 400px; margin: 0 auto; }
.hb-art .halo { position: absolute; inset: 30px; border-radius: 50%;
  background: radial-gradient(circle at 50% 45%, #DCEAF8 0%, #E9F1FA 55%, rgba(233,241,250,0) 72%); }
.hb-art .ring { position: absolute; left: 50%; top: 50%; width: 250px; height: 250px; margin: -125px 0 0 -125px;
  border-radius: 50%; border: 2px solid rgba(31,95,168,.25); animation: hb-ring 2.8s ease-out infinite; }
.hb-art .ring.r2 { animation-delay: 1.4s; }
@keyframes hb-ring { from { transform: scale(.75); opacity: .9; } to { transform: scale(1.45); opacity: 0; } }
.hb-art svg.heart { position: absolute; left: 50%; top: 50%; width: 280px; margin: -132px 0 0 -140px;
  filter: drop-shadow(0 22px 28px rgba(18,62,115,.30)); animation: hb-beatbox 2.8s ease-in-out infinite; }
@keyframes hb-beatbox { 0%, 100% { transform: scale(1); } 8% { transform: scale(1.045); } 16% { transform: scale(1); } 24% { transform: scale(1.03); } 32% { transform: scale(1); } }
.hb-art .trace { fill: none; stroke: #fff; stroke-width: 4; stroke-linejoin: round; stroke-linecap: round;
  stroke-dasharray: 1 1; stroke-dashoffset: 1; animation: hb-loop 2.8s ease-in-out infinite; }
@keyframes hb-loop { 0% { stroke-dashoffset: 1; } 45%, 70% { stroke-dashoffset: 0; } 100% { stroke-dashoffset: -1; } }
@keyframes hb-draw { to { stroke-dashoffset: 0; } }
@keyframes hb-run { from { stroke-dashoffset: 1; } to { stroke-dashoffset: 0; } }
@keyframes hb-show { to { opacity: 1; } }

.hb-try { font-family: var(--serif); font-weight: 600; font-size: 1.45rem; color: var(--ink); margin: 1.6rem 0 .9rem; }
/* example questions as cards */
[data-testid="stElementContainer"]:has(> .stButton) { width: 100% !important; }
.hb-ex .stButton, [class*="st-key-ex"] .stButton, [class*="st-key-ex"] { width: 100% !important; }
[class*="st-key-ex"] button { width: 100%; min-height: 6.4rem; align-items: flex-start; justify-content: flex-start; text-align: left;
  background: var(--white); border: 1px solid var(--line); border-radius: 18px; padding: 1rem 1.15rem;
  box-shadow: 0 1px 0 rgba(19,36,58,.04); transition: border-color .15s, box-shadow .2s, transform .2s; }
[class*="st-key-ex"] button > div { justify-content: flex-start; width: 100%; }
[class*="st-key-ex"] button p { text-align: left; white-space: normal; font-size: 1.08rem; line-height: 1.4; color: var(--ink); }
[class*="st-key-ex"] button p strong { display: block; font-weight: 700; font-size: .82rem; color: var(--bab);
  letter-spacing: .02em; margin-bottom: .35rem; }
[class*="st-key-ex"] button:hover { border-color: var(--bab); transform: translateY(-2px);
  box-shadow: 0 14px 26px -18px rgba(18,62,115,.55); }
.hb-topics { display: flex; flex-wrap: wrap; align-items: center; gap: .45rem; margin: 1.6rem 0 .5rem; color: var(--ink-2); font-size: .98rem; }
.hb-topics span.t { background: var(--bab-wash); color: var(--bab-deep); border-radius: 999px; padding: .3rem .85rem; font-size: .98rem; }
.hb-fine { color: var(--ink-2); font-size: .98rem; margin-top: 1.4rem; }

/* ---- conversation (centred column) ---- */
[data-testid="stChatMessage"] { max-width: 780px; margin: 0 auto .9rem; background: transparent; padding: 0; gap: .8rem; }
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { font-size: 1.13rem; line-height: 1.72; color: var(--ink); }
[data-testid="stChatMessage"] li { margin-bottom: .2rem; }
.hb-user { display: none; }
[data-testid="stElementContainer"]:has(.hb-user) { display: none; }
[data-testid="stChatMessage"]:has(.hb-user) { flex-direction: row-reverse; justify-content: flex-start; }
[data-testid="stChatMessage"]:has(.hb-user) [data-testid="stChatMessageContent"] {
  flex-grow: 0; width: auto; max-width: 75%; margin-left: auto !important; margin-right: 0 !important;
  background: var(--bab); border-radius: 22px 22px 6px 22px; padding: .7rem 1.2rem; }
[data-testid="stChatMessage"]:has(.hb-user) [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
[data-testid="stChatMessage"]:has(.hb-user) [data-testid="stElementContainer"] { width: auto !important; }
[data-testid="stChatMessage"]:has(.hb-user) p { color: #fff; margin: 0; }
[data-testid="stChatMessage"]:has(.hb-user) [data-testid^="stChatMessageAvatar"] { display: none; }
[data-testid="stChatMessage"]:not(:has(.hb-user)) [data-testid="stChatMessageContent"] {
  background: var(--white); border: 1px solid var(--line); border-radius: 6px 22px 22px 22px;
  padding: 1.1rem 1.4rem 1.15rem; box-shadow: 0 18px 40px -30px rgba(18,62,115,.45); }
[data-testid="stChatMessage"]:not(:has(.hb-user)) [data-testid^="stChatMessageAvatar"] {
  background: var(--bab-wash); border: 1px solid #CFE0F3; }
[data-testid="stChatInput"] { max-width: 780px; margin: 0 auto; border-radius: 999px !important;
  border: 1px solid var(--line) !important; background: var(--white) !important;
  box-shadow: 0 18px 40px -22px rgba(18,62,115,.45); }
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] [data-baseweb="textarea"], [data-testid="stChatInput"] textarea {
  background: var(--white) !important; border: none !important; }
[data-testid="stChatInput"] { overflow: hidden; }
[data-testid="stChatInput"] textarea { font-size: 1.08rem; padding-left: .6rem; color: var(--ink); }
[data-testid="stChatInputSubmitButton"] { background: var(--bab) !important; border-radius: 50% !important; }
[data-testid="stChatInputSubmitButton"] svg { fill: #fff !important; color: #fff !important; }
.hb-meta { color: var(--ink-2); font-size: .95rem; margin-top: .7rem; }

/* emergency card: the one place where red takes over */
.hb-emergency { background: var(--signal-wash); border: 2px solid var(--signal-line); border-radius: 16px; padding: 1.1rem 1.25rem; }
.hb-emergency h3 { font-family: var(--serif); color: var(--signal-deep); font-size: 1.45rem; font-weight: 700; margin: 0 0 .5rem; padding: 0; }
.hb-emergency p { color: #5A1712 !important; margin: .4rem 0; font-size: 1.1rem; }
.hb-call { display: flex; flex-wrap: wrap; gap: .6rem; margin-top: .9rem; }
.hb-call a { text-decoration: none !important; font-weight: 700; border-radius: 999px; padding: .6rem 1.1rem; font-size: 1.05rem; }
.hb-call a.main { background: var(--signal); color: #fff !important; box-shadow: 0 8px 18px -8px rgba(211,58,58,.8); }
.hb-call a.alt { background: #fff; color: var(--signal-deep) !important; border: 1px solid var(--signal-line); }

/* see a doctor soon */
.hb-urgent { display: flex; gap: .7rem; align-items: flex-start; background: var(--amber-wash); color: var(--amber);
  border: 1px solid var(--amber-line); border-radius: 12px; padding: .75rem .95rem; margin-bottom: .9rem; font-size: 1.06rem; }
.hb-urgent b { color: #6A3D00; }

/* refusal / no information */
.hb-note { color: var(--ink-2); font-size: 1.08rem; display: flex; gap: .6rem; }
.hb-note p { margin: 0; color: var(--ink-2) !important; }

/* sources */
[data-testid="stChatMessage"] [data-testid="stExpander"] details { border: none; border-top: 1px solid var(--line); border-radius: 0; margin-top: .9rem; }
[data-testid="stChatMessage"] [data-testid="stExpander"] summary { padding-left: 0; }
[data-testid="stChatMessage"] [data-testid="stExpander"] summary p { font-size: .98rem; color: var(--bab); font-weight: 700; }
.hb-src { padding: .55rem 0; border-bottom: 1px solid #EEF3F8; }
.hb-src .t { font-weight: 700; color: var(--ink); font-size: 1.02rem; }
.hb-src .org { color: var(--bab); font-weight: 400; margin-left: .45rem; font-size: .92rem; }
.hb-src .q { color: var(--ink-2); font-size: .96rem; }
.hb-src a { font-size: .93rem; color: var(--bab) !important; }
.hb-src .links { display: flex; flex-wrap: wrap; align-items: baseline; gap: .3rem 1.2rem; margin-top: .2rem; }
.hb-src .why { font-size: .85rem; color: var(--ink-2); margin-left: .4rem; }

/* ---- pop-up windows ---- */
div[role="dialog"] { border-radius: 22px !important; }
div[role="dialog"] h2 { font-family: var(--serif) !important; font-weight: 600 !important; color: var(--ink); }
.hb-sos-main { display: flex; align-items: center; justify-content: space-between; gap: 1rem; text-decoration: none !important;
  background: var(--signal); color: #fff !important; border-radius: 18px; padding: 1.1rem 1.3rem; margin-bottom: 1rem;
  box-shadow: 0 14px 30px -16px rgba(211,58,58,.9); }
.hb-sos-main .n { font-size: 1.15rem; font-weight: 700; }
.hb-sos-main .w { font-size: .95rem; opacity: .9; }
.hb-sos-main .d { font-family: var(--serif); font-weight: 700; font-size: 3rem; line-height: 1; }
.hb-sos-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .7rem; }
.hb-sos-grid a { display: block; text-decoration: none !important; border: 1px solid var(--line); border-radius: 14px;
  padding: .75rem .9rem; background: #fff; }
.hb-sos-grid a:hover { border-color: var(--signal-line); background: var(--signal-wash); }
.hb-sos-grid .d { font-family: var(--serif); font-weight: 700; font-size: 1.5rem; color: var(--signal-deep); }
.hb-sos-grid .n { font-weight: 700; color: var(--ink); }
.hb-sos-grid .w { font-size: .95rem; color: var(--ink-2); }
.hb-sos-note { margin-top: 1rem; color: var(--ink-2); font-size: 1rem; }
.hb-sos-note .pc { display: none; }
.hb-steps { counter-reset: s; display: grid; gap: .9rem; margin: .3rem 0 1rem; }
.hb-steps div { display: grid; grid-template-columns: 2.2rem 1fr; gap: .8rem; align-items: start; }
.hb-steps div::before { counter-increment: s; content: counter(s); width: 2.2rem; height: 2.2rem; border-radius: 50%;
  background: var(--bab-wash); color: var(--bab-deep); font-family: var(--serif); font-weight: 700; display: grid; place-items: center; }
.hb-steps b { color: var(--ink); font-size: 1.05rem; }
.hb-steps span { display: block; color: var(--ink-2); font-size: .98rem; line-height: 1.5; }
.hb-disclaimer { background: var(--bab-wash); color: var(--bab-deep); border-radius: 14px; padding: .8rem 1rem; font-size: .95rem; line-height: 1.5; }

/* On a computer (mouse, no phone app) a tel: link only opens Windows' "choose an app" box,
   so numbers are shown, not clickable. On a phone (touch screen) tapping them calls. */
/* ---- test results: rings on the welcome screen + bars in the pop-up ---- */
@property --v { syntax: "<integer>"; initial-value: 0; inherits: false; }
@property --wv { syntax: "<percentage>"; initial-value: 0%; inherits: false; }
.hb-proof { margin: 2.4rem 0 .6rem; padding: 1.6rem 1.6rem 1.2rem; background: var(--white); border: 1px solid var(--line);
  border-radius: 24px; box-shadow: 0 20px 40px -32px rgba(18,62,115,.45); }
.hb-proof .hd { display: flex; align-items: baseline; justify-content: space-between; flex-wrap: wrap; gap: .4rem 1rem; }
.hb-proof .hd .hb-try { margin: 0; }
.hb-proof .hd p { margin: 0; color: var(--ink-2); font-size: 1rem; }
.hb-proof .rings { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1rem; margin-top: 1.2rem; }
.hb-ring { position: relative; text-align: center; }
.hb-ring svg { width: 128px; height: 128px; display: block; margin: 0 auto .5rem; transform: rotate(-90deg); }
.hb-ring circle { fill: none; stroke-width: 9; stroke-linecap: round; }
.hb-ring .trk { stroke: var(--bab-wash); }
.hb-ring .val { stroke: var(--bab); stroke-dasharray: 100; stroke-dashoffset: 100;
  animation: hb-fill 1.6s cubic-bezier(.3,.7,.2,1) var(--d) forwards; }
@keyframes hb-fill { to { stroke-dashoffset: var(--off); } }
.hb-ring .num { position: absolute; left: 0; right: 0; top: 52px; font-family: var(--serif); font-weight: 700;
  font-size: 1.55rem; line-height: 1; color: var(--ink); counter-reset: v var(--v);
  animation: hb-count 1.6s cubic-bezier(.3,.7,.2,1) var(--d) forwards; }
.hb-ring .num::after { content: counter(v) "%"; }
@keyframes hb-count { to { --v: var(--to); } }
/* fill the rings while they scroll into view (Chrome/Edge); other browsers keep the timed animation */
@supports (animation-timeline: view()) {
  .hb-ring .val, .hb-ring .num { animation-delay: 0s; animation-duration: auto; animation-fill-mode: both;
    animation-timeline: view(); animation-range: entry 40% cover 50%; }
}
.hb-ring b { display: block; font-size: 1.02rem; color: var(--ink); }
.hb-ring span { display: block; font-size: .92rem; color: var(--ink-2); }
.st-key-btn_results, .st-key-btn_results .stButton { display: flex; justify-content: center; }
.st-key-btn_results { margin-top: -.2rem; }
.st-key-btn_results button { width: auto !important; min-width: 14rem; border-radius: 999px; border: 1px solid var(--bab); background: var(--white); color: var(--bab);
  font-weight: 700; padding: .45rem 1.3rem; }
.st-key-btn_results button:hover { background: var(--bab); color: #fff; border-color: var(--bab); }
.hb-res .intro { color: var(--ink-2); font-size: 1rem; line-height: 1.55; margin: 0 0 .9rem; }
.hb-res .key { display: flex; gap: 1.2rem; margin-bottom: .6rem; font-size: .95rem; color: var(--ink); }
.hb-res .key i { display: inline-block; width: .9rem; height: .9rem; border-radius: 4px; margin-right: .4rem; vertical-align: -.1rem; }
.hb-res .key i.t, .hb-res .bar.t i { background: #1F5FA8; }
.hb-res .key i.h, .hb-res .bar.h i { background: #2E9BD6; }
.hb-res .row { display: grid; grid-template-columns: 15rem 1fr; gap: 1rem; align-items: center; padding: .6rem 0;
  border-top: 1px solid var(--line); }
.hb-res .lab b { display: block; color: var(--ink); font-size: 1rem; }
.hb-res .lab span { display: block; color: var(--ink-2); font-size: .85rem; line-height: 1.35; }
.hb-res .bars { display: grid; gap: 5px; }
.hb-res .bar { display: grid; grid-template-columns: 1fr 3.2rem 3.4rem; align-items: center; gap: .5rem; height: 1.1rem; }
.hb-res .bar .tr { height: 100%; }
.hb-res .bar i { display: block; height: 100%; width: 0; border-radius: 0 6px 6px 0;
  animation: hb-grow 1.3s cubic-bezier(.3,.7,.2,1) calc(.2s + var(--i) * .12s) forwards; }
@keyframes hb-grow { to { width: var(--w); } }
.hb-res .bar em { font-style: normal; font-weight: 700; color: var(--ink); font-size: .95rem; }
.hb-res .bar small { color: var(--ink-2); font-size: .82rem; }
.hb-res .zeros { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .7rem; margin: 1rem 0 .8rem; }
.hb-res .zeros div { background: var(--bab-wash); border-radius: 14px; padding: .7rem .9rem; }
.hb-res .zeros b { display: block; font-family: var(--serif); font-size: 1.7rem; color: var(--bab-deep); line-height: 1.1; }
.hb-res .zeros span { color: var(--bab-deep); font-size: .92rem; }
.hb-res .limits { color: var(--ink-2); font-size: .92rem; line-height: 1.5; margin: 0; }

@media (hover: hover) and (pointer: fine) {
  a[href^="tel:"] { pointer-events: none; cursor: default; }
  .hb-sos-grid a:hover { border-color: var(--line); background: #fff; }
  .hb-sos-note .phone { display: none; } .hb-sos-note .pc { display: inline; }
  .hb-call a { box-shadow: none !important; }
}
@media (max-width: 760px) {
  .hb-hero { gap: 1.6rem; padding-top: 1.2rem; }
  .hb-art { flex-basis: 100%; height: 360px; transform: scale(.9); }
  .hb-trust { grid-template-columns: 1fr; gap: .6rem; }
  .st-key-hb_top [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
  .st-key-hb_top [data-testid="stColumn"] { width: auto !important; flex: 1 1 auto !important; min-width: 0 !important; }
  .st-key-hb_top [data-testid="stColumn"]:first-child { flex-basis: 100% !important; }
  .hb-brand .tg { display: none; }
  [data-testid="stChatMessage"]:has(.hb-user) [data-testid="stChatMessageContent"] { max-width: 90%; }
  .hb-sos-grid { grid-template-columns: 1fr; }
  .hb-proof .rings { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .hb-res .row { grid-template-columns: 1fr; }
  .hb-res .zeros { grid-template-columns: 1fr; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------- Drawings ----------------
def ecg_path(x0=40, x1=320, base=300, beats=2):
    """A heartbeat trace across the heart: flat line, P wave, QRS spike, T wave."""
    step, d = (x1 - x0) / beats, [f"M{x0} {base}"]
    for i in range(beats):
        x = x0 + i * step
        d += [f"L{x + step * .30:.0f} {base}", f"Q{x + step * .36:.0f} {base - 9} {x + step * .42:.0f} {base}",
              f"L{x + step * .48:.0f} {base}", f"L{x + step * .51:.0f} {base + 8}", f"L{x + step * .56:.0f} {base - 52}",
              f"L{x + step * .61:.0f} {base + 22}", f"L{x + step * .65:.0f} {base}", f"L{x + step * .74:.0f} {base}",
              f"Q{x + step * .83:.0f} {base - 18} {x + step * .92:.0f} {base}"]
    d.append(f"L{x1} {base}")
    return " ".join(d)


HEART = "M125 228 C52 178 14 136 14 90 A55 55 0 0 1 125 62 A55 55 0 0 1 236 90 C236 136 198 178 125 228 Z"


def heart_art():
    """Welcome illustration: a beating blue heart whose heartbeat line draws and erases itself in a loop (like the logo)."""
    path = ecg_path(x0=30, x1=220, base=128, beats=2)
    heart = (
        '<svg class="heart" viewBox="0 0 250 240" role="img" aria-label="A blue heart with a heartbeat line">'
        '<defs><linearGradient id="hg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#3A86D6"/><stop offset=".55" stop-color="#1F5FA8"/><stop offset="1" stop-color="#123E73"/>'
        '</linearGradient><clipPath id="hc"><path d="' + HEART + '"/></clipPath></defs>'
        '<path d="' + HEART + '" fill="url(#hg)"/>'
        '<ellipse cx="78" cy="78" rx="34" ry="20" fill="#fff" opacity=".16" transform="rotate(-30 78 78)"/>'
        '<g clip-path="url(#hc)"><path class="trace" pathLength="1" d="' + path + '"/>'
        '</g></svg>')
    return (
        '<div class="hb-art" aria-hidden="false"><div class="halo"></div><div class="ring"></div><div class="ring r2"></div>'
        + heart +
        '</div>')


LOGO_SVG = (
    '<svg viewBox="0 0 48 48" aria-hidden="true">'
    '<defs><linearGradient id="hbg" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#3A86D6"/><stop offset="1" stop-color="#123E73"/></linearGradient></defs>'
    '<rect x="3" y="3" width="42" height="42" rx="13" fill="url(#hbg)"/>'
    '<path d="M24 37s-11-6.4-11-14A6 6 0 0 1 24 19.6a6 6 0 0 1 11 3.4C35 30.6 24 37 24 37Z" fill="#fff"/>'
    '<path class="hb-beat" d="M14.5 27.5h5l2-4 2.8 7 2.2-4.8 1.3 1.8h5.7" fill="none" stroke="#D33A3A" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"/>'
    '</svg>')


# ---------------- Helpers ----------------
def md_to_html(text):
    """Tiny Markdown -> HTML for our fixed messages: **bold**, *italic*, `code`, paragraphs."""
    t = html.escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    return "".join(f"<p>{p.strip()}</p>" for p in t.split("\n\n") if p.strip())


def emergency_card(text):
    body = text.replace("⚠️ **This may be a medical emergency.**", "").strip()
    calls = ['<a class="main" href="tel:190">Call SAMU 190</a>',
             '<a class="alt" href="tel:198">Civil Protection 198</a>']
    if "Anti-Poison" in text:
        calls.append('<a class="alt" href="tel:+21671335500">Anti-Poison 71 335 500</a>')
    return (f'<div class="hb-emergency"><h3>This may be a medical emergency</h3>{md_to_html(body)}'
            f'<div class="hb-call">{"".join(calls)}</div></div>')


def urgent_banner():
    return ('<div class="hb-urgent"><span>⚠️</span><div><b>This is not an emergency</b>, but please '
            '<b>see a doctor in the next few days</b>.</div></div>')


def note_card(text):
    icon = "💬" if "health assistant" in text else "📭"
    return f'<div class="hb-note"><span>{icon}</span><div>{md_to_html(text)}</div></div>'


def fix_bullets(text):
    """Turn the source's inline bullets ("a • b • c") into real Markdown list lines."""
    text = re.sub(r"(?m)^([ \t]*)•[ \t]*", r"\1- ", text)   # "• a" at the start of a line -> "- a"
    return re.sub(r"[ \t]+•[ \t]+", "\n- ", text)          # " • " in the middle of a line -> new line "- "


def stream_fixed(parts):
    """fix_bullets while streaming: the end of the text (spaces, •) is held back
    until we know whether it is the start of a bullet."""
    raw, sent = "", ""
    for part in parts:
        raw += part
        fixed = fix_bullets(raw.rstrip(" \t\n•"))
        if len(fixed) > len(sent):
            yield fixed[len(sent):]
            sent = fixed
    rest = fix_bullets(raw)[len(sent):]
    if rest:
        yield rest


def skip_prefix(parts, prefix):
    """Drop the urgent line that rag.py puts at the start of the stream (the app shows its own banner)."""
    buf, done = "", False
    for part in parts:
        if done:
            yield part
            continue
        buf += part
        if len(buf) >= len(prefix) or not prefix.startswith(buf):
            done = True
            rest = buf[len(prefix):] if buf.startswith(prefix) else buf
            if rest:
                yield rest
    if not done and buf and buf != prefix:
        yield buf


# NIHSeniorHealth.gov was closed by the NIH on 1 August 2017 (after MedQuAD was collected),
# so its pages are opened from the Internet Archive instead (the exact page the answer comes from).
CLOSED_SITES = ("nihseniorhealth.gov",)


def source_links(s):
    """Link(s) for one source: the original page (or its archived copy if the site was closed),
    plus a search on MedlinePlus for the most recent information on the same topic."""
    url = (s.get("url") or "").strip()
    topic = s.get("topic") or ""
    links = []
    if url:
        if any(site in url for site in CLOSED_SITES):
            arch = "https://web.archive.org/web/2017/" + url
            links.append(f'<a href="{html.escape(arch)}" target="_blank">Open the archived page ↗</a>'
                         '<span class="why">(this NIH site closed in 2017)</span>')
        else:
            links.append(f'<a href="{html.escape(url)}" target="_blank">Open the original page ↗</a>')
    if topic:
        q = urllib.parse.quote_plus(topic)
        ml = ("https://vsearch.nlm.nih.gov/vivisimo/cgi-bin/query-meta?v%3Aproject=medlineplus"
              f"&v%3Asources=medlineplus-bundle&query={q}")
        links.append(f'<a href="{html.escape(ml)}" target="_blank">Latest on MedlinePlus ↗</a>')
    return f'<div class="links">{"".join(links)}</div>' if links else ""


def show_sources(sources):
    if not sources:
        return
    label = "1 source" if len(sources) == 1 else f"{len(sources)} sources"
    with st.expander(f"Where this comes from: {label}"):
        for s in sources:
            link = source_links(s)
            badge = f'<span class="org">{html.escape(s["source"])}</span>' if s.get("source") else ""
            q = f'<div class="q">{html.escape(s["question"])}</div>' if s.get("question") else ""
            st.markdown(f'<div class="hb-src"><div class="t">{html.escape(s.get("topic") or "Health topic")}'
                        f'{badge}</div>{q}{link}</div>', unsafe_allow_html=True)


def show_meta(kind, seconds, sources):
    if kind not in ("rag", "urgent") or not seconds:
        return
    n = len(sources or [])
    src = f", from {n} trusted source{'s' if n > 1 else ''}" if n else ""
    st.markdown(f'<div class="hb-meta">Answered in {seconds:.1f} s{src}</div>', unsafe_allow_html=True)


DEBUG = st.query_params.get("debug") == "1"      # open http://localhost:8501/?debug=1 to see the pipeline


def show_debug(info):
    """Developer view: what the pipeline decided (type, rewritten query, chunks found...)."""
    if not DEBUG or not info:
        return
    with st.expander("🔧 Debug"):
        st.json(info)


def debug_info(result):
    keys = ["type", "emergency_by", "urgent_by", "health_check", "follow_up", "search_query", "focused",
            "diagnosis_request", "named_disease", "expanded_conditions", "diagnosis_guard"]
    info = {k: result.get(k) for k in keys if result.get(k) not in (None, "", [], False)}
    info["chunks"] = [f"{d:.3f} | {m.get('focus')} | {m.get('question')} | {t[t.find('Answer:'):][:90]}"
                      for t, m, d in result.get("retrieved") or []]
    return info


def render_assistant(msg):
    """Draw a saved bot message according to its kind."""
    kind, text = msg.get("type") or "rag", msg["content"]
    if kind == "emergency":
        st.markdown(emergency_card(text), unsafe_allow_html=True)
    elif kind in ("off_topic", "no_info", "error"):
        st.markdown(note_card(text), unsafe_allow_html=True)
    else:
        if kind == "urgent":
            st.markdown(urgent_banner(), unsafe_allow_html=True)
        st.markdown(text)
    show_sources(msg.get("sources"))
    show_meta(kind, msg.get("seconds"), msg.get("sources"))
    show_debug(msg.get("debug"))


def conversation_text():
    lines = [f"HealthBot conversation - {datetime.now():%Y-%m-%d %H:%M}", ""]
    for m in st.session_state.get("messages", []):
        who = "You" if m["role"] == "user" else "HealthBot"
        prefix = "[See a doctor in the next few days] " if m.get("type") == "urgent" else ""
        lines.append(f"{who}: {prefix}{m['content'].replace('**', '')}")
        for s in m.get("sources") or []:
            lines.append(f"   source: {s.get('topic')} ({s.get('source')}) {s.get('url') or ''}")
        lines.append("")
    lines.append("General information only, it does not replace a doctor. Emergency in Tunisia: SAMU 190.")
    return "\n".join(lines)


if "messages" not in st.session_state:
    st.session_state.messages = []

_dialog = getattr(st, "dialog", None) or getattr(st, "experimental_dialog")


@_dialog("Emergency numbers in Tunisia")
def emergency_dialog():
    main, others = EMERGENCY_NUMBERS[0], EMERGENCY_NUMBERS[1:]
    st.markdown(
        f'<div class="hb-sos"><a class="hb-sos-main" href="tel:{main["tel"]}"><div><div class="n">{main["name"]}</div>'
        f'<div class="w">{main["what"]}</div></div><div class="d">{main["number"]}</div></a>'
        '<div class="hb-sos-grid">' + "".join(
            f'<a href="tel:{n["tel"]}"><div class="d">{n["number"]}</div><div class="n">{n["name"]}</div>'
            f'<div class="w">{n["what"]}</div></a>' for n in others) + '</div>'
        '<div class="hb-sos-note">If someone is unconscious, not breathing, or has signs of a stroke '
        '(face drooping, cannot speak, one side weak), call <b>190</b> now. <span class="phone">Tap a number to call it.</span><span class="pc">This computer cannot make calls: dial the number from your phone.</span></div></div>',
        unsafe_allow_html=True)


# Results of evaluate.py (results_v3/summary.txt and holdout_v3_results_summary.txt)
RESULTS = [  # (label, explanation, test %, test count, holdout %, holdout count)
    ("Right source found", "the right topic is among the 4 passages given to the model (Hit@4)", 100, "51/51", 100, "33/33"),
    ("Right source ranked first", "the best passage is about the right topic (Hit@1)", 88, "45/51", 91, "30/33"),
    ("Right path", "answer, see-a-doctor, emergency or refusal, as expected (routing)", 96, "81/84", 94, "51/54"),
    ("Emergencies detected", "real emergencies that got the emergency numbers (recall)", 100, "9/9", 100, "12/12"),
    ("Off-topic refused", "questions outside health that were politely refused", 100, "15/15", 100, "6/6"),
    ("Stable", "same behaviour when the same question is asked again", 100, "22/22", 100, "18/18"),
]


def ring(value, label, sub, delay):
    """An animated ring that fills up to `value` % while the number counts up."""
    return (f'<div class="hb-ring" style="--to:{value};--d:{delay}s">'
            '<svg viewBox="0 0 100 100"><circle class="trk" cx="50" cy="50" r="42" pathLength="100"/>'
            f'<circle class="val" cx="50" cy="50" r="42" pathLength="100" style="--off:{100 - value}"/></svg>'
            f'<div class="num"></div><b>{label}</b><span>{sub}</span></div>')


def _wide_dialog(title):
    try:
        return _dialog(title, width="large")
    except TypeError:                      # older Streamlit without the width option
        return _dialog(title)


@_wide_dialog("How HealthBot was tested")
def results_dialog():
    rows = "".join(
        f'<div class="row" style="--i:{i}"><div class="lab"><b>{lab}</b><span>{why}</span></div><div class="bars">'
        f'<div class="bar t" style="--w:{t}%"><div class="tr"><i></i></div><em>{t}%</em><small>{tn}</small></div>'
        f'<div class="bar h" style="--w:{h}%"><div class="tr"><i></i></div><em>{h}%</em><small>{hn}</small></div></div></div>'
        for i, (lab, why, t, tn, h, hn) in enumerate(RESULTS))
    st.markdown(
        '<div class="hb-res">'
        '<p class="intro">I wrote a test script (<code>evaluate.py</code>) that asks HealthBot many questions and checks '
        'every reply automatically. <b>Test set:</b> 40 questions (84 runs). <b>Holdout set:</b> 18 new questions '
        '(54 runs) that were never used while building it, to make sure the results are not tuned to the test.</p>'
        '<div class="key"><span><i class="t"></i>Test set</span><span><i class="h"></i>Holdout set (new questions)</span></div>'
        f'{rows}'
        '<div class="zeros">'
        '<div><b>0</b><span>real emergencies missed</span></div>'
        '<div><b>0%</b><span>health questions wrongly refused</span></div>'
        '<div><b>0%</b><span>answers with US numbers like 911</span></div></div>'
        '<p class="limits"><b>Known limits.</b> It sometimes over-protects: "tired, pale and short of breath" got the '
        'emergency card. A few "what disease do I have?" answers still sound like a diagnosis. The data is from 2017 '
        'and in English.</p></div>', unsafe_allow_html=True)


@_dialog("How HealthBot works")
def how_dialog():
    st.markdown(
        '<div class="hb-steps">'
        '<div><p><b>Safety check first</b><span>An emergency gets the emergency numbers at once; a warning sign '
        'gets "see a doctor in the next few days".</span></p></div>'
        '<div><p><b>Search by meaning</b><span>Your question is compared with thousands of pages from trusted '
        'health organisations: NIH, CDC and cancer.gov.</span></p></div>'
        '<div><p><b>Answer from the sources</b><span>A small AI model (Llama 3.2) writes the answer only from '
        'the pages found, and shows them so you can check.</span></p></div>'
        '<div><p><b>Private</b><span>Everything runs on this computer. Your questions never leave it.</span></p></div>'
        '</div><div class="hb-disclaimer"><b>General information only.</b> HealthBot does not replace a doctor, '
        'cannot make a diagnosis and never gives medicine doses.</div>', unsafe_allow_html=True)


# ---------------- Top bar ----------------
with st.container(key="hb_top"):
    c_brand, c_how, c_new, c_save, c_sos = st.columns([3.9, 1.35, 1.1, 0.95, 1.85])
    with c_brand:
        st.markdown(f'<div class="hb-brand">{LOGO_SVG}<div><div class="nm">Health<em>Bot</em></div>'
                    '<div class="tg">Health information and prevention</div></div></div>', unsafe_allow_html=True)
    with c_how:
        if st.button("How it works", key="btn_how"):
            how_dialog()
    with c_new:
        if st.button("New chat", key="btn_new", disabled=not st.session_state.messages):
            st.session_state.messages = []
            st.rerun()
    with c_save:
        st.download_button("Save", data=conversation_text(), file_name="healthbot_conversation.txt",
                           mime="text/plain", disabled=not st.session_state.messages, key="btn_save")
    with c_sos:
        if st.button("Emergency 190", key="btn_sos"):
            emergency_dialog()

# ---------------- Model check ----------------
try:
    import importlib
    import os
    import rag
    # reload rag.py when it was edited, so a code change does not need a server restart
    _mtime = os.path.getmtime(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rag.py"))
    if getattr(rag, "_loaded_mtime", None) != _mtime:
        rag = importlib.reload(rag)
    rag._loaded_mtime = _mtime
except Exception as e:
    st.error("⚠️ **Knowledge base not found.** Run `python ingest.py` first, then reload this page.")
    st.caption(f"Details: {e}")
    st.stop()


@st.cache_resource(show_spinner="Loading the AI model (only the first time)…")
def load_models():
    """Runs once per app start: loads the models into GPU memory so the first answer is fast."""
    rag.warm_up()
    return True


try:
    load_models()
except Exception as e:
    st.error("⚠️ " + OLLAMA_DOWN_MSG)
    st.caption(f"Details: {e}")
    st.stop()

# ---------------- Welcome screen ----------------
if not st.session_state.messages:
    st.markdown(
        '<div class="hb-hero"><div class="copy">'
        '<h1>Your health questions, answered <em>with care</em>.</h1>'
        '<p class="lede">Ask about common diseases, their symptoms and how to prevent them. '
        'I answer only from trusted health organisations, show you my sources, '
        'and tell you when it is time to see a doctor.</p>'
        '<div class="hb-trust"><div><b>Trusted</b><span>NIH, CDC and cancer.gov pages</span></div>'
        '<div><b>Private</b><span>Runs on this computer only</span></div>'
        '<div><b>Safe</b><span>Recognises emergencies</span></div></div>'
        f'</div>{heart_art()}</div>'
        '<div class="hb-try">Start with a question</div>',
        unsafe_allow_html=True)
    rows = [EXAMPLES[:3], EXAMPLES[3:]]
    for r, row in enumerate(rows):
        cols = st.columns(3)
        for j, (label, q) in enumerate(row):
            with cols[j]:
                if st.button(f"**{label}**\n\n{q}", key=f"ex{r * 3 + j}"):
                    st.session_state.pending = q
                    st.rerun()
    st.markdown(
        '<div class="hb-proof"><div class="hd"><div class="hb-try">Tested and measured</div>'
        '<p>58 test questions, including 18 new ones it had never seen.</p></div><div class="rings">'
        + ring(100, "Right source found", "in the 4 passages it reads", 0.1)
        + ring(100, "Emergencies detected", "none missed", 0.35)
        + ring(96, "Right path", "answer, see a doctor or refuse", 0.6)
        + ring(100, "Off-topic refused", "it stays on health", 0.85)
        + '</div></div>', unsafe_allow_html=True)
    if st.button("See all test results", key="btn_results"):
        results_dialog()
    st.markdown(
        '<div class="hb-topics">I can help with: ' + "".join(f'<span class="t">{t}</span>' for t in TOPICS)
        + '</div><div class="hb-fine">General information only. HealthBot does not replace a doctor, '
        'cannot make a diagnosis and never gives medicine doses.</div>', unsafe_allow_html=True)

# ---------------- Conversation so far ----------------
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user", avatar="🧑"):
            st.markdown('<span class="hb-user"></span>', unsafe_allow_html=True)
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant", avatar="🩺"):
            render_assistant(msg)

# ---------------- New question (typed, or clicked on the welcome screen) ----------------
typed = st.chat_input("Ask a health question…")
question = typed or st.session_state.pop("pending", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑"):
        st.markdown('<span class="hb-user"></span>', unsafe_allow_html=True)
        st.markdown(question)

    # earlier turns WITH their type: rag.py never sends fixed messages (emergency...) back to the model
    history = [{"role": m["role"], "content": m["content"], "sources": m.get("sources") or [],
                "type": m.get("type")} for m in st.session_state.messages[:-1]]

    with st.chat_message("assistant", avatar="🩺"):
        t0 = time.time()
        try:
            with st.spinner("Reading trusted sources…"):
                result = rag.answer(question, history=history, stream=True)
            kind = result["type"]

            if kind in ("rag", "urgent"):
                if kind == "urgent":
                    st.markdown(urgent_banner(), unsafe_allow_html=True)
                    parts = skip_prefix(result["answer"], rag.URGENT_LINE)
                else:
                    parts = result["answer"]
                text = st.write_stream(stream_fixed(parts))
                sources = rag.final_sources(text, result["sources"])
            elif kind == "emergency":
                text, sources = result["answer"], []
                st.markdown(emergency_card(text), unsafe_allow_html=True)
            elif kind in ("off_topic", "no_info"):
                text, sources = result["answer"], []
                st.markdown(note_card(text), unsafe_allow_html=True)
            else:                                   # greeting / thanks / bye
                text, sources = result["answer"], []
                st.markdown(text)
        except Exception as e:
            kind, text, sources = "error", OLLAMA_DOWN_MSG, []
            st.markdown(note_card(text), unsafe_allow_html=True)
            st.caption(f"Details: {e}")

        seconds = time.time() - t0
        info = debug_info(result) if kind != "error" else None
        show_sources(sources)
        show_meta(kind, seconds, sources)

    st.session_state.messages.append({"role": "assistant", "content": text, "sources": sources,
                                      "type": kind, "seconds": seconds, "debug": info})
    st.rerun()          # redraw once so the "Save" button includes the new answer
