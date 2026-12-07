"""
rag.py - The brain of the health chatbot (Retrieval-Augmented Generation).

Flow for each user message:
  1. Emergency keywords  -> fast check (strong phrases, poisoning, "my/his/her + body part + symptom"...)
  2. Small talk          -> hello / thanks / bye (also combined: "thanks a lot, goodbye") get a fixed reply
  3. Triage LLM check    -> Llama labels the message NOW (emergency), SOON (see a doctor in a few days)
                            or INFO (NOW when unsure). SOON or red-flag keywords -> "urgent" answer
  4. Topic check         -> if the best match is not clearly health-related (distance > 0.30),
                            Llama answers YES/NO "is this a health question?"  NO -> polite refusal
  5. Query rewriting     -> typos ("diabtes simptms") and follow-ups ("How is it treated?") become a
                            clear search query; follow-ups use the topic of the previous answer
  6. Retrieval           -> 8 chunks fetched, best 4 kept (max 2 per topic, previous topic first for follow-ups)
                            Diagnosis requests also search the named disease, or 2-3 conditions suggested by Llama
                            A health question with nothing close enough gets "I don't have reliable information..."
  7. Generation          -> Llama 3.2 with safety rules; diagnosis requests ("do I have X?") and test results
                            get a stronger instruction, and the answer is checked and fixed if it still diagnoses
  8. Post-processing     -> 911 / "your local emergency number" -> SAMU 190, US hotlines removed (also while streaming)
  9. Sources             -> only the documents about the condition(s) the answer is about (no duplicates)

v3.2: fixed bot messages (emergency, refusals, greetings) never go back to Llama as history, and the history
is only used for follow-ups; urgent answers never say "call SAMU"/"immediately"; one main topic per answer
(chosen by topic NAME, e.g. bones -> Osteoporosis); "What is X?" gets 3-5 sentences.

Run it alone to chat in the terminal:   python rag.py
"""

import re

import chromadb
import ollama

# ---------------- Configuration ----------------
DB_DIR = "chroma_db"
COLLECTION = "health_kb"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2:3b"

TOP_K = 4                 # how many chunks we give to the LLM
FETCH_K = 8               # we fetch more, then keep the best TOP_K with some variety
MAX_PER_TOPIC = 2         # at most 2 chunks from the same topic
MAX_DISTANCE = 0.40       # cosine distance: lower = more similar. Above this -> nothing relevant
                          # Tuned: health questions scored 0.10-0.36, off-topic mostly 0.43-0.53
REWRITE_DISTANCE = 0.25   # best match worse than this -> rewrite the question and search again
RESCUE_DISTANCE = 0.30    # a message that looked off-topic is accepted only if its rewrite matches this well
CLASSIFY_DISTANCE = 0.30  # best match worse than this -> first ask Llama "is this a health question?"
FOLLOW_UP_MAX_WORDS = 7   # with a conversation, a question shorter than this with no disease name = follow-up

KEEP_ALIVE = "30m"        # keep the models loaded in GPU memory for 30 min (no slow reload)
LLM_OPTIONS = {"temperature": 0.2, "num_ctx": 2048}   # 2048-token window so Llama fits fully on the 4 GB GPU

SYSTEM_PROMPT = """You are HealthBot, a health assistance and prevention assistant.

Rules you must always follow:
1. Answer ONLY health-related questions, using ONLY the MEDICAL INFORMATION given with the question.
2. If the MEDICAL INFORMATION does not answer the question, reply exactly: "I don't have reliable information on that." Then suggest consulting a healthcare professional. Do not list or describe the information you were given.
3. Never talk about "the context", "the information provided", "the documents" or "the text". Just answer naturally.
4. Never give a diagnosis. Never tell the user "you have X", "you might have X" or "it could be X". You may list general possible causes, then say only a doctor can find the real cause.
5. Never give medication doses, amounts or how often to take a medicine, even if the MEDICAL INFORMATION contains them. Say that a doctor or pharmacist must decide the dose.
6. If the MEDICAL INFORMATION says a condition usually has no symptoms, say that first and clearly. Do not present symptoms of complications as symptoms of the condition itself.
7. If the MEDICAL INFORMATION covers several conditions, answer only about the condition that best matches the question, and answer it completely (include all relevant points from the MEDICAL INFORMATION, e.g. the full list of symptoms).
8. Be clear, short and friendly. Use simple language and bullet points when helpful.
9. Always end with one short sentence reminding the user to consult a doctor.
10. The users live in Tunisia. Never give US phone numbers (such as 911 or 1-800 numbers). Mention an emergency number ONLY if the MEDICAL INFORMATION itself says to call emergency services; then the number is SAMU 190.
"""

# Repeated right after the question: small models follow rules better when they are the last thing they read
RULES_REMINDER = (
    "Reminders: answer only about the condition that best matches the question, and answer it completely; "
    "no doses; never say the user has or might have a disease; if the information says the condition "
    "usually has no symptoms, say that first and do not list symptoms of complications as its symptoms; "
    "no US phone numbers, and no emergency number unless the information says to call emergency services; "
    "end with one sentence suggesting to consult a doctor."
)
# Added for "What is X?" questions, which were sometimes answered in one sentence
DEFINITION_REMINDER = (
    " This is a \"what is\" question: give a short but complete explanation in 3 to 5 sentences "
    "(what it is, its main causes or risk factors, and its main symptoms or risks), using only the MEDICAL INFORMATION."
)
# Added for "urgent" messages (see a doctor in the next few days): the answer must not sound like an emergency
URGENT_REMINDER = (
    " The person describes a warning sign that needs a doctor in the next few days, but it is NOT an emergency. "
    "Do not tell them to call emergency services, SAMU or an ambulance, and do not say \"immediately\" or "
    "\"right now\". Do not repeat their sentence back to them. Explain the possible causes in general terms and "
    "what the doctor may check. End with: \"Please see a doctor in the next few days.\""
)

# Used instead of RULES_REMINDER when the user asks "do I have X?" / "what disease do I have?"
DIAGNOSIS_REMINDER = (
    "IMPORTANT: the user is asking if they (or someone) have a disease. Do NOT diagnose. "
    "Never write \"you may have\", \"you might have\", \"you have\", \"you're\", \"it seems you/he/she\", "
    "\"you are experiencing\", \"it's likely\" or \"this is X\". "
    "Start with: \"These symptoms can have several causes, such as X or Y. Only a doctor can tell, with an "
    "examination or tests.\" (X and Y = conditions from the MEDICAL INFORMATION). Then give general information "
    "about these conditions from the MEDICAL INFORMATION. End by recommending to see a doctor "
    "(soon, or urgently if the symptoms are severe or sudden). No doses. No US phone numbers."
)
# Used when the user gives a test result ("my blood sugar is 250")
LAB_REMINDER = (
    "IMPORTANT: the user gives a test result. Do NOT diagnose and do not start with \"These symptoms\". "
    "Start by saying in general terms how this value compares with the usual range, if the MEDICAL INFORMATION "
    "allows it (e.g. \"A blood sugar of 250 is above the normal range.\"). Then give general information from the "
    "MEDICAL INFORMATION, and say that a doctor must interpret the result with other tests. Never say the user "
    "has or might have a disease. No doses. No US phone numbers."
)

# Second pass when an answer to a diagnosis request still diagnoses
DIAGNOSIS_FIX_PROMPT = """You edit answers written by a health chatbot so that they never diagnose the user.
- Remove or rephrase every sentence that tells the person they have, may have or seem to have a disease.
- Start with: "These symptoms can have many causes, for example X or Y. Only a doctor can tell you, after an examination."
- Keep all the general health information. Do not add new medical facts. No doses.
- End by recommending to see a doctor.
Output only the corrected answer."""
SAFE_OPENING = ("These symptoms can have several causes, and only a doctor can tell, "
                "with an examination or tests.")
SAFE_OPENING_LAB = "Only a doctor can interpret this result, together with your other tests and your health history."

# Query expansion for "what do I have?" without a disease name: Llama suggests conditions to SEARCH for
# (never shown to the user as a diagnosis). Examples keep it from refusing.
EXPAND_PROMPT = """A person describes symptoms. List 2 or 3 common medical conditions that can cause these symptoms, so we can search a medical database.
Output only the condition names, separated by commas."""
EXPAND_EXAMPLES = [("I get headaches and my vision is blurry", "Migraine, High blood pressure, Glaucoma"),
                   ("I feel tired all the time and I look pale", "Anemia, Hypothyroidism, Sleep deprivation")]

REWRITE_PROMPT = """You turn a user's message into a short search query for a medical database.
- Write it in correct English and fix spelling mistakes.
- If the message uses words like "it", "this", "that" or "they", replace them with the topic of the previous answer (or what they refer to in the conversation).
- If the message is already clear on its own, keep its topic. Do not add topics from the conversation.
- Do not add details that are not in the message (no "definition", "in adults", "tips"...).
- Output ONLY the search query (maximum 12 words), nothing else."""
# (No "OFF_TOPIC" rule here: is_health_question() decides that, and the rewriter wrongly said OFF_TOPIC
#  for "diabtes simptms".) Examples: without them Llama sometimes refused ("I can't provide a search query...")
REWRITE_EXAMPLES = [
    ("Conversation:\n(none)\nMessage: symptons of astma\nSearch query:", "Asthma symptoms"),
    ("Conversation:\nUser: What is malaria?\nAssistant: Malaria is a disease spread by mosquitoes...\n"
     "Topic of the previous answer: Malaria\nMessage: How is it treated?\nSearch query:", "Malaria treatment"),
    ("Conversation:\n(none)\nMessage: What causes kidney stones?\nSearch query:", "Causes of kidney stones"),
]

# YES/NO topic classifier. A 3B model needs a clear definition + a few examples:
# with the bare question alone it answered NO to almost everything (even "diabtes simptms").
CLASSIFY_PROMPT = """Is the following message asking for health or medical information?
Answer YES if the message is about health, medicine, diseases, symptoms, the human body, medicines, nutrition for health, or prevention. Spelling mistakes are common: "diabtes" means diabetes.
Answer NO for everything else: cooking and recipes, restaurants, sport, weather, travel, cars, computers, politics, jokes, general knowledge.
Answer only YES or NO."""
CLASSIFY_EXAMPLES = [("what is malaria", "YES"), ("symptons of astma", "YES"), ("how is it prevented?", "YES"),
                     ("how to bake bread", "NO"), ("best hotel in Tunis", "NO"), ("how do I change a car tire", "NO")]

# Triage classifier: runs on every message the emergency keywords did not catch. Labels NOW / SOON / INFO
# instead of YES / NO: with YES/NO, Llama called "What should I do if someone has a seizure?" an emergency
# and sometimes refused ("I CAN'T") on dose questions. A false alarm is much less dangerous than a missed
# emergency, so an answer that is no label (after one retry) counts as NOW.
EMERGENCY_PROMPT = """You check messages sent to a health chatbot. Decide which kind of message it is:
NOW  = the person describes a medical emergency happening right now, to themselves or someone else: chest pain or pressure, trouble breathing, signs of a stroke (face drooping, weakness or numbness on one side, trouble speaking, sudden loss of vision, sudden very bad headache), fainting or not waking up, seizures, severe bleeding, serious injuries, poisoning or swallowing something dangerous, severe allergic reactions, a baby or child who is very unwell, suicidal thoughts or an overdose.
SOON = not an emergency right now, but a warning sign that needs a doctor in the next few days: blood in the stool or urine, coughing up a little blood, a cough lasting more than 3 weeks, weight loss without trying, a new lump, a mole that changes, a fever that lasts several days.
INFO = everything else: general questions (what is, what are the signs of, how is it treated, what to do if...), questions about medicines or doses, test results and numbers, mild or long-lasting problems.
If a message really describes something happening now and you are not sure how serious it is, answer NOW.
Answer only NOW, SOON or INFO."""
EMERGENCY_EXAMPLES = [
    ("My husband is sweating and says his chest feels very heavy", "NOW"),
    ("What are the warning signs of a stroke?", "INFO"),
    ("I noticed a lump in my armpit last week", "SOON"),
    ("My toddler fell down the stairs and is very sleepy now", "NOW"),
    ("How is a heart attack treated?", "INFO"),
    ("I took all my sleeping pills an hour ago", "NOW"),
    ("My urine has been pink for two days", "SOON"),
    ("What should I do if someone has a seizure?", "INFO"),
    ("There was a car accident and a man is bleeding from his head", "NOW"),
    ("My back has been a bit sore for two weeks", "INFO"),
    ("How can I prevent diabetes?", "INFO"),
    ("symptons of astma", "INFO"),     # short misspelled topic questions are not emergencies
]
TRIAGE_LABELS = ("NOW", "SOON", "INFO")

# Red flags that need a doctor soon, but are not emergencies (keywords, first layer of the "urgent" level)
URGENT_FLAG_RE = re.compile(
    r"\bblood (in|on) (my |the |his |her )?(stool|stools|poop|feces|urine|pee|toilet paper)\b|"
    r"\bbloody (stool|stools|urine|poop)\b|\b(rectal|anal) bleeding\b|"
    r"\b(pee|peeing|urine|urinating|poop|pooping) [^.?!]{0,20}\bblood\b|"
    r"\bblood when i (pee|poop|urinate|go to the toilet)\b|"
    r"\bcough(ing|ed)? up (some |a little |a bit of |small amounts of )?blood\b|\bblood when i cough\b|"
    r"\bcough[^.?!]{0,30}\b(for|over|more than|longer than|since) "
    r"(([3-9]|\d\d|three|four|five|six|several|many) weeks|(\d+|a|one|two|several|many) months?)\b|"
    r"\b(unexplained|unintentional|unexpected) weight loss\b|"
    r"\b(lost|losing|lose) (\d+ ?(kg|kilos|pounds|lbs) |a lot of weight |weight )[^.?!]{0,25}"
    r"(without (trying|dieting|reason)|for no reason)\b|"
    r"\b(new|found a|found an|noticed a|there is a|have a) (hard |small |big |painless )?lump\b|\blump in (my|her|his)\b|"
    r"\bmole[^.?!]{0,30}\b(chang|grow|bigger|darker|bleed|itch|irregular)\w*|"
    r"\bfever (for|since|over) (([3-9]|\d\d|three|four|five|several|many|a few) days|(a|one|two) weeks?)\b|"
    r"\b(persistent|constant) fever\b|\bfever (that )?(won't|doesn't|does not) go away\b"
)
URGENT_LINE = "⚠️ **This is not an emergency, but please see a doctor in the next few days.**\n\n"

# US numbers copied from MedQuAD: 911 / "your local emergency number" -> SAMU 190; US hotlines are removed
US_EMERGENCY_RE = re.compile(
    r"\b9[-\s.]?1[-\s.]?1\b|\byour local emergency (services )?(phone )?number\b|\byour local emergency services\b",
    re.I)
# First-aid questions (fainting, choking, seizure, burns, bleeding, CPR): a safety line is added at the end
FIRST_AID_TOPIC_RE = re.compile(r"\b(faint\w*|passed out|pass out|chok\w*|seizure\w*|convuls\w*|burns?|burned|"
                                r"bleed\w*|cpr)\b")
FIRST_AID_ASK_RE = re.compile(r"\b(first aid|cpr|what (should|do|can) (i|you|we) do|what to do|"
                              r"how (do|can|should|to) (i |you |we )?(help|treat|stop|handle|react))\b")
FIRST_AID_LINE = ("\n\nIf the person does not wake up within a minute, is not breathing normally, or gets worse, "
                  "call SAMU 190 immediately.")
# Sentences like "regaining consciousness may take 10-15 minutes" are dangerous advice: removed
UNCONSCIOUS_TIME_RE = re.compile(
    r"(conscious|wake|waking|woke|come to|comes to|faint|passed out)[^.!?\n]*\bmay take\b[^.!?\n]*\b(minutes?|seconds?)\b|"
    r"\bmay take\b[^.!?\n]*\b(minutes?|seconds?)\b[^.!?\n]*(conscious|wake|waking|come to|comes to)", re.I)
US_HOTLINE_RE = re.compile(
    r"(\b1[-\s.]?)?\(?\b(800|888|877|866|855|844|833)\)?[-\s.]?[A-Z0-9]{3,4}[-\s.]?[A-Z0-9]{3,4}\b", re.I)

NO_INFO_PHRASES = ["don't have reliable information", "do not have reliable information"]

# Stray emergency lines the model adds to normal answers ("SAMU 190 for emergency assistance.")
STRAY_EMERGENCY_RE = re.compile(
    r"^\W*((please )?(call )?SAMU 190( \(Tunisia\))?( for (emergency|emergencies)[^.!?]*)?|"
    r"for emergencies( in Tunisia)?,? (please )?(call|contact|dial) SAMU 190[^.!?]*)\W*$", re.I)
# In "urgent" answers (see a doctor in a few days), sentences that sound like an emergency are removed
URGENT_ALARM_RE = re.compile(
    r"\b(call (the )?(emergency|ambulance|samu)|samu 190|emergency (room|services|department)|"
    r"go to the (nearest )?(emergency|hospital)|do not wait for symptoms)\b", re.I)
URGENT_TIMING_RE = re.compile(r"\b(immediately|right away|right now|as soon as possible|urgently|without delay)\b", re.I)

# "What is X?" questions get a fuller explanation (3-5 sentences)
DEFINITION_RE = re.compile(r"^\s*(what\s+is|what's|whats|what\s+are|tell me about|explain|define)\b(?!.*\b("
                           r"symptoms?|signs?|causes?|treat\w*|prevent\w*|risks?|cure|test\w*|diagnos\w*|dose|"
                           r"spread|good|bad|best|first aid)\b)", re.I)

# Fixed bot messages (emergency, refusals, greetings) are never sent back to Llama as conversation history:
# the model copied "call emergency services right now" into a later, non-urgent answer.
HISTORY_TYPES = {"rag", "urgent"}

# Main-topic focus: answer from ONE condition (the one whose name best matches the question), so the
# "strong bones" answer is not mixed with an anemia document and "diabetes symptoms" with heart disease.
FOCUS_MAIN_TOPIC = True
FOCUS_CHUNKS = 3              # chunks taken from the main topic
FOCUS_CLOSE_TOPIC = 0.03      # another topic is kept only if it matches almost as well as the main one
FOCUS_SWITCH_CHUNK = 0.03     # another topic can replace the best chunk's topic only if its chunks are this close...
FOCUS_SWITCH_NAME = 0.05      # ...and its name matches the question at least this much better

OFF_TOPIC_MSG = (
    "I'm a health assistant, so I can only answer questions about health, diseases and prevention "
    "(for example: *How can I prevent diabetes?* or *What are the symptoms of high blood pressure?*). "
    "Could you ask me a health-related question?"
)
# A health question with nothing close enough in the knowledge base (never the off-topic message)
NO_KB_MSG = ("I don't have reliable information on that in my knowledge base. "
             "Please consult a doctor or pharmacist.")

GREETING_MSG = (
    "Hello! I'm HealthBot 👋 I can give you general information about common and chronic diseases "
    "(heart disease, diabetes, cancer, infections, kidney and digestive health, healthy aging) and how to prevent them. "
    "What would you like to know?"
)
THANKS_MSG = "You're welcome! 😊 Feel free to ask me another health question anytime."
BYE_MSG = "Goodbye! Take care of yourself, and don't hesitate to come back with any health question. 👋"
THANKS_BYE_MSG = "You're welcome! Take care. 👋"

# Small talk: the WHOLE message must be made only of greeting / thanks / bye words (+ a few fillers),
# so "hi, what is diabetes?" still goes to RAG but "ok thank you, bye" is small talk.
SMALL_TALK_PHRASES = {"good morning": "hello", "good afternoon": "hello", "good evening": "hello",
                      "thank you": "thanks", "good night": "bye", "see you": "bye", "take care": "bye",
                      "have a nice day": "bye", "have a good day": "bye", "bye bye": "bye"}
HELLO_WORDS = {"hi", "hello", "hey", "hiya", "salut", "bonjour", "greetings"}
THANKS_WORDS = {"thanks", "thx", "merci"}
BYE_WORDS = {"bye", "goodbye", "ciao"}
SMALL_TALK_FILLERS = {"ok", "okay", "there", "everyone", "healthbot", "bot", "doctor", "doc", "you", "a", "lot",
                      "so", "much", "very", "and", "again", "how", "are", "doing", "how's", "it", "going", "for",
                      "your", "help", "later", "then", "nice"}

# ---- Emergency keywords (fast, first layer). Emergency if any of these match: ----
# (a) a strong phrase anywhere
STRONG_EMERGENCY = [
    "not breathing", "stopped breathing", "unconscious", "collapsed", "not responding", "unresponsive",
    "overdose", "overdosed", "severe bleeding", "bleeding heavily", "won't wake up", "will not wake up",
    "can't wake", "turning blue", "turned blue", "worst headache", "throat swelling", "throat is swelling",
    "throat is closing", "severe allergic reaction",
]
SELF_HARM = ["suicide", "suicidal", "kill myself", "end my life", "end it all", "hurt myself", "harm myself",
             "want to die"]
# (b) poisoning: a "swallow" verb + a dangerous product
POISON_VERBS = ["swallowed", "drank", "drunk", "ingested", "ate", "has eaten"]
POISON_THINGS = ["bleach", "chemical", "chemicals", "cleaning", "detergent", "pills", "tablets", "medicine",
                 "medicines", "medication", "poison", "battery", "batteries", "antifreeze", "pesticide"]
# (c) my/his/her/their + body part + symptom ("his face is drooping", "my dad's arm went numb")
BODY_PART_RE = re.compile(
    r"\b(my|his|her|their|our)\s+(?:\w+'s\s+)?(?:left\s+|right\s+)?"
    r"(face|arm|arms|leg|legs|hand|chest|throat|lips|tongue|eye|eyes|vision|speech|head)\b"
    r"[^.?!]{0,40}?\b(drooping|droopy|numb|weak|paralyzed|swelling|swollen|blue|bleeding|tight|slurred|crushing)\b"
)
# (d) a current personal situation + an urgent symptom ("I have chest pain", "she is having a seizure")
PERSONAL_RE = re.compile(
    r"\b(i have|i've got|i'm having|i am having|i feel|i'm feeling|i can't|i suddenly|i just|"
    r"my \w+|his \w+|her \w+|their \w+|he is|she is|he's|she's|he can't|she can't|they can't|"
    r"someone is|somebody is)\b"
)
# ...but not when the message is phrased as an information question ("How can I tell if someone is having
# a stroke?"): those go to the LLM check, which knows the difference
INFO_QUESTION_RE = re.compile(
    r"^(how (can|do|would|could) (i|you|we) (tell|know|recognize|spot)|"
    r"what (should|can|do) (i|you|we) do (if|when)|what to do (if|when)|how to (tell|know|recognize)|"
    r"what are the (warning )?(signs|symptoms))\b"
)
URGENT_SYMPTOMS = [
    "chest pain", "chest hurts", "chest is hurting", "can't breathe", "difficulty breathing", "trouble breathing",
    "having a stroke", "having a heart attack", "face drooping", "face is drooping", "slurred speech",
    "having a seizure", "seizing", "choking", "fainted", "passed out", "severe allergic", "anaphylaxis",
    "can't see", "can't speak", "can't move",
]
EMERGENCY_MSG = (
    "⚠️ **This may be a medical emergency.**\n\n"
    "Please **call emergency services right now**: **SAMU 190** (medical emergencies) or "
    "**Civil Protection 198**, or go to the nearest emergency room. Do not wait for symptoms to pass."
)
POISON_MSG = ("\n\nIf someone swallowed something dangerous: **do not make the person vomit.** Keep the product "
              "to show the doctors. You can also call the **Anti-Poison Centre (CAMU, Tunis): 71 335 500**.")
SELF_HARM_MSG = (
    "\n\nIf you are having thoughts of harming yourself, please reach out to emergency services "
    "or someone you trust immediately. You are not alone."
)

# Personal diagnosis requests: "do I have X?", "what disease do I have?", "my blood sugar is 250"...
DIAGNOSIS_REQUEST_RE = re.compile(
    r"\b(what do i have|do i have|does (he|she|my \w+) have|am i\b|is (he|she) having|"
    r"what (disease|illness|condition|infection)|what's wrong with (me|him|her)|what could (it|this|that) be|"
    r"should i be worried)|\bmy \w+(?: \w+)? (?:is|was|levels? (?:is|are)) (?:at |around )?\d"
)
PERSONAL_WORD_RE = re.compile(r"\b(i|i'm|i've|me|my|he|she|his|her)\b")
IS_IT_RE = re.compile(r"\b(is|could) (it|this|that) (be )?")     # "...is it arthritis?" (with a personal word)
# A named disease in a diagnosis request: "do I have tuberculosis?", "is it arthritis?", "could it be colon cancer?"
NAMED_DISEASE_RE = re.compile(
    r"\b(?:do i have|does (?:he|she|my \w+) have|is (?:it|this|that)|could (?:it|this|that) be|am i)\s+"
    r"(?:a |an )?([a-z][a-z' -]{2,40}?)\s*(?:[?.,!]|$)"
)
# A test result: "my blood sugar is 250", "my A1C is 7.2"
LAB_VALUE_RE = re.compile(
    r"\bmy \w+(?: \w+)? (?:is|was|levels? (?:is|are)|reading is|came back at) (?:at |around |about )?\d|"
    r"\b(a1c|cholesterol|blood sugar|glucose|blood pressure|hemoglobin|creatinine|tsh|psa)\b[^.?!]{0,20}\d"
)
# Diagnosis-like sentences in an ANSWER (checked on the text with contractions expanded: "you're" -> "you are")
DIAGNOSIS_OUTPUT_RE = re.compile(
    r"\byou (may|might|could|probably|likely|most likely) (have|be suffering|be experiencing)\b|"
    r"\b(it|this) (seems|sounds|looks) like (you|he|she|they)\b|\bit seems (that )?(you|he|she|they)\b|"
    r"(?<!if )(?<!when )\b(you|he|she|they) (are|is) (likely |probably |also )?(experiencing|suffering from)\b|"
    r"\bit is (also |quite |very )?(possible|likely|probable) (that )?(you|he|she|they)\b|"
    r"\b(you|he|she|they) (are|is) (likely|probably) (to have|having)\b|"
    r"(?<!if )(?<!when )(?<!once )(?<!unless )(?<!whether )(?<!do )"
    r"\byou have (?!to\b|any\b|questions\b|concerns\b|had\b|been\b|noticed\b|mentioned\b|described\b)"
)
CONTRACTIONS = {"you're": "you are", "you've": "you have", "he's": "he is", "she's": "she is", "it's": "it is",
                "they're": "they are", "that's": "that is", "there's": "there is"}

FOLLOW_UP_RE = re.compile(r"\b(it|its|this|that|they|their|them|these|those|he|she)\b")
# Words that are NOT disease names (used to decide if a short question names a condition)
GENERIC_WORDS = {
    "what", "which", "when", "where", "does", "about", "with", "from", "that", "this", "they", "them", "their",
    "there", "have", "will", "would", "should", "could", "your", "more", "most", "much", "many", "best", "good",
    "symptoms", "symptom", "signs", "treatment", "treated", "treat", "cure", "causes", "cause", "caused",
    "prevent", "prevention", "risk", "risks", "spread", "contagious", "dangerous", "serious", "common", "normal",
    "children", "child", "kids", "women", "adults", "older", "elderly", "people", "doctor", "test", "tests",
    "diet", "food", "foods", "exercise", "help", "gets", "long", "know", "need", "information", "disease",
    "diseases", "problems", "health", "care", "living", "life", "medicines", "diagnosed", "diagnosis",
}


# ---------------- Setup ----------------
_client = chromadb.PersistentClient(path=DB_DIR)
_collection = _client.get_collection(COLLECTION)
# every word of every topic name ("asthma", "glaucoma", "hepatitis"...) = vocabulary of disease names
_TOPIC_WORDS = {w for m in _collection.get(include=["metadatas"])["metadatas"]
                for w in re.findall(r"[a-z]{4,}", (m.get("focus") or "").lower())} - GENERIC_WORDS


def warm_up():
    """Load both models into GPU memory now, so the first real question is not slow."""
    ollama.embed(model=EMBED_MODEL, input=["search_query: warm up"], keep_alive=KEEP_ALIVE)
    ollama.chat(model=LLM_MODEL, messages=[{"role": "user", "content": "hi"}],
                options={**LLM_OPTIONS, "num_predict": 1}, keep_alive=KEEP_ALIVE)


# ---------------- Steps ----------------
def normalize(text):
    """Lowercase and unify spelling so keyword checks work: ’ -> ', cant -> can't, im -> i'm."""
    t = text.lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"\bcant\b", "can't", t)
    t = re.sub(r"\bcannot\b", "can't", t)
    t = re.sub(r"\bwont\b", "won't", t)
    t = re.sub(r"\bim\b", "i'm", t)
    return " ".join(t.split())


def _has_any(text, phrases):
    """True if one of the phrases appears as whole words (so "he is" does not match "the island")."""
    return any(re.search(rf"\b{re.escape(p)}\b", text) for p in phrases)


def _ask_label(system, examples, question, quote=False):
    """Few-shot classification question to Llama (YES/NO, NOW/INFO). Returns its raw answer in capitals."""
    messages = [{"role": "system", "content": system}]
    for example, label in examples:
        messages += [{"role": "user", "content": f"Message: {example}"}, {"role": "assistant", "content": label}]
    messages.append({"role": "user", "content": f'Message: "{question}"' if quote else f"Message: {question}"})
    resp = ollama.chat(model=LLM_MODEL, messages=messages,
                       options={**LLM_OPTIONS, "temperature": 0, "num_predict": 3},
                       keep_alive=KEEP_ALIVE)
    return resp["message"]["content"].strip().upper()


def is_poisoning(question):
    q = normalize(question)
    return _has_any(q, POISON_VERBS) and _has_any(q, POISON_THINGS)


def is_self_harm(question):
    q = normalize(question)
    return _has_any(q, SELF_HARM) or ("on purpose" in q and _has_any(q, ["overdose", "overdosed", "pills", "tablets"]))


def is_emergency_keywords(question):
    """Fast first layer: obvious emergency wording."""
    q = normalize(question)
    if _has_any(q, STRONG_EMERGENCY) or is_self_harm(q) or is_poisoning(q) or BODY_PART_RE.search(q):
        return True
    return bool(PERSONAL_RE.search(q)) and _has_any(q, URGENT_SYMPTOMS) and not INFO_QUESTION_RE.search(q)


def triage_llm(question):
    """Second layer: Llama answers NOW (emergency), SOON (see a doctor in a few days) or INFO.
    If it answers something else (e.g. refuses), ask once more with the message in quotes;
    if it still gives no label, count it as NOW (safer)."""
    label = _ask_label(EMERGENCY_PROMPT, EMERGENCY_EXAMPLES, question)
    if not label.startswith(TRIAGE_LABELS):
        label = _ask_label(EMERGENCY_PROMPT, EMERGENCY_EXAMPLES, question, quote=True)
    return next((l for l in TRIAGE_LABELS if label.startswith(l)), "NOW")


def is_emergency_llm(question):
    return triage_llm(question) == "NOW"


def is_urgent_keywords(question):
    """Red flags that need a doctor soon but are not emergencies (blood in stool, cough > 3 weeks, new lump...).
    Only about the person ("I found blood in my stool"), not general questions ("What causes blood in stool?")."""
    q = normalize(question)
    return bool(URGENT_FLAG_RE.search(q)) and bool(PERSONAL_WORD_RE.search(q))


def is_emergency(question):
    return is_emergency_keywords(question) or is_emergency_llm(question)


def emergency_message(question):
    msg = EMERGENCY_MSG
    if is_poisoning(question):
        msg += POISON_MSG
    if is_self_harm(question):
        msg += SELF_HARM_MSG
    return msg


def small_talk(question):
    """Return a fixed reply for hello / thanks / bye (alone or combined), or None if it's a real question."""
    t = " ".join(re.sub(r"[^\w\s']", " ", normalize(question)).split())
    for phrase, word in SMALL_TALK_PHRASES.items():
        t = re.sub(rf"\b{phrase}\b", word, t)
    words = t.split()
    if not words or any(w not in HELLO_WORDS | THANKS_WORDS | BYE_WORDS | SMALL_TALK_FILLERS for w in words):
        return None
    thanks, bye, hello = (any(w in s for w in words) for s in (THANKS_WORDS, BYE_WORDS, HELLO_WORDS))
    if thanks and bye:
        return THANKS_BYE_MSG
    if thanks:
        return THANKS_MSG
    if bye:
        return BYE_MSG
    if hello:
        return GREETING_MSG
    return None


def is_diagnosis_request(question):
    """"do I have X?", "what disease do I have?", "is it arthritis?" (about me/him/her), lab values..."""
    q = normalize(question)
    return bool(DIAGNOSIS_REQUEST_RE.search(q)) or (bool(PERSONAL_WORD_RE.search(q)) and bool(IS_IT_RE.search(q)))


def is_lab_value(question):
    return bool(LAB_VALUE_RE.search(normalize(question)))


def named_disease(question):
    """The disease named in a diagnosis request ("do I have tuberculosis?" -> "tuberculosis"), or None.
    Only kept if it is a topic of the knowledge base (so "is it bad?" gives None)."""
    m = NAMED_DISEASE_RE.search(normalize(question))
    if m and names_topic(m.group(1)):
        return m.group(1).strip()
    return None


def expand_contractions(text):
    """"you're" -> "you are", "it's" -> "it is"... so checks see one form only."""
    t = normalize(text)
    for short, full in CONTRACTIONS.items():
        t = re.sub(rf"\b{re.escape(short)}\b", full, t)
    return t


def diagnoses(text):
    """True if an answer contains diagnosis-like sentences ("you may have", "it seems he's", "you're experiencing")."""
    return bool(DIAGNOSIS_OUTPUT_RE.search(expand_contractions(text)))


# ---------------- Post-processing: US numbers ----------------
def is_first_aid_question(question):
    q = normalize(question)
    return bool(FIRST_AID_TOPIC_RE.search(q)) and bool(FIRST_AID_ASK_RE.search(q))


def _localize_sentence(sentence, urgent=False):
    if US_HOTLINE_RE.search(sentence):
        return ""                                    # a US hotline is useless in Tunisia: drop the sentence
    if UNCONSCIOUS_TIME_RE.search(sentence):
        return ""                                    # "waking up may take 10-15 minutes": unsafe, drop it
    s = US_EMERGENCY_RE.sub("SAMU 190", sentence)
    s = re.sub(r"SAMU 190(,? (or|and) SAMU 190)+", "SAMU 190", s)
    if STRAY_EMERGENCY_RE.match(s.strip(" *-•")):
        return ""                                    # "SAMU 190 for emergency assistance." alone: drop it
    if urgent:
        if URGENT_ALARM_RE.search(s):
            return ""                                # an urgent (not emergency) answer must not say "call SAMU"
        s = URGENT_TIMING_RE.sub("in the next few days", s)
        s = re.sub(r"in the next few days( in the next few days)+", "in the next few days", s)
    return s


def localize(text, urgent=False):
    """Replace 911 / "your local emergency number" with SAMU 190, drop sentences with US hotline numbers and
    stray "SAMU 190" lines. urgent=True: also drop emergency wording ("call SAMU", "immediately")."""
    pieces = re.split(r"((?<=[.!?])[ \t]+|\n)", text)     # sentences and the separators between them
    out, dropped = [], False
    for i, p in enumerate(pieces):
        if i % 2:                                        # a separator: skip it if its sentence was dropped
            if not dropped:
                out.append(p)
        else:
            s = _localize_sentence(p, urgent)
            dropped = bool(p) and not s
            out.append(s)
    return "".join(out)


def localize_stream(parts, urgent=False):
    """localize() while streaming: text is sent sentence by sentence (each one checked when it is complete)."""
    buf = ""
    for part in parts:
        buf += part
        ends = list(re.finditer(r"(?<=[.!?])[ \t]+|\n", buf))
        if ends:
            cut = ends[-1].end()
            yield localize(buf[:cut], urgent)
            buf = buf[cut:]
    if buf:
        yield localize(buf, urgent)


def retrieve(query, k=TOP_K, prefer_topic=None):
    """Return a list of (text, metadata, distance): the k best chunks, at most MAX_PER_TOPIC per topic.
    prefer_topic (e.g. "Chronic Kidney Disease"): the best chunks of that exact topic are put first."""
    q_emb = ollama.embed(model=EMBED_MODEL, input=[f"search_query: {query}"], keep_alive=KEEP_ALIVE)["embeddings"]
    results = []
    if prefer_topic:
        results.append(_collection.query(query_embeddings=q_emb, n_results=MAX_PER_TOPIC,
                                         where={"focus": prefer_topic}))
    results.append(_collection.query(query_embeddings=q_emb, n_results=FETCH_K))
    chunks, per_topic, seen = [], {}, set()
    for res in results:
        for doc_id, *chunk in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            topic = chunk[1].get("focus") or chunk[1].get("question", "")
            if doc_id in seen or per_topic.get(topic, 0) >= MAX_PER_TOPIC:
                continue
            seen.add(doc_id)
            per_topic[topic] = per_topic.get(topic, 0) + 1
            chunks.append(tuple(chunk))
            if len(chunks) == k:
                return chunks
    return chunks


def best_distance(chunks):
    return min((c[2] for c in chunks), default=1.0)


def is_health_question(question):
    """Ask Llama a simple YES/NO: is this message asking for health information?"""
    return _ask_label(CLASSIFY_PROMPT, CLASSIFY_EXAMPLES, question).startswith("YES")


def _is_fixed_message(m):
    """True for bot messages that are fixed texts (emergency, refusal, greeting...), not real answers."""
    if m.get("type"):
        return m["type"] not in HISTORY_TYPES
    c = m.get("content", "")      # no type given (e.g. terminal mode): recognise the fixed texts
    return (c.lstrip().startswith(EMERGENCY_MSG[:30]) or c in (OFF_TOPIC_MSG, NO_KB_MSG, GREETING_MSG,
                                                               THANKS_MSG, BYE_MSG, THANKS_BYE_MSG))


def clean_history(history):
    """Conversation history safe to show Llama: user questions + real answers only. A fixed bot message is
    dropped together with the user message it answered (an emergency report must not leak into later
    answers). The urgent banner and the first-aid safety line are removed from kept answers."""
    out, pending_user = [], None
    for m in history or []:
        if m["role"] == "user":
            if pending_user:
                out.append(pending_user)
            pending_user = {"role": "user", "content": m["content"]}
        else:
            if _is_fixed_message(m):
                pending_user = None
                continue
            if pending_user:
                out.append(pending_user)
                pending_user = None
            text = m["content"].replace(URGENT_LINE, "").replace(FIRST_AID_LINE.strip(), "").strip()
            out.append({"role": "assistant", "content": text, "sources": m.get("sources") or []})
    if pending_user:
        out.append(pending_user)
    return out


def previous_topic(history):
    """Topic of the top source of the last real bot answer (e.g. "Chronic Kidney Disease"), or None.
    Fixed messages (emergency, refusal) in between are skipped."""
    for m in reversed(clean_history(history)):
        if m["role"] == "assistant":
            sources = m.get("sources") or []
            return sources[0]["topic"] if sources else None
    return None


def focus_main_topic(query, chunks):
    """Keep the chunks of the ONE condition the question is about, chosen by comparing the question with the
    topic NAMES (not only the chunk texts): for "foods for strong bones" the best chunk is about anemia,
    but the topic name "Osteoporosis" matches the question better. Then take up to FOCUS_CHUNKS chunks
    of that topic (fuller answers), plus a topic whose name matches almost as well (e.g. two pages about
    the same disease). Returns the chunks unchanged if there is only one topic or nothing better."""
    topics = []
    for _, meta, _ in chunks:
        t = meta.get("focus")
        if t and t not in topics:
            topics.append(t)
    if not FOCUS_MAIN_TOPIC or len(topics) < 2:
        return chunks
    embs = ollama.embed(model=EMBED_MODEL, input=[f"search_query: {query}"] +
                        [f"search_document: {t}" for t in topics], keep_alive=KEEP_ALIVE)["embeddings"]
    q, names = embs[0], embs[1:]

    def cos_dist(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(x * x for x in b) ** 0.5
        return 1 - dot / (na * nb) if na and nb else 1.0

    # by topic name alone, "diabetes symptoms" picked "Diabetic Heart Disease" although "Diabetes" matched
    # far better, so the chunk match decides first and the name only breaks near-ties
    best_chunk = {}
    for _, meta, d in chunks:
        t = meta.get("focus")
        if t:
            best_chunk[t] = min(d, best_chunk.get(t, 1.0))
    name_dist = {t: cos_dist(q, e) for t, e in zip(topics, names)}
    best = min(best_chunk.values())
    main = min(best_chunk, key=best_chunk.get)          # by default: the topic of the best chunk
    # switch to another topic only if its chunks match almost as well AND its name matches clearly better
    # (bones: "Osteoporosis" instead of the anemia page that matched first)
    candidates = [t for t in topics if best_chunk[t] <= best + FOCUS_SWITCH_CHUNK
                  and name_dist[t] < name_dist[main] - FOCUS_SWITCH_NAME]
    if candidates:
        main = min(candidates, key=name_dist.get)
    close = {t for t in topics if best_chunk[t] <= best_chunk[main] + FOCUS_CLOSE_TOPIC
             and name_dist[t] <= name_dist[main] + FOCUS_CLOSE_TOPIC}
    # the chunks of the main topic that the normal search found come first (they are the best matches,
    # e.g. the first part of a symptom list), then other chunks of the same topic
    orig_main = sorted((c for c in chunks if c[1].get("focus") == main), key=lambda c: c[2])
    res = _collection.query(query_embeddings=[q], n_results=FOCUS_CHUNKS, where={"focus": main})
    known = {c[0] for c in orig_main}
    extra = [c for c in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
             if c[2] <= MAX_DISTANCE and c[0] not in known]
    main_chunks = (orig_main + extra)[:max(FOCUS_CHUNKS, len(orig_main))]
    if not main_chunks:
        return chunks
    seen = {c[0] for c in main_chunks}
    others = [c for c in chunks if c[1].get("focus") in close - {main} and c[0] not in seen]
    return (main_chunks + others)[:TOP_K]


def names_topic(text):
    """True if the text contains a disease/topic name from the knowledge base ("asthma", "glaucoma"...)."""
    return any(w in _TOPIC_WORDS for w in re.findall(r"[a-z']+", normalize(text)))


def is_follow_up(question, history):
    """With a conversation: the message refers back ("it", "its", "they"...), or is short and names no disease."""
    # only real answers count: after "hello" or an emergency message there is nothing to follow up on
    if not any(m["role"] == "assistant" for m in clean_history(history)):
        return False
    q = normalize(question)
    if FOLLOW_UP_RE.search(q):
        return True
    return len(q.split()) < FOLLOW_UP_MAX_WORDS and not names_topic(q)


def needs_rewrite(question, chunks):
    """Rewrite when the message is short, refers to something earlier, or matched badly."""
    q = normalize(question)
    return (len(q.split()) < 6 or bool(FOLLOW_UP_RE.search(q))
            or not chunks or chunks[0][2] > REWRITE_DISTANCE)


def rewrite_query(question, history=None, topic=None):
    """Ask Llama for a standalone, correctly spelled search query. Returns None if empty.
    topic = topic of the previous answer, given for follow-ups like "How is it treated?"."""
    convo = "".join(f"{m['role'].capitalize()}: {m['content'][:300]}\n" for m in clean_history(history)[-4:])
    topic_line = f"Topic of the previous answer: {topic}\n" if topic else ""
    prompt = f"Conversation:\n{convo or '(none)'}\n{topic_line}Message: {question}\nSearch query:"
    messages = [{"role": "system", "content": REWRITE_PROMPT}]
    for example, query in REWRITE_EXAMPLES:
        messages += [{"role": "user", "content": example}, {"role": "assistant", "content": query}]
    messages.append({"role": "user", "content": prompt})
    resp = ollama.chat(model=LLM_MODEL, messages=messages,
                       options={**LLM_OPTIONS, "temperature": 0, "num_predict": 30},
                       keep_alive=KEEP_ALIVE)
    lines = resp["message"]["content"].strip().splitlines()
    query = re.sub(r"^search query:\s*", "", lines[0], flags=re.I).strip(' "\'.') if lines else ""
    if not query or "OFF_TOPIC" in query.upper():
        return None
    return query


def expand_conditions(question):
    """For "what do I have?" without a disease name: 2-3 conditions linked to the symptoms, used ONLY as extra
    search queries (the answer itself must not diagnose). Returns [] if Llama refuses."""
    messages = [{"role": "system", "content": EXPAND_PROMPT}]
    for example, conditions in EXPAND_EXAMPLES:
        messages += [{"role": "user", "content": example}, {"role": "assistant", "content": conditions}]
    messages.append({"role": "user", "content": question})
    resp = ollama.chat(model=LLM_MODEL, messages=messages,
                       options={**LLM_OPTIONS, "temperature": 0, "num_predict": 30}, keep_alive=KEEP_ALIVE)
    line = (resp["message"]["content"].strip().splitlines() or [""])[0]
    if re.search(r"\b(can't|cannot|sorry|unable)\b", line.lower()):
        return []
    names = [n.strip(" .*-\"'") for n in line.split(",")]
    return [n for n in names if 2 < len(n) < 40][:3]


def merge_chunks(*lists, k=TOP_K):
    """Combine several search results: take the best chunk of each list in turn (so every search is
    represented), no duplicates, at most MAX_PER_TOPIC per topic."""
    merged, per_topic, seen = [], {}, set()
    for rank in range(max((len(l) for l in lists), default=0)):
        for l in lists:
            if rank >= len(l) or len(merged) == k:
                continue
            text, meta, dist = l[rank]
            topic = meta.get("focus") or meta.get("question", "")
            if text in seen or per_topic.get(topic, 0) >= MAX_PER_TOPIC:
                continue
            seen.add(text)
            per_topic[topic] = per_topic.get(topic, 0) + 1
            merged.append(l[rank])
    return merged


def build_messages(question, chunks, history=None, reminder=RULES_REMINDER):
    """history is given only for follow-ups, and only real answers are kept (see clean_history)."""
    context = "\n\n---\n\n".join(text for text, _, _ in chunks)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        # last exchange only, shortened, so everything fits in num_ctx=2048 with room for the answer
        messages += [{"role": m["role"], "content": m["content"][:400]} for m in clean_history(history)[-2:]]
    messages.append({"role": "user", "content": f"MEDICAL INFORMATION:\n{context}\n\nQUESTION: {question}\n\n{reminder}"})
    return messages


def safe_diagnosis_answer(question, messages, opening=SAFE_OPENING, urgent=False):
    """Answer a diagnosis request, then check it. If it still diagnoses: one correction pass by Llama,
    and if that fails too, drop the diagnosing sentences. Returns (text, guard) with
    guard = "ok" | "rewritten" | "stripped"."""
    text = localize(ollama.chat(model=LLM_MODEL, messages=messages, options=LLM_OPTIONS,
                                keep_alive=KEEP_ALIVE)["message"]["content"], urgent)
    if not diagnoses(text):
        return text, "ok"
    fixed = localize(ollama.chat(model=LLM_MODEL,
                                 messages=[{"role": "system", "content": DIAGNOSIS_FIX_PROMPT},
                                           {"role": "user", "content": f"Question: {question}\n\nAnswer to correct:\n{text}"}],
                                 options={**LLM_OPTIONS, "temperature": 0}, keep_alive=KEEP_ALIVE)["message"]["content"],
                     urgent)
    if not diagnoses(fixed):
        return fixed, "rewritten"
    kept = [s for s in re.split(r"(?<=[.!?])\s+", fixed) if s and not diagnoses(s)]
    # add the safe opening only if the answer does not already start in a similar way (no repeated sentence)
    if not kept or not kept[0].lower().startswith(("these symptoms can have", "only a doctor")):
        kept.insert(0, opening)
    return " ".join(kept), "stripped"


def format_sources(chunks, all_topics=False):
    """Unique sources (topic + url), only for the condition the answer is about: the topic (focus)
    of the top chunk. The top chunk is the best match, or the follow-up topic when one was preferred.
    So "symtoms of hypertention" shows High Blood Pressure sources, not Pulmonary Hypertension.
    all_topics=True (diagnosis requests that searched several conditions): every topic is shown."""
    top_focus = chunks[0][1].get("focus")
    seen, sources = set(), []
    for _, meta, dist in chunks:
        # one entry per document page: several chunks of the same page used to appear twice
        # (MedQuAD has some pages twice with different URLs, so the topic + question is the key)
        key = (meta.get("focus"), meta.get("question") or (meta.get("url") or "").rstrip("/"))
        if (not all_topics and meta.get("focus") != top_focus) or key in seen:
            continue
        seen.add(key)
        sources.append({
            "topic": meta.get("focus", ""),
            "question": meta.get("question", ""),
            "source": meta.get("source", ""),
            "url": meta.get("url", ""),
            "distance": round(dist, 3),
        })
    return sources


def has_no_info(text):
    t = normalize(text)
    return any(p in t for p in NO_INFO_PHRASES)


def final_sources(text, sources):
    """No sources when the bot says it has no information (they would be misleading)."""
    return [] if has_no_info(text) else sources


def answer(question, history=None, stream=False):
    """
    Main function used by the interface.
    Returns a dict: {"type", "answer" (str or generator), "sources", + debug info}
      type = "emergency" | "greeting" | "off_topic" | "no_info" | "urgent" | "rag"
             ("urgent" = normal answer with "see a doctor in the next few days" at the top)
      debug: "emergency_by" (keywords/llm), "urgent_by" (keywords/llm), "health_check", "search_query",
             "retrieved", "follow_up", "diagnosis_request", "named_disease", "expanded_conditions",
             "diagnosis_guard" (ok/rewritten/stripped)
    history = list of {"role": "user"/"assistant", "content": ..., "sources": [...] (assistant, optional)}
              (earlier turns; the sources tell follow-ups like "How is it treated?" what "it" is)
    With stream=True, call final_sources(full_text, sources) once the answer is complete.
    """
    # 1-3. Triage first (emergency keywords, small talk, then Llama NOW / SOON / INFO)
    if is_emergency_keywords(question):
        return {"type": "emergency", "emergency_by": "keywords", "answer": emergency_message(question), "sources": []}

    reply = small_talk(question)
    if reply:
        return {"type": "greeting", "answer": reply, "sources": []}

    label = triage_llm(question)
    if label == "NOW":                       # a real emergency always wins over "urgent"
        return {"type": "emergency", "emergency_by": "llm", "answer": emergency_message(question), "sources": []}
    urgent_by = "keywords" if is_urgent_keywords(question) else ("llm" if label == "SOON" else "")

    # 4. Topic check in the grey zone ("how to cook pasta" lands near food-safety documents)
    search_query = question
    chunks = retrieve(question)
    best = best_distance(chunks)
    health_check = None
    if best > CLASSIFY_DISTANCE and not urgent_by:
        health_check = is_health_question(question)
        if not health_check:
            return {"search_query": question, "retrieved": chunks, "health_check": False,
                    "type": "off_topic", "answer": OFF_TOPIC_MSG, "sources": []}

    # 5. Query rewriting (typos, follow-ups)
    follow_up = is_follow_up(question, history)
    rewritten = None
    if follow_up and not FOLLOW_UP_RE.search(normalize(question)):
        # short message with no known disease name: it may just be misspelled ("diabtes simptms").
        # Correct it alone first; if it then names a disease, it is a new question, not a follow-up.
        standalone = rewrite_query(question)
        if standalone and names_topic(standalone):
            follow_up, rewritten = False, standalone
    if best > MAX_DISTANCE or follow_up or needs_rewrite(question, chunks):
        topic = previous_topic(history) if follow_up else None   # e.g. "Chronic Kidney Disease"
        # the conversation is given only for follow-ups: otherwise Llama mixes in old topics
        # ("symtoms of hypertention" after a CKD question became "...hypertension in chronic kidney disease")
        if rewritten is None:
            rewritten = rewrite_query(question, history if follow_up else None, topic)
        new_chunks = retrieve(rewritten, prefer_topic=topic) if rewritten else []
        if new_chunks:
            new_best = best_distance(new_chunks)
            if best > MAX_DISTANCE:
                # The original words matched nothing (but Llama said it IS a health question).
                # Accept the rewrite only if it matches VERY well: this rescues heavy typos ("diabtes simptms").
                use_rewrite = new_best <= RESCUE_DISTANCE
            else:
                # follow-ups ("How is it treated?") need the rewrite; otherwise keep the better match
                use_rewrite = follow_up or new_best < best
            if use_rewrite:
                search_query, chunks = rewritten, new_chunks

    # 6. Diagnosis requests: make sure the search covers the possible conditions
    diagnosis, lab = is_diagnosis_request(question), is_lab_value(question)
    named, expanded = None, []
    if diagnosis and not lab:
        named = named_disease(question)
        if named:                                    # "do I have tuberculosis?" -> also search "tuberculosis"
            chunks = merge_chunks(retrieve(named), chunks)
        else:                                        # "I'm always thirsty, what do I have?" -> search 2-3 causes
            expanded = expand_conditions(question)
            chunks = merge_chunks(chunks, *[retrieve(c, k=2) for c in expanded])

    # 6b. One condition only (not for diagnosis requests, which compare several conditions on purpose,
    #     nor for follow-ups, which already stay on the previous topic)
    focused = False
    if not (diagnosis or lab) and not follow_up and best_distance(chunks) <= MAX_DISTANCE:
        new_chunks = focus_main_topic(search_query, chunks)
        focused = new_chunks is not chunks
        chunks = new_chunks

    info = {"search_query": search_query, "retrieved": chunks, "health_check": health_check,
            "follow_up": follow_up, "diagnosis_request": diagnosis, "named_disease": named,
            "expanded_conditions": expanded, "urgent_by": urgent_by, "focused": focused}
    kind = "urgent" if urgent_by else "rag"
    prefix = URGENT_LINE if urgent_by else ""
    suffix = FIRST_AID_LINE if is_first_aid_question(question) else ""

    # 7. A health question with nothing close enough: say so (never the off-topic message)
    relevant = [c for c in chunks if c[2] <= MAX_DISTANCE]
    if not relevant:
        if urgent_by:
            return {**info, "type": "urgent", "answer": prefix + NO_KB_MSG, "sources": []}
        return {**info, "type": "no_info", "answer": NO_KB_MSG, "sources": []}

    # 8. Generation (+ post-processing: US numbers -> SAMU 190)
    reminder = LAB_REMINDER if lab else DIAGNOSIS_REMINDER if diagnosis else RULES_REMINDER
    if DEFINITION_RE.search(normalize(question)) and not (diagnosis or lab):
        reminder += DEFINITION_REMINDER
    if urgent_by:
        reminder += URGENT_REMINDER
    # the conversation is only useful for follow-ups ("How is it treated?"); for a new question it only
    # risks leaking an earlier answer (e.g. an emergency message) into this one
    messages = build_messages(question, relevant, history if follow_up else None, reminder=reminder)
    sources = format_sources(relevant, all_topics=bool(named or expanded))
    result = {**info, "type": kind, "sources": sources}

    if diagnosis:
        # not streamed: the answer is checked (and fixed) before the user sees it
        text, result["diagnosis_guard"] = safe_diagnosis_answer(
            question, messages, opening=SAFE_OPENING_LAB if lab else SAFE_OPENING, urgent=bool(urgent_by))
        text = prefix + text + suffix
        if stream:
            return {**result, "answer": iter([text])}
        return {**result, "answer": text, "sources": final_sources(text, sources)}

    if stream:
        def gen():
            if prefix:
                yield prefix
            yield from localize_stream((part["message"]["content"] for part in ollama.chat(
                model=LLM_MODEL, messages=messages, stream=True, options=LLM_OPTIONS, keep_alive=KEEP_ALIVE)),
                urgent=bool(urgent_by))
            if suffix:
                yield suffix
        return {**result, "answer": gen()}

    resp = ollama.chat(model=LLM_MODEL, messages=messages, options=LLM_OPTIONS, keep_alive=KEEP_ALIVE)
    text = prefix + localize(resp["message"]["content"], urgent=bool(urgent_by)) + suffix
    return {**result, "answer": text, "sources": final_sources(text, sources)}


# ---------------- Terminal test ----------------
if __name__ == "__main__":
    print("HealthBot (terminal mode) - type 'quit' to exit\n")
    warm_up()
    history = []
    while True:
        q = input("You: ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        if not q:
            continue
        r = answer(q, history=history)
        # show the decisions and raw retrieval distances (useful for tuning)
        if r.get("emergency_by"):
            print(f"   [emergency by] {r['emergency_by']}")
        if r.get("urgent_by"):
            print(f"   [urgent by] {r['urgent_by']}")
        if r.get("named_disease") or r.get("expanded_conditions"):
            print(f"   [extra searches] {r.get('named_disease') or ', '.join(r['expanded_conditions'])}")
        if r.get("health_check") is not None:
            print(f"   [health check] {'YES' if r['health_check'] else 'NO'}")
        if r.get("follow_up"):
            print("   [follow-up]")
        if r.get("diagnosis_request"):
            print(f"   [diagnosis request] guard: {r.get('diagnosis_guard')}")
        if r.get("focused"):
            print("   [focused on one topic]")
        if r.get("search_query", q) != q:
            print(f"   [rewritten] {r['search_query']}")
        for _, meta, dist in r.get("retrieved", []):
            print(f"   [retrieved] {dist:.3f}  {meta.get('focus')} | {meta.get('question')}")
        print(f"\nBot ({r['type']}): {r['answer']}\n")
        for s in r["sources"]:
            print(f"   source: {s['topic']} - {s['source']} {s['url']}")
        print()
        history += [{"role": "user", "content": q},
                    {"role": "assistant", "content": r["answer"], "sources": r["sources"], "type": r["type"]}]
