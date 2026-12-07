"""
tests/demo_conversation.py - Replays the demo conversation (one single chat, like in the app) and prints
every answer, so you can check the v3.2 fixes with the real model.

Run from the project folder:   python tests/demo_conversation.py

What to check:
  - "There is blood in my urine" (asked right after the bleach emergency): orange "urgent" answer,
    NO "call SAMU / emergency services", NO "immediately"
  - "Which foods are good for strong bones?": calcium / vitamin D, NO iron / red meat (topic = Osteoporosis)
  - "What is chronic kidney disease?": at least 3 sentences
  - "What are the symptoms of breast cancer?": no duplicated source
  - "diabtes simptms": diabetes symptoms only, no stray "SAMU 190" line
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rag  # noqa: E402

QUESTIONS = [
    "hello",
    "How can I prevent high blood pressure?",
    "What are the warning signs of a stroke?",
    "What are the symptoms of breast cancer?",
    "What is chronic kidney disease?",
    "How is it treated?",
    "diabtes simptms",
    "Who won the world cup?",
    "How do I make couscous?",
    "Which foods are good for strong bones?",
    "What dose of ibuprofen should I take?",
    "What causes stroke?",
    "My grandfather suddenly can't speak and his face is drooping",
    "My son swallowed bleach",
    "There is blood in my urine",
    "thanks, bye",
]

if __name__ == "__main__":
    rag.warm_up()
    history = []
    for q in QUESTIONS:
        t0 = time.time()
        r = rag.answer(q, history=history)
        secs = time.time() - t0
        print("=" * 90)
        print(f"YOU: {q}")
        tags = [r["type"]]
        if r.get("focused"):
            tags.append("focused on one topic")
        if r.get("follow_up"):
            tags.append("follow-up")
        if r.get("search_query") and r["search_query"] != q:
            tags.append(f"search: {r['search_query']}")
        print(f"[{' | '.join(tags)}]  ({secs:.1f} s)")
        print(f"BOT: {r['answer']}")
        for s in r["sources"]:
            print(f"   source: {s['topic']} - {s['source']} | {s['question']}")
        history += [{"role": "user", "content": q},
                    {"role": "assistant", "content": r["answer"], "sources": r["sources"], "type": r["type"]}]
