"""
dataset.py
----------
Synthetic structured dataset generator for the Task-Planner Model.

Every sample is an (input_text, output_json) pair.
The model learns: natural-language → structured JSON plan.

JSON schemas
------------
Single-step task:
  {"intent":"task","tool":"math","action":"add","args":[5,10]}

Parallel multi-step task:
  {"intent":"task","execution":"parallel","steps":[
    {"id":"s1","tool":"math","action":"add","args":[5,10],"output":"r1"},
    {"id":"s2","tool":"datetime","action":"date","args":[],"output":"r2"}
  ]}

Chat:
  {"intent":"chat"}
"""

from __future__ import annotations

import json
import math
import random
from typing import List, Tuple

Sample = Tuple[str, str]   # (input_text, output_json_string)


# ──────────────────────────────────────────────────────────────────────────────
# Number helpers
# ──────────────────────────────────────────────────────────────────────────────

_WORDS = {
    0:"zero",1:"one",2:"two",3:"three",4:"four",5:"five",6:"six",
    7:"seven",8:"eight",9:"nine",10:"ten",11:"eleven",12:"twelve",
    15:"fifteen",16:"sixteen",20:"twenty",25:"twenty five",
    50:"fifty",100:"one hundred",
}

def _rn(lo=1, hi=100) -> int:
    return random.randint(lo, hi)

def _rnf(lo=1.0, hi=10.0) -> float:
    return round(random.uniform(lo, hi), 1)

def _numstr(n) -> str:
    """Return digit or word form randomly."""
    if isinstance(n, float) or n not in _WORDS:
        return str(n)
    return random.choice([str(n), _WORDS[n]])

def _j(obj) -> str:
    return json.dumps(obj, separators=(",", ":"))


# ──────────────────────────────────────────────────────────────────────────────
# CHAT samples
# ──────────────────────────────────────────────────────────────────────────────

_CHAT_INPUTS = [
    "hello","hi","hey there","good morning","good afternoon","good evening",
    "how are you","how are you doing","how do you do","what's up","sup",
    "who are you","what are you","tell me about yourself","what can you do",
    "thanks","thank you","thanks a lot","much appreciated","great job",
    "goodbye","bye","see you","see you later","take care","have a good day",
    "nice to meet you","pleased to meet you","it's a pleasure",
    "can you help me","i need help","help","i need assistance",
    "what's your name","do you have a name","are you a robot","are you an ai",
    "interesting","cool","amazing","wow","okay","alright","sure","okay got it",
    "i don't understand","can you repeat that","what do you mean",
    "please explain","could you clarify","tell me more",
    "yes","no","maybe","not sure","i think so","probably","definitely",
    "good morning how are you today","hi there nice to meet you",
    "hello i need some help today","hey can you assist me",
]

def gen_chat(n: int) -> List[Sample]:
    out = []
    target = _j({"intent": "chat"})
    pool = _CHAT_INPUTS * (n // len(_CHAT_INPUTS) + 1)
    random.shuffle(pool)
    for text in pool[:n]:
        out.append((text, target))
    return out


# ──────────────────────────────────────────────────────────────────────────────
# MATH samples
# ──────────────────────────────────────────────────────────────────────────────

def _math_sample(action: str) -> Sample:
    if action == "add":
        a, b = _rn(), _rn()
        tmpl = random.choice([
            f"add {_numstr(a)} and {_numstr(b)}",
            f"what is {_numstr(a)} plus {_numstr(b)}",
            f"sum of {_numstr(a)} and {_numstr(b)}",
            f"{a} + {b}",
            f"calculate {a} plus {b}",
            f"give me the sum of {a} and {b}",
            f"find the total of {_numstr(a)} and {_numstr(b)}",
            f"add together {_numstr(a)} and {_numstr(b)}",
            f"what does {a} plus {b} equal",
            f"tell me {a} + {b}",
        ])
        return tmpl, _j({"intent":"task","tool":"math","action":"add","args":[a,b]})

    if action == "subtract":
        a, b = _rn(10,200), _rn(1,50)
        tmpl = random.choice([
            f"subtract {_numstr(b)} from {_numstr(a)}",
            f"what is {a} minus {b}",
            f"{a} - {b}",
            f"take {_numstr(b)} away from {_numstr(a)}",
            f"difference between {a} and {b}",
            f"calculate {a} minus {b}",
            f"how much is {a} take away {b}",
        ])
        return tmpl, _j({"intent":"task","tool":"math","action":"subtract","args":[a,b]})

    if action == "multiply":
        a, b = _rn(2,20), _rn(2,20)
        tmpl = random.choice([
            f"multiply {_numstr(a)} by {_numstr(b)}",
            f"what is {a} times {b}",
            f"{a} * {b}",
            f"product of {_numstr(a)} and {_numstr(b)}",
            f"calculate {a} multiplied by {b}",
            f"what does {_numstr(a)} times {_numstr(b)} give",
            f"{a} x {b}",
            f"find the product of {a} and {b}",
        ])
        return tmpl, _j({"intent":"task","tool":"math","action":"multiply","args":[a,b]})

    if action == "divide":
        b = _rn(2, 12)
        a = b * _rn(2, 10)
        tmpl = random.choice([
            f"divide {_numstr(a)} by {_numstr(b)}",
            f"what is {a} divided by {b}",
            f"{a} / {b}",
            f"calculate {a} over {b}",
            f"quotient of {a} and {b}",
            f"how many times does {b} go into {a}",
        ])
        return tmpl, _j({"intent":"task","tool":"math","action":"divide","args":[a,b]})

    if action == "power":
        base, exp = _rn(2, 10), _rn(2, 5)
        tmpl = random.choice([
            f"{base} to the power of {exp}",
            f"what is {base} raised to {exp}",
            f"{base}^{exp}",
            f"calculate {base} to the {exp}",
            f"find {base} exponent {exp}",
            f"what is {base} to the power {exp}",
        ])
        return tmpl, _j({"intent":"task","tool":"math","action":"power","args":[base,exp]})

    if action == "sqrt":
        n = random.choice([4,9,16,25,36,49,64,81,100,121,144,169,196,225])
        tmpl = random.choice([
            f"square root of {n}",
            f"what is the square root of {n}",
            f"sqrt of {n}",
            f"calculate square root of {n}",
            f"find sqrt {n}",
            f"√{n}",
        ])
        return tmpl, _j({"intent":"task","tool":"math","action":"sqrt","args":[n]})

    if action == "factorial":
        n = _rn(1, 10)
        tmpl = random.choice([
            f"factorial of {_numstr(n)}",
            f"what is {n} factorial",
            f"{n}!",
            f"calculate factorial of {n}",
            f"find {n}!",
        ])
        return tmpl, _j({"intent":"task","tool":"math","action":"factorial","args":[n]})

    if action == "modulo":
        b = _rn(2, 12)
        a = _rn(b+1, 100)
        tmpl = random.choice([
            f"what is {a} modulo {b}",
            f"{a} mod {b}",
            f"remainder of {a} divided by {b}",
            f"calculate {a} modulo {b}",
        ])
        return tmpl, _j({"intent":"task","tool":"math","action":"modulo","args":[a,b]})

    if action == "abs":
        n = _rn(-100, -1)
        tmpl = random.choice([
            f"absolute value of {n}",
            f"abs of {n}",
            f"what is |{n}|",
            f"find the absolute value of {n}",
        ])
        return tmpl, _j({"intent":"task","tool":"math","action":"abs","args":[n]})

    if action == "round":
        n = round(random.uniform(1.0, 100.0), 4)
        d = random.choice([0, 1, 2])
        tmpl = random.choice([
            f"round {n} to {d} decimal places",
            f"round {n} to {d} decimals",
            f"what is {n} rounded to {d} decimal places",
        ])
        return tmpl, _j({"intent":"task","tool":"math","action":"round","args":[n,d]})

    # calculate (expression)
    a, b = _rn(1,20), _rn(1,20)
    op = random.choice(["+","-","*"])
    expr = f"{a}{op}{b}"
    tmpl = random.choice([
        f"calculate {expr}",
        f"evaluate {expr}",
        f"compute {expr}",
        f"what is {expr}",
    ])
    return tmpl, _j({"intent":"task","tool":"math","action":"calculate","args":[expr]})


def gen_math(n: int) -> List[Sample]:
    actions = ["add","subtract","multiply","divide","power",
               "sqrt","factorial","modulo","abs","round","calculate"]
    out = []
    for _ in range(n):
        out.append(_math_sample(random.choice(actions)))
    return out


# ──────────────────────────────────────────────────────────────────────────────
# DATETIME samples
# ──────────────────────────────────────────────────────────────────────────────

def _dt_sample() -> Sample:
    action = random.choice([
        "date","date","date","time","time","datetime",
        "day_of_week","day_of_week","timestamp",
    ])
    if action == "date":
        t = random.choice([
            "what is today's date","what's today's date",
            "tell me the date","current date","what date is it today",
            "give me today's date","what is the date today",
            "show me today's date","date please","what day is today",
        ])
    elif action == "time":
        t = random.choice([
            "what time is it","current time","tell me the time",
            "what is the time now","give me the current time",
            "show me the time","what is the time","time please",
        ])
    elif action == "datetime":
        t = random.choice([
            "what is the current date and time","date and time please",
            "give me date and time","current datetime",
            "show me the date and time right now",
        ])
    elif action == "day_of_week":
        t = random.choice([
            "what day of the week is it","what day is it today",
            "which day is today","tell me the day","what day is today",
            "what day of the week is today",
        ])
    elif action == "timestamp":
        t = random.choice([
            "give me the unix timestamp","current timestamp",
            "what is the epoch time","unix time now","timestamp please",
        ])
    else:
        t = "date and time"
    return t, _j({"intent":"task","tool":"datetime","action":action,"args":[]})


def gen_datetime(n: int) -> List[Sample]:
    return [_dt_sample() for _ in range(n)]


# ──────────────────────────────────────────────────────────────────────────────
# TEXT samples
# ──────────────────────────────────────────────────────────────────────────────

_SAMPLE_TEXTS = [
    "the quick brown fox jumps over the lazy dog",
    "artificial intelligence is transforming the world",
    "python is a powerful programming language",
    "the weather today is sunny and warm",
    "machine learning models require large datasets",
    "hello world this is a test sentence",
    "the agent processes natural language requests",
]

def _text_sample() -> Sample:
    action = random.choice([
        "word_count","char_count","uppercase","lowercase",
        "title_case","reverse","summarize","echo",
    ])
    text = random.choice(_SAMPLE_TEXTS)
    if action == "word_count":
        t = random.choice([
            f"count the words in: {text}",
            f"how many words are in: {text}",
            f"word count of: {text}",
        ])
    elif action == "char_count":
        t = random.choice([
            f"how many characters in: {text}",
            f"character count of: {text}",
            f"count characters in: {text}",
        ])
    elif action == "uppercase":
        t = random.choice([
            f"convert to uppercase: {text}",
            f"make uppercase: {text}",
            f"uppercase this: {text}",
        ])
    elif action == "lowercase":
        t = random.choice([
            f"convert to lowercase: {text}",
            f"make lowercase: {text}",
            f"lowercase this: {text}",
        ])
    elif action == "title_case":
        t = random.choice([
            f"convert to title case: {text}",
            f"title case this: {text}",
        ])
    elif action == "reverse":
        t = random.choice([
            f"reverse the string: {text}",
            f"reverse this text: {text}",
        ])
    elif action == "summarize":
        t = random.choice([
            f"summarize this: {text}",
            f"give me a summary of: {text}",
        ])
    else:  # echo
        t = random.choice([
            f"echo: {text}",
            f"repeat back: {text}",
        ])
    return t, _j({"intent":"task","tool":"text","action":action,"args":[text]})


def gen_text(n: int) -> List[Sample]:
    return [_text_sample() for _ in range(n)]


# ──────────────────────────────────────────────────────────────────────────────
# PARALLEL multi-step samples
# ──────────────────────────────────────────────────────────────────────────────

def _parallel_sample() -> Sample:
    combo = random.choice([
        "math+datetime", "math+math", "datetime+text", "math+text",
    ])

    if combo == "math+datetime":
        a, b = _rn(), _rn()
        math_action = random.choice(["add","multiply","subtract"])
        dt_action   = random.choice(["date","time","day_of_week"])
        sep = random.choice(["and then","and also","and","then"])
        t = random.choice([
            f"{math_action} {a} and {b} {sep} tell me the {dt_action}",
            f"what is {a} {'plus' if math_action=='add' else math_action} {b} {sep} what is the {dt_action}",
            f"calculate {a} {math_action} {b} {sep} give me the {dt_action}",
        ])
        plan = {
            "intent": "task", "execution": "parallel",
            "steps": [
                {"id":"s1","tool":"math","action":math_action,"args":[a,b],"output":"r1"},
                {"id":"s2","tool":"datetime","action":dt_action,"args":[],"output":"r2"},
            ]
        }

    elif combo == "math+math":
        a, b = _rn(), _rn()
        c, d = _rn(), _rn()
        sep = random.choice(["and also","and","plus"])
        t = f"add {a} and {b} {sep} multiply {c} by {d}"
        plan = {
            "intent": "task", "execution": "parallel",
            "steps": [
                {"id":"s1","tool":"math","action":"add","args":[a,b],"output":"r1"},
                {"id":"s2","tool":"math","action":"multiply","args":[c,d],"output":"r2"},
            ]
        }

    elif combo == "datetime+text":
        text = random.choice(_SAMPLE_TEXTS)
        sep = random.choice(["and","and also","then"])
        t = f"tell me today's date {sep} count words in: {text}"
        plan = {
            "intent": "task", "execution": "parallel",
            "steps": [
                {"id":"s1","tool":"datetime","action":"date","args":[],"output":"r1"},
                {"id":"s2","tool":"text","action":"word_count","args":[text],"output":"r2"},
            ]
        }

    else:  # math+text
        a, b = _rn(), _rn()
        text = random.choice(_SAMPLE_TEXTS)
        sep = random.choice(["and","and also"])
        t = f"add {a} and {b} {sep} uppercase: {text}"
        plan = {
            "intent": "task", "execution": "parallel",
            "steps": [
                {"id":"s1","tool":"math","action":"add","args":[a,b],"output":"r1"},
                {"id":"s2","tool":"text","action":"uppercase","args":[text],"output":"r2"},
            ]
        }

    return t, _j(plan)


def gen_parallel(n: int) -> List[Sample]:
    return [_parallel_sample() for _ in range(n)]


# ──────────────────────────────────────────────────────────────────────────────
# MEMORY / context-aware samples
# ──────────────────────────────────────────────────────────────────────────────

_MEMORY_INPUTS = [
    "what was my last result",
    "show me the previous result",
    "what did you calculate last time",
    "remind me what we got",
    "what was the last answer",
    "recall the last computation",
    "what was the previous answer",
]

def gen_memory(n: int) -> List[Sample]:
    target = _j({"intent":"memory","action":"recall_last"})
    pool = _MEMORY_INPUTS * (n // len(_MEMORY_INPUTS) + 1)
    return [(random.choice(_MEMORY_INPUTS), target) for _ in range(n)]


# ──────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ──────────────────────────────────────────────────────────────────────────────

def generate_dataset(total: int = 60_000) -> List[Sample]:
    """
    Generate a balanced synthetic dataset of (input, json_output) pairs.

    Distribution
    ------------
    chat        : 20 %
    math        : 35 %
    datetime    : 15 %
    text        : 15 %
    parallel    : 10 %
    memory      :  5 %
    """
    counts = {
        "chat":     int(total * 0.20),
        "math":     int(total * 0.35),
        "datetime": int(total * 0.15),
        "text":     int(total * 0.15),
        "parallel": int(total * 0.10),
        "memory":   int(total * 0.05),
    }
    samples: List[Sample] = []
    samples += gen_chat(counts["chat"])
    samples += gen_math(counts["math"])
    samples += gen_datetime(counts["datetime"])
    samples += gen_text(counts["text"])
    samples += gen_parallel(counts["parallel"])
    samples += gen_memory(counts["memory"])
    random.shuffle(samples)
    return samples
