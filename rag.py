"""Self-correcting agentic RAG (offline, stdlib only).

Pipeline: retrieve -> draft cited answer -> citation/support checker ->
if unsupported, rewrite query and re-retrieve, or abstain. Max iterations,
full trace log.

The default generator is an OFFLINE EXTRACTIVE baseline: it copies sentences
from retrieved documents. It is NOT an LLM. A real LLM can be plugged in via
the Generator protocol (any callable(question, docs) -> list[Claim]).
"""
from __future__ import annotations
import math, re
from collections import Counter
from dataclasses import dataclass, field

STOP = set("a an the is are do does how what when where who can i to of for in on and or my me it".split())
SYNONYMS = {  # query rewrite map: user wording -> corpus wording
    "time off": "paid time off pto vacation days",
    "holiday": "paid time off pto",
    "log in": "password reset sign in credentials",
    "login": "password reset sign in credentials",
    "forgot": "password reset",
    "remote access": "vpn remote network",
    "work from home": "vpn remote network",
    "money back": "expense reimbursement receipts",
    "refund": "expense reimbursement",
    "new laptop": "hardware request equipment",
    "computer": "hardware equipment laptop",
    "sick": "sick leave medical",
    "pay": "salary payroll pay date",
    "wages": "salary payroll",
}

@dataclass
class Doc:
    id: str; title: str; text: str
    @property
    def sentences(self): return [s.strip() for s in re.split(r"(?<=[.!?])\s+", self.text) if s.strip()]

CORPUS = [
    Doc("pto", "Paid Time Off", "Employees receive 20 days of paid time off PTO per year. PTO requests must be submitted at least 5 business days in advance. Unused PTO up to 5 days rolls over to the next year."),
    Doc("password", "Password Reset", "To reset your password, open the sign in page and choose forgot password. Password reset links expire after 30 minutes. Passwords must be at least 14 characters long."),
    Doc("vpn", "VPN Remote Access", "The company VPN provides remote network access for employees. VPN access requires multi factor authentication. Disconnect the VPN when you finish remote work."),
    Doc("expense", "Expense Reimbursement", "Expense reimbursement requires itemised receipts for amounts over 25 dollars. Reimbursement claims must be filed within 30 days of purchase. Approved expenses are paid in the next payroll cycle."),
    Doc("hardware", "Hardware Requests", "Hardware requests for a laptop or equipment go through the IT service desk. Standard laptop replacement happens every 4 years. Broken equipment should be reported within 2 business days."),
    Doc("sick", "Sick Leave", "Sick leave provides 10 days per year for medical illness. A medical certificate is required for sick leave longer than 3 consecutive days. Notify your manager before 9am on a sick day."),
    Doc("payroll", "Payroll", "Salary payroll is paid on the last business day of each month. Pay slips are available in the HR portal after the pay date. Payroll changes must be submitted by the 15th of the month."),
    Doc("onboarding", "Onboarding", "New employees complete onboarding training in their first week. Every new hire is assigned a buddy for the first 90 days. Onboarding paperwork must be signed before the start date."),
    Doc("security", "Security Policy", "Employees must lock their screen when leaving their desk. Report phishing emails to the security team immediately. Customer data must never be copied to personal devices."),
    Doc("meetings", "Meeting Policy", "Meetings should have an agenda shared at least one day ahead. Default meeting length is 25 minutes. Decisions must be recorded in the meeting notes."),
]

def tokens(text):
    out=[]
    for t in re.findall(r"[a-z0-9]+", text.lower()):
        if t in STOP: continue
        if len(t)>3 and t.endswith("s"): t=t[:-1]  # crude plural stemming
        out.append(t)
    return out

class TFIDFIndex:
    """TF-IDF cosine retrieval implemented from scratch."""
    def __init__(self, docs):
        self.docs = docs
        self.df = Counter()
        self.tf = []
        for d in docs:
            c = Counter(tokens(d.title + " " + d.text)); self.tf.append(c)
            for t in c: self.df[t] += 1
        n = len(docs)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in self.df.items()}
        self.vecs = [self._vec(c) for c in self.tf]
    def _vec(self, counter):
        v = {t: c * self.idf.get(t, 1.0) for t, c in counter.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}
    def search(self, query, k=3):
        qv = self._vec(Counter(tokens(query)))
        scored = []
        for doc, vec in zip(self.docs, self.vecs):
            score = sum(qv.get(t, 0) * w for t, w in vec.items())
            if score > 0: scored.append((score, doc))
        return sorted(scored, key=lambda x: -x[0])[:k]

@dataclass
class Claim:
    text: str; doc_id: str

def extractive_generator(question, scored_docs):
    """Offline extractive baseline (NOT an LLM): pick best-matching sentences."""
    q = set(tokens(question)); claims = []
    for score, doc in scored_docs:
        best = max(doc.sentences, key=lambda s: len(q & set(tokens(s))), default=None)
        if best and len(q & set(tokens(best))) >= 2:
            claims.append(Claim(best, doc.id))
        if len(claims) == 1: break
    return claims

def check_support(question, claims, corpus_by_id, min_coverage=0.34):
    """Verify every claim is verbatim-supported by its cited doc and that the
    claims together cover enough of the question's content terms."""
    if not claims: return False, "no claims drafted"
    for c in claims:
        doc = corpus_by_id.get(c.doc_id)
        if doc is None or c.text not in doc.text:
            return False, f"claim not found verbatim in cited doc {c.doc_id}"
    q = set(tokens(question))
    covered = set()
    for c in claims: covered |= (q & set(tokens(c.text)))
    coverage = len(covered) / len(q) if q else 0
    if coverage < min_coverage:
        return False, f"term coverage {coverage:.2f} < {min_coverage}"
    return True, f"all claims verbatim-supported, coverage {coverage:.2f}"

def rewrite_query(query):
    q = query.lower(); extra = []
    for phrase, expansion in SYNONYMS.items():
        if phrase in q: extra.append(expansion)
    return (query + " " + " ".join(extra)).strip() if extra else query

@dataclass
class Result:
    question: str; answer: str | None; citations: list; abstained: bool
    iterations: int; trace: list = field(default_factory=list)

class SelfCorrectingRAG:
    def __init__(self, docs=CORPUS, generator=extractive_generator, max_iterations=3, k=3):
        self.index = TFIDFIndex(docs); self.by_id = {d.id: d for d in docs}
        self.generator = generator; self.max_iterations = max_iterations; self.k = k
    def ask(self, question):
        trace, query = [], question
        for it in range(1, self.max_iterations + 1):
            hits = self.index.search(query, self.k)
            trace.append(f"iter {it}: query={query!r} retrieved={[d.id for _, d in hits]}")
            claims = self.generator(query, hits)
            ok, reason = check_support(query, claims, self.by_id)
            trace.append(f"iter {it}: checker {'PASS' if ok else 'FAIL'} ({reason})")
            if ok:
                answer = " ".join(f"{c.text} [{c.doc_id}]" for c in claims)
                return Result(question, answer, [c.doc_id for c in claims], False, it, trace)
            rewritten = rewrite_query(query)
            if rewritten == query:
                trace.append(f"iter {it}: no rewrite available -> abstain")
                break
            query = rewritten
            trace.append(f"iter {it}: rewrote query -> {query!r}")
        return Result(question, None, [], True, it, trace)

# ---- evaluation set: (question, expected_doc_id or None if must abstain) ----
EVAL_SET = [
    ("How many days of paid time off do employees receive?", "pto"),
    ("How far in advance must PTO requests be submitted?", "pto"),
    ("How do I reset my password?", "password"),
    ("How long are password reset links valid?", "password"),
    ("Does VPN access require multi factor authentication?", "vpn"),
    ("What receipts are needed for expense reimbursement?", "expense"),
    ("When must reimbursement claims be filed?", "expense"),
    ("How often is a standard laptop replaced?", "hardware"),
    ("How many sick leave days are provided per year?", "sick"),
    ("When is salary payroll paid?", "payroll"),
    ("I need time off, how many days do I get?", "pto"),
    ("I forgot my login, what do I do?", "password"),
    ("How do I get remote access to work from home?", "vpn"),
    ("How do I get money back for expenses?", "expense"),
    ("When do I get a new computer?", "hardware"),
    ("What is the company policy on cryptocurrency trading?", None),
    ("How do I book a flight to Mars?", None),
    ("What is the recipe for chocolate cake?", None),
]

def evaluate(rag=None):
    rag = rag or SelfCorrectingRAG()
    answered = supported = abstain_ok = abstain_total = correct_doc = total_iters = 0
    rows = []
    for q, expected in EVAL_SET:
        r = rag.ask(q); total_iters += r.iterations
        if expected is None:
            abstain_total += 1; ok = r.abstained; abstain_ok += ok
        else:
            answered += (not r.abstained)
            ok = (not r.abstained) and expected in r.citations
            correct_doc += ok; supported += (not r.abstained)
        rows.append((q, expected, r.citations, r.abstained, r.iterations, ok))
    n = len(EVAL_SET); answerable = n - abstain_total
    return {
        "questions": n, "answerable": answerable,
        "answered_rate": answered / answerable if answerable else 0,
        "correct_citation_rate": correct_doc / answerable if answerable else 0,
        "abstention_correctness": abstain_ok / abstain_total if abstain_total else 0,
        "mean_iterations": total_iters / n,
        "rows": rows,
    }

if __name__ == "__main__":
    m = evaluate()
    for q, exp, cites, abst, iters, ok in m["rows"]:
        print(f"{'OK ' if ok else 'MISS'} iters={iters} cites={cites} abstained={abst}  {q}")
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items() if k != "rows"})
