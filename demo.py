"""Demo: three questions showing pass, self-correction, and abstention."""
from rag import SelfCorrectingRAG, evaluate

rag = SelfCorrectingRAG()
for q in ["How many days of paid time off do employees receive?",
          "I forgot my login, what do I do?",
          "What is the company policy on cryptocurrency trading?"]:
    r = rag.ask(q)
    print(f"\nQ: {q}")
    for line in r.trace: print("  " + line)
    print("  ANSWER:", r.answer if not r.abstained else "(abstained — no supported answer)")

m = evaluate(rag)
print("\nEval:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items() if k != "rows"})
