from rag_engine import generate_answer

questions = [
    "What file formats do you support?",
    "How much does a character model cost?",
    "What's your turnaround time?"
]

print("\n" + "="*60)
print("TESTING CHATBOT")
print("="*60 + "\n")

for q in questions:
    print(f"Q: {q}")
    answer = generate_answer(q)
    print(f"A: {answer['response']}")
    print(f"   (Used {answer['sources_count']} sources)\n")