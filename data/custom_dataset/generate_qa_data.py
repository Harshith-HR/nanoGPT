import os
import re

data_dir = os.path.dirname(__file__)
input_path = os.path.join(data_dir, 'input.txt')
output_path = os.path.join(data_dir, 'qa_input.txt')

with open(input_path, 'r', encoding='utf-8') as f:
    text = f.read()

def clean_paragraph(para):
    # Remove LaTeX math expressions
    para = re.sub(r'\$.*?\$', '', para)
    para = re.sub(r'\\\w+\{[^}]*\}', '', para)
    para = re.sub(r'\\\w+', '', para)
    para = re.sub(r'\{[^}]*\}', '', para)
    # Remove Wikipedia citation markers like [1], [citation needed]
    para = re.sub(r'\[[\w\s,;]+\]', '', para)
    # Remove markdown bold/italic stars
    para = re.sub(r'\*+', '', para)
    # Collapse multiple spaces
    para = re.sub(r'  +', ' ', para)
    return para.strip()

# Split into sections by Markdown headers
sections = re.split(r'\n##? ', '\n' + text)

qa_pairs = []

question_templates = [
    "What is {}?",
    "Explain {}.",
    "Can you describe {}?",
    "How does {} work?",
    "What do you know about {}?",
    "Give me an overview of {}.",
    "Describe {} in detail.",
]

# Use a clear end-of-answer token so the model knows when to stop
END_TOKEN = "<|endofanswer|>"

for section in sections:
    if not section.strip():
        continue

    parts = section.split('\n', 1)
    if len(parts) == 1:
        continue

    header = parts[0].strip()
    content = parts[1].strip()

    if len(header) < 3 or len(content) < 80:
        continue

    paragraphs = re.split(r'\n\s*\n', content)

    for i, para in enumerate(paragraphs):
        para = clean_paragraph(para)

        if len(para) < 60:
            continue

        # Skip paragraphs that still contain heavy math or code
        if para.count('\\') > 2 or para.count('{') > 2:
            continue

        # Cap answer length to ~400 characters for clean, concise training examples
        if len(para) > 400:
            para = para[:400].rsplit(' ', 1)[0] + '.'

        question = question_templates[i % len(question_templates)].format(header)

        # Add the END_TOKEN after each answer so the model learns where to stop
        qa_pairs.append(f"Question: {question}\nAnswer: {para} {END_TOKEN}\n")

print(f"Generated {len(qa_pairs)} clean Q&A pairs!")

with open(output_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(qa_pairs))

print(f"Successfully saved to {output_path}")
