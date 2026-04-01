import os
import re

data_dir = os.path.dirname(__file__)
input_path = os.path.join(data_dir, 'input.txt')
output_path = os.path.join(data_dir, 'qa_input.txt')

with open(input_path, 'r', encoding='utf-8') as f:
    text = f.read()

# Try to find all the Markdown headers and text under them
sections = re.split(r'\n##? ', '\n' + text)

qa_pairs = []

for section in sections:
    if not section.strip():
        continue
    
    parts = section.split('\n', 1)
    if len(parts) == 1:
        continue
    
    header = parts[0].strip()
    content = parts[1].strip()
    
    # Ignore bad headers
    if len(header) < 3 or len(content) < 50:
        continue
    
    # Split content into paragraphs so answers aren't 10 pages long
    paragraphs = re.split(r'\n\s*\n', content)
    
    for i, para in enumerate(paragraphs):
        para = para.strip()
        if len(para) < 30: # Ignore tiny sentences
            continue
            
        # We vary the question slightly based on paragraph index
        if i == 0:
            question = f"What is {header}?"
        elif i == 1:
            question = f"Can you tell me more about {header}?"
        elif i == 2:
            question = f"Provide additional details on {header}."
        else:
            question = f"Explain the context of {header}."
            
        qa_pairs.append(f"Question: {question}\nAnswer: {para}\n")

print(f"Generated {len(qa_pairs)} Q&A pairs!")

# Write the new Supervised Fine-Tuning dataset
with open(output_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(qa_pairs))

print(f"Successfully saved to {output_path}")
