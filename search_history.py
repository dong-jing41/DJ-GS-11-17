import json
import os

history_file = r'C:\Users\Administrator\.claude\projects\C--Users-Administrator\4ebf83ff-63cb-464f-920a-7a148cc49844.jsonl'

with open(history_file, 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        line_lower = line.lower()
        if 'knn' in line_lower or 'distcuda' in line_lower:
            try:
                data = json.loads(line)
                content = str(data.get('content', ''))
                if content and len(content) > 10:
                    # Find the relevant part
                    idx = content.lower().find('knn')
                    if idx == -1:
                        idx = content.lower().find('distcuda')
                    if idx != -1:
                        start = max(0, idx - 100)
                        end = min(len(content), idx + 200)
                        print(f"Line {i}: ...{content[start:end]}...")
                        print("-" * 80)
            except Exception as e:
                pass
