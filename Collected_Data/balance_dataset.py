import csv
import random
import os
import shutil

def balance_and_shuffle():
    input_file = r"g:\Final_year_project_ysf\Collected_Data\backup\dataset.csv"
    output_file = r"g:\Final_year_project_ysf\Collected_Data\dataset.csv"
    
    rows_by_label = {}
    
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    # skip header
    header = lines[0].strip()
    data_lines = lines[1:]
    
    parsed_rows = []
    
    for line in data_lines:
        line = line.strip()
        if not line:
            continue
            
        try:
            front, label = line.rsplit(',', 1)
            row_id, text = front.split(',', 1)
            
            label = label.strip()
            text = text.strip()
            
            if text.startswith('"') and text.endswith('"'):
                text = text[1:-1]
                
            parsed_rows.append({'text': text, 'label': label})
            
            if label not in rows_by_label:
                rows_by_label[label] = []
            rows_by_label[label].append({'text': text, 'label': label})
        except ValueError:
            print(f"Skipping malformed line: {line}")
            
    if '' in rows_by_label:
        del rows_by_label['']
        
    print(f"Loaded {sum(len(v) for v in rows_by_label.values())} rows.")
    
    max_count = max(len(rows) for rows in rows_by_label.values())
    print(f"Target count per class: {max_count}")
    
    balanced_rows = []
    
    for lbl, rows in rows_by_label.items():
        count = len(rows)
        print(f"Class {lbl} has {count} rows. Adding {max_count - count} rows.")
        
        balanced_rows.extend(rows)
        
        if count < max_count:
            duplicates = random.choices(rows, k=(max_count - count))
            balanced_rows.extend(duplicates)
            
    random.shuffle(balanced_rows)
    
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'text', 'label'])
        
        for i, row in enumerate(balanced_rows, start=1):
            writer.writerow([i, row['text'], row['label']])
            
    print(f"Successfully balanced and shuffled the dataset. Total rows: {len(balanced_rows)}")

if __name__ == "__main__":
    random.seed(42)
    balance_and_shuffle()
