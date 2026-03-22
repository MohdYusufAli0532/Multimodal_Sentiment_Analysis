import csv
import re

def analyze_data():
    csv_file = r"g:\Final_year_project_ysf\Collected_Data\dataset.csv"
    
    emotion_counts = {
        '0': 0, # Sadness
        '1': 0, # Joy
        '2': 0, # Love
        '3': 0, # Anger
        '4': 0, # Fear
        '5': 0  # Surprise
    }
    
    has_english = 0
    no_english = 0
    
    # regex for at least one english alphabet
    english_regex = re.compile(r'[A-Za-z]')

    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = (row.get('label') or '').strip()
            if label in emotion_counts:
                emotion_counts[label] += 1
                
            text = row.get('text') or ''
            if english_regex.search(text):
                has_english += 1
            else:
                no_english += 1

    print("--- Emotion Counts ---")
    print(f"Sadness (0): {emotion_counts['0']}")
    print(f"Joy (1): {emotion_counts['1']}")
    print(f"Love (2): {emotion_counts['2']}")
    print(f"Anger (3): {emotion_counts['3']}")
    print(f"Fear (4): {emotion_counts['4']}")
    print(f"Surprise (5): {emotion_counts['5']}")
    
    print("\n--- English Alphabet Analysis ---")
    print(f"Contains English Alphabet: {has_english}")
    print(f"No English Alphabet: {no_english}")

if __name__ == "__main__":
    analyze_data()
