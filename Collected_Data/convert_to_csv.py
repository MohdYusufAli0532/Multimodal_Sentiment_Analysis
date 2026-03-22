import csv
import os

def main():
    input_file = r"g:\Final_year_project_ysf\Collected_Data\dataset.txt"
    output_file = r"g:\Final_year_project_ysf\Collected_Data\dataset.csv"

    print(f"Reading from {input_file}...")
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f_in, \
             open(output_file, 'w', encoding='utf-8', newline='') as f_out:
            
            writer = csv.writer(f_out)
            # Writing the header
            writer.writerow(['id', 'text', 'label'])
            
            count = 0
            for line in f_in:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split('||')
                if len(parts) == 3:
                    writer.writerow(parts)
                    count += 1
                else:
                    print(f"Skipping malformed line: {line}")
            
        print(f"Successfully converted {count} rows. Saved to {output_file}")
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
