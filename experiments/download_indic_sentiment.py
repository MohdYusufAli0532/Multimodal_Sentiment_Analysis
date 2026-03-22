import os
import urllib.request
import zipfile
import shutil

def main():
    url = "https://storage.googleapis.com/ai4bharat-public-indic-nlp-corpora/data/indic-sentiment/indic-sentiment.zip"
    zip_path = "indic-sentiment.zip"
    print(f"Downloading ai4bharat/IndicSentiment directly from: {url}")
    urllib.request.urlretrieve(url, zip_path)

    print("Extracting and processing Hindi split...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall("temp_indic")

    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset", "ai4bharat_IndicSentiment")
    os.makedirs(output_dir, exist_ok=True)

    shutil.copy("temp_indic/indic-sentiment/hi/train.csv", os.path.join(output_dir, "train_hi.csv"))
    shutil.copy("temp_indic/indic-sentiment/hi/valid.csv", os.path.join(output_dir, "valid_hi.csv"))

    print(f"Saved Hindi CSV files to: {output_dir}")

    # Cleanup
    os.remove(zip_path)
    shutil.rmtree("temp_indic")

if __name__ == "__main__":
    main()
