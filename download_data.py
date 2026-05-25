import os
import urllib.request

def download_dataset():
    url = "https://raw.githubusercontent.com/zpio/datasets/main/sample_superstore.csv"
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)
    dest_path = os.path.join(data_dir, "sample_superstore.csv")
    
    print(f"Downloading from {url} to {dest_path}...")
    try:
        urllib.request.urlretrieve(url, dest_path)
        print("Download completed successfully!")
        
        # Verify size
        file_size = os.path.getsize(dest_path)
        print(f"File size: {file_size / (1024 * 1024):.2f} MB")
        
        # Print basic stats using pandas
        import pandas as pd
        df = pd.read_csv(dest_path, encoding='windows-1252') # common encoding for this file
        print(f"Dataset shape: {df.shape}")
        print("Columns:")
        for col in df.columns:
            print(f" - {col}")
    except Exception as e:
        print(f"Error downloading or loading file: {e}")
        # Try another encoding or format if needed

if __name__ == "__main__":
    download_dataset()
