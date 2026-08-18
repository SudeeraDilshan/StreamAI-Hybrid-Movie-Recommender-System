import urllib.request
import zipfile
import os

url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
zip_path = "data/ml-latest-small.zip"
extract_path = "data"

print("Downloading MovieLens Latest Small dataset...")
urllib.request.urlretrieve(url, zip_path)
print("Download complete. Extracting...")

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

print("Extraction complete.")
# Clean up zip file
os.remove(zip_path)
print("Data is ready in 'data/ml-latest-small'")
