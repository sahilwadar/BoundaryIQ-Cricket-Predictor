from pathlib import Path
import requests
import zipfile
import io

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
URLS = {
    "ipl": "https://cricsheet.org/downloads/ipl_json.zip",
    "t20i": "https://cricsheet.org/downloads/men_json.zip"
}

def download(name, url):
    destination = DATA_DIR / f"{name}_json"
    destination.mkdir(exist_ok=True)
    print(f"Downloading {name} JSON archive...")
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        archive.extractall(destination)
    count = len(list(destination.glob("*.json")))
    print(f"Extracted {count} JSON files into {destination}")

if __name__ == "__main__":
    print("Cricsheet data is used under the provider's download terms. Select the datasets you need.")
    download("ipl", URLS["ipl"])
    # Optional: uncomment to add men's international T20 data.
    # download("t20i", URLS["t20i"])
