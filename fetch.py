"""Create a verified, local-only copy for offline work."""
import io
import zipfile
import requests
from engine import URL, LOCAL, load_data

if __name__ == "__main__":
    response = requests.get(URL, timeout=45)
    response.raise_for_status()
    data = zipfile.ZipFile(io.BytesIO(response.content)).read("train-data.csv")
    frame = load_data(data)
    LOCAL.parent.mkdir(exist_ok=True)
    LOCAL.write_bytes(data)
    print(f"Verified {len(frame):,} listings and saved {LOCAL}")
