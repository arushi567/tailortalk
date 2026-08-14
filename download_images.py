import pandas as pd
import requests
from pathlib import Path
from tqdm import tqdm

CSV_FILE = "byrappa_tejas_31july.csv"

df = pd.read_csv(CSV_FILE)

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)

downloaded = 0
failed = 0

for idx, row in tqdm(df.iterrows(), total=len(df)):
    url = str(row["image_url"]).strip()

    try:
        response = requests.get(
            url,
            timeout=30,
            headers={
                "User-Agent": "Mozilla/5.0"
            }
        )

        if response.status_code != 200:
            failed += 1
            print(f"FAILED {response.status_code}: row {idx}")
            continue

        # unique filename for every row
        filename = data_dir / f"{idx:04d}.webp"

        with open(filename, "wb") as f:
            f.write(response.content)

        downloaded += 1

    except Exception as e:
        failed += 1
        print(f"ERROR row {idx}: {e}")

print("\n====================")
print("Downloaded:", downloaded)
print("Failed:", failed)
print("====================")