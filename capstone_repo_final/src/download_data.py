"""Download the three public inputs. Each goes in its own folder under data/raw."""
import urllib.request, sys, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import *
jobs = [
 (TRANSCRIPTS, "https://huggingface.co/datasets/kurry/sp500_earnings_transcripts/resolve/f3ded372da8d18dc6ad98955c4558e34b5fe6d45/parquet_files/part-0.parquet"),
 (FF5_ZIP, "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"),
 (MOM_ZIP, "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_daily_CSV.zip"),
 (LM_DICT, "https://drive.google.com/uc?export=download&id=1iq2RUf8qGFEAk1g8wQntP3habOnR3fXF"),  # Loughran-McDonald master dictionary 1993-2023
]
for path, url in jobs:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print("downloading", path.name); urllib.request.urlretrieve(url, path)

# integrity check against the files used for the reported results (French files are revised by their owner; a mismatch there is only a warning)
SHA = {TRANSCRIPTS.name: "9a305a1c4cbf6c4b0b9c8b98b242ea3de4dbe0ad43937dc54b56418629a17b31",
       LM_DICT.name: "e2d1328682bab7d2187684fb9f5420bb730401c9eefc00daf835edd203f4859d",
       FF5_ZIP.name: "e58577223032aa45071a46686f7068900c371b516c9eb04e28e974c34264f84f",
       MOM_ZIP.name: "e56d5bc845544e2993e77353b12c611cfce3149ef754f9b59fc67904ddadd369"}
for path, _ in jobs:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    print(path.name, "OK" if h.hexdigest() == SHA[path.name] else "DIFFERENT from the file used for the reported results (numbers may change slightly)")
