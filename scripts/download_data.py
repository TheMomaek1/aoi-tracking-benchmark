"""Download VOT2018. Usage: python scripts/download_data.py [folder]"""

import sys

from aoi_tracking.data import download

if __name__ == "__main__":
    download(sys.argv[1] if len(sys.argv) > 1 else "data/vot2018")
