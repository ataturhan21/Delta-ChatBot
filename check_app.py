"""Open the app page with every locked package, without a browser and without a provider key."""

import os
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent


def main():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "delta-chatbot"))
    app = AppTest.from_file(str(ROOT / "delta-chatbot" / "app.py"), default_timeout=90).run()
    if app.exception:
        sys.exit(f"FAILED: the page shows an error: {app.exception[0].message}")
    if not app.sidebar.selectbox:
        sys.exit("FAILED: the model list is missing")
    print(f"Page opened without an error; {len(app.sidebar.selectbox[0].options)} models in the list, no key used")


if __name__ == "__main__":
    main()
