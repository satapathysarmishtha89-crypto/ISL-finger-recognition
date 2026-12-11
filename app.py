"""
Entry wrapper for compatibility when running `streamlit run app.py`.
Delegates directly to the canonical `streamlit_app.py` multipage entry point.
"""

import runpy

if __name__ == "__main__":
    runpy.run_path("streamlit_app.py", run_name="__main__")
