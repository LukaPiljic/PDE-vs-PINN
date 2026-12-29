"""Starts the app. Run it from the root of the repository, where .streamlit/config.toml is:

    uv run --project python streamlit run python/streamlit_app.py

It is in python/, because Streamlit Community Cloud first looks for uv.lock next to this file.
"""

from pathlib import Path

from pdepinn.app import explorer

# A call and not code in explorer.py: Streamlit runs this file again after every click, but Python
# runs an imported module only once.
explorer.main(Path(__file__).parents[1] / "results")
