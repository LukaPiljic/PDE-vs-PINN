# Hosting the app

The app runs on [Streamlit Community Cloud](https://share.streamlit.io), which is free. It copies the repository,
installs the packages, compiles the C++ solver and starts `python/streamlit_app.py`.

## Deploy it

You need admin rights on the repository.

1. Sign in on [share.streamlit.io](https://share.streamlit.io) with GitHub and click **Create app**.
2. Choose that you already have an app, and fill in:
   - Repository: `LukaPiljic/PDE-vs-PINN`
   - Branch: `main`, or another branch to try it first
   - Main file path: `python/streamlit_app.py`
3. Open **Advanced settings** and choose the Python version in `python/.python-version`. If it is not offered, take any
   version from 3.12 on.
4. Deploy, and watch the log. The first start takes the longest, because it downloads PyTorch and compiles the solver.

While the repository is private, so is the app, and only one private app is allowed. Once the repository is public,
check the sharing settings of the app and open its link in a private browser window.

## Files that matter

| File | What it decides |
|---|---|
| `python/uv.lock` | The version of every Python package. It is found first, because it is next to the main file. |
| `packages.txt` | The Debian packages to install, one per line. Only a C++ compiler is needed. |
| `.streamlit/config.toml` | The theme. It is in the root, because the app is started there. |
| `python/static/` | The fonts of the theme. Everything in it is public. |
| `results/*/*/m4/` | The measured comparison and the trained PINNs: `results.csv`, and `app/` from `make app-data`. |

The servers run Debian 11 with GCC 10, which is older than what the rest of the project needs. The Python module has to
compile with it, so its C++ files must not use `<format>`, for example.

## Update and restart

A push to the deployed branch updates the app by itself. If it hangs, open the app, click **Manage app** in the lower
right corner, then the three dots and **Reboot app**.

After 12 hours without visitors the app goes to sleep. The next visitor can wake it with one click. Memory is limited to
about 2.7 GB, which is why the live training has upper limits (`LIVE_CAPS` in `python/src/pdepinn/app/logic.py`).

## If it does not compile

The log of the app shows the error. If the compiler is the reason, build a wheel in GitHub Actions instead, in a
`manylinux` container, so that it also runs on Debian 11. Attach it to a release and install that.
