## Environment Setup
First, install `uv` on your machine (python environment manager - around 15 MB):

``` shell
pip install uv
```

Then in VS Code project terminal:

``` shell
uv sync
```

This will download same python version and packages for us
`numpy` around 12 MB and `opencv` around 56 MB

To verfiy installation, type:
``` bash
uv run python -c "import sys, numpy, cv2; print('Python:', sys.version.split()[0]); print('NumPy:', numpy.__version__); print('OpenCV:', cv2.__version__); print('Executable:', sys.executable)"
```

Expected output:
```
• Python: 3.12.x
• NumPy: 2.x.x
• OpenCV: 5.x.x 
• Executable: Points inside your project's .venv folder (e.g., .../your-project/.venv/bin/python)
```