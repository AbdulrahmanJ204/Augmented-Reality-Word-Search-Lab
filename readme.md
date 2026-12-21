**Team: read [TEAM_GUIDE.md](TEAM_GUIDE.md) first** (structure + who does what).

Run the app (one command, as the course requires):

```shell
uv run python -m ar_wordsearch --source 0 --words words.txt [--mirror] [--debug]
```
Keys: `q` quit, `space` pause, `r` reset, `d` debug, `m` mirror, `s` snapshot.

Development window with per-stage views, sliders and the confusion matrix: `uv run lab`

Measure reading accuracy on photos of a sheet (needs `grid.txt` from `tools/generate_puzzle.py`):
`uv run python tools/evaluate_reader.py --images <photos folder> --truth puzzles/demo/grid.txt`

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