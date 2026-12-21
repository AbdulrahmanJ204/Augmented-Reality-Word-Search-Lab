# AR Word Search

Finds the words of a printed word search through a camera and draws them on the paper.

| Read | For |
|---|---|
| [docs/TEAM_GUIDE.md](docs/TEAM_GUIDE.md) | structure, who does what, tasks |
| [docs/UI_AND_TESTING.md](docs/UI_AND_TESTING.md) | the Lab, testing your stage, tools |
| [AGENTS.md](AGENTS.md) | rules for AI assistants |
| [AI_LOG.md](AI_LOG.md) | AI usage log (required by the course) |

## Setup
Needs [uv](https://docs.astral.sh/uv/) (`pip install uv`), then in the project folder:

```shell
uv sync
uv run lab
```

The application itself:

```shell
uv run python -m ar_wordsearch --source 0 --words words.txt [--mirror] [--debug]
```
Keys: `q` quit, `space` pause, `r` reset, `d` debug, `m` mirror, `s` snapshot.
