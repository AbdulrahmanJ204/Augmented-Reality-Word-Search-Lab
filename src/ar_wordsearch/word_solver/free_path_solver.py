from dataclasses import dataclass, field

from ar_wordsearch.core import Stage, StageContext, StageResult, param, register
from ar_wordsearch.models import SolverInput, SolverOutput, WordMatch

DIRECTIONS = [
    (0, 1),
    (1, 0),
    (1, 1),
    (-1, 1),
    (0, -1),
    (-1, 0),
    (-1, -1),
    (1, -1),
]


@dataclass
class SolverConfig:
    allow_tolerant: bool = param(
        True,
        group="Tolerant search",
        help="Retry missing words allowing wrong letters",
    )
    max_substitutions: int = param(
        2,
        group="Tolerant search",
        minimum=1,
        maximum=2,
    )
    low_confidence: float = param(
        0.8,
        group="Tolerant search",
        minimum=0.0,
        maximum=1.0,
        step=0.05,
        help="Only cells below this may be substituted",
    )


@dataclass
class TrieNode:
    children: dict[str, "TrieNode"] = field(default_factory=dict)
    words: list[str] = field(default_factory=list)


@register
class FreePathWordSolver(Stage[SolverInput, SolverOutput]):
    """Find all word occurrences using Trie + DFS + Backtracking.

    - Words can turn freely between the 8 neighboring cells.
    - A cell cannot be visited twice within one path.
    - Different words can share cells.
    - All exact paths are returned.
    - Missing words can be retried using tolerant recognition.
    - Tolerant paths allow up to max_substitutions low-confidence cells.
    """

    role = "solver"
    name = "free path"
    Config = SolverConfig

    def process(
        self,
        inp: SolverInput,
        ctx: StageContext,
    ) -> StageResult[SolverOutput]:

        cfg = self.config
        cells = inp.letters.cells

        rows = len(cells)
        cols = len(cells[0]) if rows else 0

        words = inp.puzzle.words

        # No grid or no words.
        if not rows or not cols or not words:
            matches = [WordMatch(word, "missing") for word in words]
            return StageResult(
                SolverOutput(matches, "exact"),
                metrics={},
            )

        # Pass 1: Find all exact paths.
        exact_paths = self._search_exact(
            words,
            cells,
            rows,
            cols,
        )

        # Pass 2: Retry only words not found exactly.
        tolerant_paths = {}

        solver_type = "exact"

        if cfg.allow_tolerant:
            solver_type = "exact+tolerant"

            missing_words = [
                word
                for word in dict.fromkeys(words)
                if not exact_paths[word] and len(word) >= 4
            ]

            if missing_words:
                tolerant_paths = self._search_tolerant(
                    missing_words,
                    cells,
                    rows,
                    cols,
                )

        # Build one result per original puzzle word.
        matches = []

        for word in words:
            if exact_paths[word]:
                matches.append(
                    WordMatch(
                        word=word,
                        status="found",
                        paths=exact_paths[word],
                    )
                )

            elif tolerant_paths.get(word):
                matches.append(
                    WordMatch(
                        word=word,
                        status="uncertain",
                        paths=tolerant_paths[word],
                    )
                )

            else:
                matches.append(
                    WordMatch(
                        word=word,
                        status="missing",
                    )
                )

        metrics = (
            {
                "found": float(sum(m.status == "found" for m in matches)),
                "uncertain": float(sum(m.status == "uncertain" for m in matches)),
                "total_paths": float(sum(len(m.paths) for m in matches)),
            }
            if ctx.debug
            else {}
        )

        return StageResult(
            SolverOutput(matches, solver_type),
            metrics=metrics,
        )

    @staticmethod
    def _build_trie(words: list[str]) -> TrieNode:
        """Build a Trie containing all supplied words."""

        root = TrieNode()

        for word in words:
            if not word:
                continue

            node = root

            for letter in word:
                if letter not in node.children:
                    node.children[letter] = TrieNode()

                node = node.children[letter]

            if word not in node.words:
                node.words.append(word)

        return root

    @staticmethod
    def _record_path(
        node: TrieNode,
        path: list[tuple[int, int]],
        paths_by_word: dict[str, list[list[tuple[int, int]]]],
        seen_paths: dict[str, set[tuple[tuple[int, int], ...]]],
    ):
        """Save the current path for every word ending at this Trie node."""

        path_key = tuple(path)
        reverse_key = path_key[::-1]
        deduplication_key = min(path_key, reverse_key)

        for word in node.words:
            if deduplication_key in seen_paths[word]:
                continue

            paths_by_word[word].append(path.copy())
            seen_paths[word].add(deduplication_key)

    def _search_exact(
        self,
        words: list[str],
        cells,
        rows: int,
        cols: int,
    ) -> dict[str, list[list[tuple[int, int]]]]:
        """Find all exact occurrences using Trie-guided DFS."""

        root = self._build_trie(words)

        paths_by_word = {word: [] for word in words}
        seen_paths = {word: set() for word in words}

        def dfs(r, c, node, path, visited):

            # Current path completes one or more words.
            self._record_path(
                node,
                path,
                paths_by_word,
                seen_paths,
            )

            # Explore all eight neighboring cells.
            for dr, dc in DIRECTIONS:
                nr = r + dr
                nc = c + dc

                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue

                next_cell = (nr, nc)

                # A cell cannot appear twice in one path.
                if next_cell in visited:
                    continue

                letter = cells[nr][nc].letter

                # Trie pruning: stop if this letter is not a valid prefix.
                next_node = node.children.get(letter)

                if next_node is None:
                    continue

                visited.add(next_cell)
                path.append(next_cell)

                dfs(
                    nr,
                    nc,
                    next_node,
                    path,
                    visited,
                )

                # Backtracking.
                path.pop()
                visited.remove(next_cell)

        # Every grid cell can be a starting point.
        for r in range(rows):
            for c in range(cols):

                letter = cells[r][c].letter
                node = root.children.get(letter)

                if node is None:
                    continue

                start = (r, c)

                dfs(
                    r,
                    c,
                    node,
                    [start],
                    {start},
                )

        return paths_by_word

    def _search_tolerant(
        self,
        words: list[str],
        cells,
        rows: int,
        cols: int,
    ) -> dict[str, list[list[tuple[int, int]]]]:
        """Find all paths using alternative candidates in low-confidence cells."""

        cfg = self.config

        root = self._build_trie(words)

        paths_by_word = {word: [] for word in words}
        seen_paths = {word: set() for word in words}

        def letter_options(reading):
            """Return possible letters and their substitution costs."""

            options = {reading.letter: 0}

            if reading.confidence < cfg.low_confidence:
                for letter, _ in reading.candidates[1:]:
                    options.setdefault(letter, 1)

            return options.items()

        def dfs(r, c, node, path, visited, cost):

            # Record completed words.
            self._record_path(
                node,
                path,
                paths_by_word,
                seen_paths,
            )

            for dr, dc in DIRECTIONS:
                nr = r + dr
                nc = c + dc

                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue

                next_cell = (nr, nc)

                if next_cell in visited:
                    continue

                reading = cells[nr][nc]

                for letter, substitution_cost in letter_options(reading):

                    new_cost = cost + substitution_cost

                    if new_cost > cfg.max_substitutions:
                        continue

                    next_node = node.children.get(letter)

                    if next_node is None:
                        continue

                    visited.add(next_cell)
                    path.append(next_cell)

                    dfs(
                        nr,
                        nc,
                        next_node,
                        path,
                        visited,
                        new_cost,
                    )

                    # Backtracking.
                    path.pop()
                    visited.remove(next_cell)

        for r in range(rows):
            for c in range(cols):

                reading = cells[r][c]

                for letter, substitution_cost in letter_options(reading):

                    if substitution_cost > cfg.max_substitutions:
                        continue

                    node = root.children.get(letter)

                    if node is None:
                        continue

                    start = (r, c)

                    dfs(
                        r,
                        c,
                        node,
                        [start],
                        {start},
                        substitution_cost,
                    )

        return paths_by_word
