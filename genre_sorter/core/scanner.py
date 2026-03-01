"""Scan genre folder tree to discover genres and WAV files."""

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class GenreFolder:
    """A genre folder containing WAV tracks."""
    name: str
    path: str
    tracks: list[str] = field(default_factory=list)  # absolute paths to .wav files


@dataclass
class GenreTree:
    """Complete genre folder tree."""
    root: str
    genres: list[GenreFolder] = field(default_factory=list)

    @property
    def all_tracks(self) -> list[tuple[str, str]]:
        """Return all (filepath, genre_name) pairs."""
        pairs = []
        for genre in self.genres:
            for track in genre.tracks:
                pairs.append((track, genre.name))
        return pairs

    @property
    def total_tracks(self) -> int:
        return sum(len(g.tracks) for g in self.genres)

    def filter_min_samples(self, min_samples: int) -> "GenreTree":
        """Return a new GenreTree with genres having >= min_samples tracks."""
        filtered = GenreTree(root=self.root)
        filtered.genres = [g for g in self.genres if len(g.tracks) >= min_samples]
        return filtered

    def excluded_genres(self, min_samples: int) -> list[GenreFolder]:
        """Return genres with fewer than min_samples tracks."""
        return [g for g in self.genres if len(g.tracks) < min_samples]


def scan_genre_tree(
    root: str,
    exclude_folders: set[str] | None = None,
) -> GenreTree:
    """Walk genre folder tree and discover WAV files.

    Each immediate subfolder of root is treated as a genre.
    Nested subfolders (like EVENTS) are treated the same way.
    Only .wav files are included.

    Args:
        root: Root directory containing genre subfolders.
        exclude_folders: Set of folder names to skip entirely.

    Returns:
        GenreTree with discovered genres and tracks.
    """
    exclude = exclude_folders or set()
    tree = GenreTree(root=root)
    root_path = Path(root)

    if not root_path.is_dir():
        return tree

    for entry in sorted(root_path.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name in exclude:
            continue

        genre = _scan_genre_folder(entry)
        if genre.tracks:
            tree.genres.append(genre)

    return tree


def _scan_genre_folder(folder: Path) -> GenreFolder:
    """Recursively scan a genre folder for WAV files."""
    genre = GenreFolder(name=folder.name, path=str(folder))

    for root, dirs, files in os.walk(folder):
        for f in sorted(files):
            if f.lower().endswith(".wav"):
                genre.tracks.append(os.path.join(root, f))

    return genre


def scan_flat_folder(folder: str) -> list[str]:
    """Scan a folder (non-recursively) for WAV files.

    Used for the "to sort" folder.
    """
    result = []
    folder_path = Path(folder)
    if not folder_path.is_dir():
        return result

    for entry in sorted(folder_path.iterdir()):
        if entry.is_file() and entry.suffix.lower() == ".wav":
            result.append(str(entry))

    return result
