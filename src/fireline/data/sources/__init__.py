"""External data sources aligned to converted fires (FIRMS, HRRR, ...); see each module."""

from __future__ import annotations

import errno
import os
from pathlib import Path


def publish_new(temporary: str | os.PathLike[str], path: str | os.PathLike[str]) -> None:
    """Move a finished temporary file to ``path`` without ever overwriting an existing file.

    Prefers an exclusive hard link (atomic). Modal volumes refuse hard links (EPERM), so there the file is renamed after
    checking that ``path`` does not exist; each output has a single writer in our jobs, so the check cannot race.
    """
    temporary, path = Path(temporary), Path(path)
    try:
        os.link(temporary, path)
        return
    except OSError as error:
        if error.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV, errno.EMLINK):
            raise
    if path.exists():
        raise FileExistsError(f"{path} exists; refusing to overwrite.")
    os.rename(temporary, path)
