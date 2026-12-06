from __future__ import annotations

import json
import os
import stat
from typing import TYPE_CHECKING

import numpy as np
import pytest

from pipefunc import Pipeline, pipefunc
from pipefunc.map._run_info import RunInfo

if TYPE_CHECKING:
    from pathlib import Path
    from typing import TextIO


def test_run_info_loads_missing_error_handling(tmp_path: Path) -> None:
    """Simulate loading a run_info.json generated before error_handling existed."""

    @pipefunc(output_name="double")
    def double_it(x: int) -> int:
        return 2 * x

    pipeline = Pipeline([(double_it, "x[i] -> double[i]")])
    inputs = {"x": np.arange(3)}
    pipeline.map(inputs, run_folder=tmp_path, parallel=False, storage="dict")

    run_info_path = RunInfo.path(tmp_path)
    with run_info_path.open() as f:
        data = json.load(f)

    data.pop("error_handling", None)
    assert "error_handling" not in data
    with run_info_path.open("w") as f:
        json.dump(data, f, indent=4)

    run_info = RunInfo.load(tmp_path)

    assert run_info.error_handling == "raise"


@pytest.mark.skipif(os.name == "nt", reason="POSIX file permission bits required")
@pytest.mark.parametrize("mode", [0o600, 0o664])
def test_run_info_dump_respects_umask_and_preserves_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: int,
) -> None:
    @pipefunc(output_name="y")
    def double(x: int) -> int:
        return 2 * x

    written_modes: list[int] = []
    dump = json.dump

    def record_mode(data: object, f: TextIO, *, indent: int) -> None:
        written_modes.append(stat.S_IMODE(os.fstat(f.fileno()).st_mode))
        dump(data, f, indent=indent)

    path = RunInfo.path(tmp_path)
    previous_umask = os.umask(0o022)
    try:
        Pipeline([double]).map({"x": 2}, run_folder=tmp_path, parallel=False)
        assert stat.S_IMODE(path.stat().st_mode) == 0o644

        path.chmod(mode)
        monkeypatch.setattr(json, "dump", record_mode)
        RunInfo.load(tmp_path)
        assert written_modes == [mode]
        assert stat.S_IMODE(path.stat().st_mode) == mode
    finally:
        os.umask(previous_umask)


def test_run_info_interrupted_dump_preserves_previous_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @pipefunc(output_name="y")
    def double(x: int) -> int:
        return 2 * x

    Pipeline([double]).map({"x": 2}, run_folder=tmp_path, parallel=False)
    run_info = RunInfo.load(tmp_path)
    path = RunInfo.path(tmp_path)
    previous = path.read_bytes()

    def interrupted_dump(_data: object, f: TextIO, *, indent: int) -> None:
        f.write('{"inputs": ')
        msg = "interrupted JSON write"
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(json, "dump", interrupted_dump)
        with pytest.raises(OSError, match="interrupted JSON write"):
            run_info.dump()

    assert path.read_bytes() == previous
    assert not list(tmp_path.glob("*.tmp"))
    assert RunInfo.load(tmp_path) == run_info
