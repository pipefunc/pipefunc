import io

import pytest

from pipefunc import PipeFunc, Pipeline


def test_error_hint_with_non_utf8_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    rich = pytest.importorskip("rich")
    from rich.console import Console

    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(rich, "_console", Console(file=stream))

    def f(x: int) -> int:
        msg = "boom"
        raise ValueError(msg)

    with pytest.raises(ValueError, match="boom"):
        Pipeline([PipeFunc(f, "y")])("y", x=1)
    stream.flush()
    out = stream.buffer.getvalue().decode("cp1252")
    assert "Error snapshot attached!" in out
    assert "Scroll down" in out
