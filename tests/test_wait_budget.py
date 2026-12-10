"""Keep MCP waits below the client's timeout, even when a caller requests an old longer budget."""
import pytest

from fullprint.mcp_tools import _w


@pytest.mark.parametrize("requested,expected", [(0, 0), (20, 20), (55, 55), (60, 55), (75, 55), (120, 55)])
def test_wait_leaves_transport_headroom(requested, expected):
    assert _w(requested) == expected
