"""Verified HTTP ranges for large public imaging archives."""
from http.client import HTTPException
import time
from urllib.request import Request, urlopen


def read_range(url, start, stop, *, size, attempts=12, timeout=140):
    """Fetch [start, stop), resuming interrupted reads from the first missing byte.

    Require exact Content-Range and identity encoding on every response. Verify
    the final object checksum separately before using the payload.
    """
    if not 0 <= start < stop <= size or attempts < 1:
        raise ValueError("Invalid range or attempt count")
    data=bytearray()
    for attempt in range(attempts):
        pos=start+len(data)
        request=Request(url,headers={"Range":f"bytes={pos}-{stop-1}","Accept-Encoding":"identity"})
        try:
            with urlopen(request,timeout=timeout) as source:
                if (source.status!=206 or source.headers.get("Content-Range")!=f"bytes {pos}-{stop-1}/{size}"
                        or source.headers.get("Content-Encoding","identity")!="identity"):
                    raise ValueError("Unexpected response range or encoding")
                while start+len(data)<stop:
                    block=source.read(min(1024**2,stop-start-len(data)))
                    if not block:
                        break
                    data.extend(block)
        except (OSError,HTTPException):
            pass
        if len(data)==stop-start:
            return bytes(data)
        if attempt<attempts-1:
            time.sleep(min(2**attempt,30))
    raise RuntimeError("Incomplete HTTP range")
