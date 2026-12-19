import io

import pytest
from pie.imaging import archive_ranges as ar


def test_resume_exact_range(monkeypatch):
    calls=[]
    def get(req,timeout):
        calls.append(req.get_header("Range"))
        first=len(calls)==1
        obj=io.BytesIO(b"ab" if first else b"cde")
        obj.status=206
        obj.headers={"Content-Range":"bytes 1-5/8" if first else "bytes 3-5/8"}
        return obj
    monkeypatch.setattr(ar,"urlopen",get)
    monkeypatch.setattr(ar.time,"sleep",lambda d:None)
    assert ar.read_range("https://example.org/f",1,6,size=8)==b"abcde"
    assert calls==["bytes=1-5","bytes=3-5"]
    with pytest.raises(ValueError):
        ar.read_range("https://example.org/f",1,6,size=8)
    with pytest.raises(ValueError):
        ar.read_range("https://example.org/f",1,9,size=8)
