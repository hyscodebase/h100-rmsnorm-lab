"""Bounded CPU append log for call-start/end evidence, including crash tails."""
import os
from pathlib import Path
import stream_contract as framing

MAX_EVENTS=8192
MAX_BYTES=8*(1<<20)


class EventLog:
    def __init__(self,path):
        self.path=Path(path)
        self.fd=os.open(self.path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        self.events,self.bytes=0,0

    def append(self,event):
        if self.fd is None:raise ValueError('Event log is closed')
        raw=framing.encode(event)
        if self.events>=MAX_EVENTS or self.bytes+len(raw)>MAX_BYTES:raise ValueError('Event log bound exceeded')
        view=memoryview(raw)
        while view:
            try:written=os.write(self.fd,view)
            except InterruptedError:continue
            if written<=0:raise OSError('Event log write made no progress')
            view=view[written:];self.bytes+=written
        self.events+=1

    def close(self):
        if self.fd is not None:os.close(self.fd);self.fd=None

    def __enter__(self):return self
    def __exit__(self,*unused):self.close()


def parse(raw):
    if len(raw)>MAX_BYTES:raise ValueError('Event log byte bound exceeded')
    lines=raw.splitlines(keepends=True);tail=b''
    if lines and not lines[-1].endswith(b'\n'):tail=lines.pop()
    if len(lines)>MAX_EVENTS:raise ValueError('Event log event bound exceeded')
    if any(len(line)>framing.MAX_LINE for line in lines):raise ValueError('Event line too long')
    return dict(events=[framing.strict_json(line) for line in lines],trailing_bytes_hex=tail.hex(),
        scope='Raw host call events; an unmatched start/partial tail is not a complete query')
