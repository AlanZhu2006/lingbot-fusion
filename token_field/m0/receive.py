"""Receive only predeclared, digest-pinned result files on a loopback port."""
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys

root=Path(sys.argv[1])
expected=dict((name,h) for h,name in (line.split() for line in (root/'download.sha256').read_text().splitlines()))
assert all(Path(n).name==n for n in expected)


class Receiver(BaseHTTPRequestHandler):
    def do_PUT(self):
        name=self.path.removeprefix('/')
        if name not in expected:
            self.send_error(404)
            return
        remaining=int(self.headers.get('content-length',-1))
        if not 0<remaining<100*1024**2:
            self.send_error(413)
            return
        tmp=root/(name+'.part')
        sha=hashlib.sha256()
        with tmp.open('wb') as f:
            while remaining:
                buf=self.rfile.read(min(remaining,1<<20))
                if not buf:
                    self.send_error(400)
                    return
                sha.update(buf)
                f.write(buf)
                remaining-=len(buf)
        if sha.hexdigest()!=expected[name]:
            self.send_error(422)
            return
        tmp.replace(root/name)
        self.send_response(201)
        self.end_headers()


HTTPServer(('127.0.0.1',int(sys.argv[2])),Receiver).serve_forever()
