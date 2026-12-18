#!/usr/bin/env python3
"""Stream a remote file to stdout, resuming with HTTP Range requests after a dropped connection.

The output is the byte-exact file even if the connection drops many times (EBI closes long
transfers): after a failure the request is repeated from the last byte written.  Exits 0 only
when the full Content-Length was written; exits 1 after MAXFAIL consecutive failures without
progress.  Test hook: RSTREAM_TEST_DROP=N simulates one dropped connection after N bytes.
Usage: rstream.py URL > file
"""
import os, sys, time, urllib.request

MAXFAIL = 60          # consecutive failures without a single new byte
if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
    print(__doc__ or "Usage: rstream.py URL > file", file=sys.stderr)
    sys.exit(0 if len(sys.argv) == 2 else 1)
url = sys.argv[1]
out = sys.stdout.buffer
off, total, fails = 0, None, 0
drop = int(os.environ.get("RSTREAM_TEST_DROP", "0"))


def log(msg):
    print(f"{time.strftime('%F %T')} rstream {os.path.basename(url)}: {msg}", file=sys.stderr, flush=True)


while total is None or off < total:
    try:
        req = urllib.request.Request(url, headers={"Range": f"bytes={off}-", "User-Agent": "rstream/1"})
        with urllib.request.urlopen(req, timeout=180) as r:
            if r.status != 206:
                raise IOError(f"HTTP {r.status} without range support")
            n = int(r.headers["Content-Range"].rsplit("/", 1)[1])
            if total is None:
                total = n
            elif n != total:
                raise SystemExit(f"remote size changed {total} -> {n}")
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                try:
                    out.write(b)
                except BrokenPipeError:
                    sys.exit(1)
                off += len(b)
                fails = 0
                if drop and off >= drop:
                    drop = 0
                    raise IOError("simulated drop")
        if off < total:
            raise IOError(f"connection closed at {off} of {total}")
    except (OSError, ValueError, KeyError) as e:   # URLError, timeouts, resets, bad headers
        fails += 1
        if fails > MAXFAIL:
            log(f"giving up at {off} of {total} after {fails - 1} failures: {e}")
            sys.exit(1)
        wait = min(600, 15 * fails)
        log(f"{e}; resume at byte {off} in {wait} s (failure {fails})")
        time.sleep(wait)
out.flush()
log(f"complete, {off} bytes")
