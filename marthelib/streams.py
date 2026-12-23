"""Stream inputs and the pass-through BAM output of ``call --bam-out`` (README "Streaming and
pipelines").

An input argument is a *stream* when it is '-' or /dev/stdin (standard input), /dev/fd/N or
/proc/self/fd/N (an inherited descriptor, e.g. bash process substitution ``<(...)``), or any
path that is not a regular file (a named FIFO).  Streams can be read once only, so the header
checks and the counting use the same open handle (``Input``), read sequentially in the main
process.  Descriptor inputs are read through the existing descriptor (a dup of it), never by
reopening the path: reopening /dev/fd/N fails for sockets and would lose buffered data.

The file format is detected by htslib (BGZF BAM, uncompressed BAM, SAM, bgzipped SAM, CRAM),
not from the file name.

``PassThrough`` writes every record of the input, unchanged and in input order, to a BAM
(``tee``); the output is closed as soon as the input is exhausted, before any inference.
"""

import os
import re
import select
import stat

STDIN_NAMES = ("-", "/dev/stdin")
STDOUT_NAMES = ("-", "/dev/stdout")
_FD_RE = re.compile(r"^/(?:dev/fd|proc/(self|\d+)/fd)/(\d+)$")


class OutputError(Exception):
    """Writing the pass-through output failed (consumer gone, disk full, ...): fatal."""


def _fd_of(path):
    """N for /dev/fd/N, /proc/self/fd/N and /proc/<own pid>/fd/N, else None."""
    m = _FD_RE.match(str(path))
    if not m:
        return None
    if m.group(1) not in (None, "self", str(os.getpid())):
        return None                       # another process's descriptor: open it by path
    return int(m.group(2))


def descriptor(path):
    """The open file descriptor an input argument names: 0 for '-' and /dev/stdin, N for
    /dev/fd/N and /proc/self/fd/N; None for a path to open."""
    if str(path) in STDIN_NAMES:
        return 0
    return _fd_of(path)


def output_descriptor(path):
    """The descriptor an output argument names: 1 for '-' and /dev/stdout, N for /dev/fd/N and
    /proc/self/fd/N; None for a path to create."""
    if str(path) in STDOUT_NAMES:
        return 1
    if str(path) == "/dev/stderr":
        return 2
    return _fd_of(path)


def is_stream(path):
    """True for an input that can be read only once: a descriptor ('-', /dev/stdin, /dev/fd/N,
    /proc/self/fd/N) or a path that is not a regular file (named FIFO, character device)."""
    if descriptor(path) is not None:
        return True
    try:
        return not stat.S_ISREG(os.stat(path).st_mode)
    except OSError:
        return False


def default_name(path):
    """Sample name of a descriptor input ('stdin' or 'fdN'), None for paths."""
    fd = descriptor(path)
    if fd is None:
        return None
    return "stdin" if fd == 0 else "fd%d" % fd


# descriptors that were not open when the program started but were opened since by its own
# imports ({fd: (st_dev, st_ino)}, see note_taken)
_TAKEN = {}


def note_taken(closed_at_start):
    """Remember which of the descriptors ``closed_at_start`` (closed when the program started)
    are open now: they belong to the program itself (e.g. numpy's /dev/urandom), not to the
    caller, and must not be read or written as '-' or /dev/fd/N."""
    for fd in closed_at_start:
        try:
            st = os.fstat(fd)
        except OSError:
            continue
        _TAKEN[fd] = (st.st_dev, st.st_ino)


def check_descriptor(fd, what):
    """ValueError unless descriptor ``fd`` is open in this process and was given by the caller
    (not one opened by the program's own imports while it was free)."""
    try:
        st = os.fstat(fd)
    except OSError:
        st = None
    if st is None or _TAKEN.get(fd) == (st.st_dev, st.st_ino):
        if fd in (0, 1):
            raise ValueError("%s: standard %s is not open" % (what, ("input", "output")[fd]))
        raise ValueError("%s: file descriptor %d is not open (with bash: '%d<file' or "
                         "'<(command)' for an input, '%d>file' for an output)"
                         % (what, fd, fd, fd))


def open_alignment(path, ref_fa, threads=1, ignore_truncation=False):
    """pysam.AlignmentFile of a path or stream, format detected by htslib, without htslib's
    stderr messages (e.g. about a missing index).  Descriptor inputs are read through a dup of
    the descriptor; @SQ-less headers are accepted (checked by the caller).
    ``ignore_truncation``: accept a seekable BGZF input without the EOF block (the caller must
    report the truncation itself)."""
    import pysam
    import warnings
    fd = descriptor(path)
    old = pysam.set_verbosity(0)
    src = fd if fd is not None else path
    try:
        if not ignore_truncation:
            return pysam.AlignmentFile(src, "r", reference_filename=ref_fa, check_sq=False,
                                       threads=threads)
        with warnings.catch_warnings():         # pysam's truncation warning: reported later
            warnings.simplefilter("ignore")
            return pysam.AlignmentFile(src, "r", reference_filename=ref_fa, check_sq=False,
                                       threads=threads, ignore_truncation=True)
    finally:
        pysam.set_verbosity(old)


def is_truncation_error(exc):
    """True for pysam's error about a missing BGZF EOF block (seekable truncated input)."""
    return "EOF marker" in str(exc)


def rewind(path):
    """Seek a descriptor input back to its start (after a failed open; seekable inputs only).
    False if it cannot be rewound."""
    fd = descriptor(path)
    if fd is None:
        return True
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        return True
    except OSError:
        return False


def sample_from_header(af):
    """The SM of the @RG lines if every read group has the same one, else None."""
    try:
        rgs = af.header.to_dict().get("RG", [])
    except (ValueError, AttributeError):
        return None
    sms = {rg.get("SM") for rg in rgs}
    if len(sms) == 1 and None not in sms:
        sm = str(next(iter(sms))).strip()
        return re.sub(r"[^\w.+-]", "_", sm) or None
    return None


def add_pg(text, version, command_line):
    """Header text with one @PG line appended for marthe (ID marthe, or marthe.1, marthe.2,
    ... if taken; PP the last @PG ID of the header if any)."""
    ids = []
    for line in text.splitlines():
        if line.startswith("@PG\t"):
            for f in line.split("\t")[1:]:
                if f.startswith("ID:"):
                    ids.append(f[3:])
    pid, k = "marthe", 0
    while pid in ids:
        k += 1
        pid = "marthe.%d" % k
    cl = re.sub(r"[\t\r\n]+", " ", command_line)
    fields = ["@PG", "ID:" + pid, "PN:marthe"] + (["PP:" + ids[-1]] if ids else []) + \
        ["VN:" + version, "CL:" + cl]
    if text and not text.endswith("\n"):
        text += "\n"
    return text + "\t".join(fields) + "\n"


def _broken_pipe(fd):
    """True if ``fd`` is a pipe/socket whose reading end is closed."""
    try:
        mode = os.fstat(fd).st_mode
        if not (stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode)):
            return False
        p = select.poll()
        p.register(fd, select.POLLOUT)
        return any(ev & (select.POLLERR | select.POLLHUP) for _, ev in p.poll(0))
    except (OSError, ValueError):
        return False


def _unread(fd):
    """Bytes written to pipe ``fd`` that its reader has not read yet (None if unknown)."""
    import array
    import fcntl
    import termios
    try:
        buf = array.array("i", [0])
        fcntl.ioctl(fd, termios.FIONREAD, buf, True)
        return buf[0]
    except (OSError, ValueError):
        return None


class _EpipeWatch(object):
    """Counts the writes of this process that fail because the reading end of a pipe or socket
    is closed (EPIPE), while active.  For such a write the kernel sends SIGPIPE to the writing
    thread (any thread, e.g. an htslib writer thread); Python ignores SIGPIPE, and the write
    fails with EPIPE either way, but a handler installed here counts it.  htslib reports a
    failed write of the final BGZF blocks only through the return value of its close, which
    pysam (0.16) drops when the error is EPIPE.  Main thread only (``active`` False elsewhere:
    nothing counted)."""

    def __init__(self):
        self.n = 0
        self.active = False
        self._old = None

    def _count(self, signum, frame):
        self.n += 1

    def __enter__(self):
        import signal
        import threading
        if threading.current_thread() is threading.main_thread():
            try:
                self._old = signal.signal(signal.SIGPIPE, self._count)
                self.active = True
            except (ValueError, OSError, AttributeError):
                pass
        return self

    def _run_pending(self):
        """Run the Python-level handler for a SIGPIPE already received (Python runs signal
        handlers between bytecodes; pthread_kill with signal 0 sends nothing but makes CPython
        check for pending signals at once)."""
        import signal
        import threading
        try:
            signal.pthread_kill(threading.get_ident(), 0)
        except (OSError, ValueError, AttributeError):
            pass

    def __exit__(self, *exc):
        if self.active:
            import signal
            self._run_pending()
            try:
                signal.signal(signal.SIGPIPE, self._old if self._old is not None
                              else signal.SIG_IGN)
            except (ValueError, OSError):
                pass
        return False


def output_lost(fd, timeout=60.0):
    """After the output on descriptor ``fd`` (a dup of it, still open) was closed: True if its
    reader exited without reading all of it.  For a pipe, waits until the reader has read
    everything (it cannot see end-of-file before ``fd`` is closed), the reader exits with bytes
    still unread (True), or ``timeout`` seconds pass (False: unknown).  Other descriptors:
    True if the reading end is already closed (sockets), else False."""
    import time
    try:
        if not stat.S_ISFIFO(os.fstat(fd).st_mode):
            return _broken_pipe(fd)
    except OSError:
        return False
    end, pause = time.time() + timeout, 0.002
    while True:
        n = _unread(fd)
        if n is None:
            return _broken_pipe(fd)
        if n == 0:
            return False
        if _broken_pipe(fd):
            return True
        if time.time() > end:
            return False
        time.sleep(pause)
        pause = min(pause * 2, 0.1)


class PassThrough(object):
    """BAM output receiving every input record unchanged (``call --bam-out``).

    ``dest``: path, or an open descriptor (int) that the output takes over and closes.
    ``ubam``: uncompressed BAM (BGZF level 0, as 'samtools view -u').  ``threads``: extra
    BGZF compression threads."""

    def __init__(self, dest, header_text, ubam=False, threads=0, label=None):
        import pysam
        self.label = label or str(dest)
        self.n = 0
        self.closed = False
        self.failed = None
        self.input_error = None             # reading the input failed (truncated, corrupt)
        self._probe = None
        mode = "wb0" if ubam else "wb"
        own = None
        try:
            hdr = pysam.AlignmentHeader.from_text(header_text)
            if not isinstance(dest, int) and os.path.exists(dest) and \
                    not stat.S_ISREG(os.stat(dest).st_mode):
                # a named FIFO or a device (/dev/null): opened here, so that a reader exiting
                # early is detected through the descriptor as for '-' and /dev/fd/N
                dest = own = os.open(dest, os.O_WRONLY)
            if isinstance(dest, int):
                self._probe = os.dup(dest)          # to tell a broken pipe from other errors
                self.out = pysam.AlignmentFile(dest, mode, header=hdr, threads=threads + 1,
                                               duplicate_filehandle=False)
            else:
                self.out = pysam.AlignmentFile(dest, mode, header=hdr, threads=threads + 1)
        except (OSError, ValueError) as exc:
            self._close_probe()
            if own is not None:
                try:
                    os.close(own)
                except OSError:
                    pass
            raise OutputError("cannot open --bam-out %s: %s" % (self.label, exc))

    def _close_probe(self):
        if self._probe is not None:
            try:
                os.close(self._probe)
            except OSError:
                pass
            self._probe = None

    def _describe(self, exc):
        """OutputError message for a failed write/close."""
        if exc is None or (self._probe is not None and _broken_pipe(self._probe)):
            why = "broken pipe: the program reading the output exited"
            if exc is None:
                return ("writing --bam-out %s failed at its end (%s before reading all of "
                        "the %d records)" % (self.label, why, self.n))
        else:
            why = str(exc) or type(exc).__name__
            d = os.path.dirname(os.path.abspath(self.label))
            try:
                if self._probe is None and os.statvfs(d).f_bavail == 0:
                    why += "; the disk is full"
            except OSError:
                pass
        return "writing --bam-out %s failed after %d records (%s)" % (self.label, self.n, why)

    def _fail(self, exc):
        """Record the failure, drop the output without further writes, raise OutputError."""
        self.failed = self._describe(exc)
        self.closed = True
        import pysam
        old = pysam.set_verbosity(0)
        try:
            self.out.close()
        except Exception:  # noqa: BLE001 - the output is already broken
            pass
        finally:
            pysam.set_verbosity(old)
            self._close_probe()
        raise OutputError(self.failed)

    def tee(self, reads):
        """Generator yielding every record of ``reads`` after writing it; the output is closed
        as soon as ``reads`` is exhausted (OutputError if a write or the close fails)."""
        write = self.out.write
        n = self.n
        try:
            for r in reads:
                try:
                    write(r)
                except OSError as exc:
                    self.n = n
                    self._fail(exc)
                n += 1
                yield r
        except OutputError:
            raise
        except Exception as exc:
            self.input_error = exc
            raise
        finally:
            self.n = n
        self.close()

    def copy(self, reads):
        """Write every record of ``reads`` (no counting)."""
        for _ in self.tee(reads):
            pass

    def close(self):
        """Close the output (BGZF EOF block written, descriptor closed); OutputError if that
        fails.  Idempotent."""
        if self.closed:
            return
        self.closed = True
        # a reader that already exited cannot have read the rest (at least the BGZF EOF block
        # is written by the close)
        gone = self._probe is not None and _broken_pipe(self._probe)
        # pysam ignores an EPIPE of the close, which writes the end of the output (the last
        # BGZF blocks, buffered by htslib, and the EOF block): a reader exiting while the
        # close writes is seen through the SIGPIPE of the failed write.  (A failed write
        # before the close means the reader was already gone: ``gone``.)
        watch = _EpipeWatch() if self._probe is not None else None
        try:
            if watch is None:
                self.out.close()
            else:
                with watch:
                    self.out.close()
        except OSError as exc:
            self.closed = False
            self._fail(exc)
        if gone or (watch is not None and watch.n):
            self._fail(None)
        # the end of the output (up to the pipe's buffer, i.e. whole small outputs) may never
        # be read: a reader that exits with bytes of it still unread in the pipe is detected
        # here, through the probe (a dup of the write end; a reader that read up to the BGZF
        # EOF block leaves nothing unread).  Every write succeeded by now, so a reader that
        # leaves nothing unread has read all of the output.
        if self._probe is not None and output_lost(self._probe):
            self._fail(None)
        self._close_probe()


class Input(object):
    """An alignment input opened once and read sequentially in full (a stream, or the input of
    ``call --bam-out``).  ``str()`` is its label (the argument as given)."""

    def __init__(self, path, af, passthrough=None):
        self.path = path
        self.af = af
        self.passthrough = passthrough
        self.truncated = False          # a seekable input without its BGZF EOF block
        self._reads = None

    def __str__(self):
        return str(self.path)

    def reads(self):
        """The record iterator (through the pass-through output when set); callable once."""
        if self._reads is not None:
            raise ValueError("%s is a stream and can be read only once" % self.path)
        it = self.af.fetch(until_eof=True)
        self._reads = self.passthrough.tee(it) if self.passthrough is not None else it
        return self._reads

    def salvage(self):
        """Copy the records not read yet to the pass-through output and close it (after a
        failure: the alignment is never lost).  Returns True if the output holds the whole
        input (False: no output, it failed, or the input could not be read to its end)."""
        pt = self.passthrough
        if pt is None:
            return False
        if not pt.closed and pt.input_error is None:
            if self._reads is None:
                self.reads()
            for _ in self._reads:
                pass
        if not pt.closed:
            pt.close()
        return pt.failed is None and pt.input_error is None and not self.truncated

    def close(self):
        """Close the input (and the pass-through output if still open)."""
        try:
            if self.passthrough is not None and not self.passthrough.closed:
                self.passthrough.close()
        finally:
            if self.af is not None:
                af, self.af = self.af, None
                try:
                    af.close()
                except OSError:
                    # Some pysam/htslib versions report a second failure on close
                    # after a corrupt block. Keep the existing read error so the
                    # CLI can write the failed sample's summary and exit 1.
                    if self.passthrough is None or self.passthrough.input_error is None:
                        raise
