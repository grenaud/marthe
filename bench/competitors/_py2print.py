"""Mechanically convert the Python-2 `print ...` statements of the (untouched) original scripts to
Python-3 print(...) calls.  Nothing else is changed.  No python2 interpreter exists on this server.
usage: _py2print.py in.py out.py"""
import re
import sys


def convert(src):
    out = []
    for line in src.splitlines(True):
        m = re.match(r'^(\s*)print\s+(.*?)(\s*)$', line)
        if m and not m.group(2).startswith('('):
            out.append('%sprint(%s)\n' % (m.group(1), m.group(2)))
        else:
            out.append(line)
    return ''.join(out)


if __name__ == '__main__':
    open(sys.argv[2], 'w').write(convert(open(sys.argv[1]).read()))
