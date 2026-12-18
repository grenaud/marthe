#!/usr/bin/env python3
"""Render a benchmark spec (or any text template) of paper/benchmarks by substituting ${NAME}
with the value of the environment variable NAME (envsubst-like, standard library only).

    render_spec.py TEMPLATE [-o OUT] [--set NAME=VALUE ...] [--list]

* Only the braced form ${NAME} is substituted (NAME = [A-Za-z_][A-Za-z0-9_]*); a bare $NAME is
  left as it is, and $${ writes a literal ${.
* Every referenced variable must be set and non-empty: otherwise nothing is written, the
  missing names are listed and the exit status is 2.
* --set NAME=VALUE overrides (or supplies) a variable for this call only.
* A rendered .json file must parse as JSON; a rendered .yaml / .yml file must parse as YAML
  when PyYAML is installed (bench/run_bench.py needs it for YAML specs anyway).
* Without -o the result goes to standard output; with -o it is written atomically.
* --list prints the variables the template uses and exits.

The benchmark specs use ${MARTHE_WORK}; job lists may also use ${MARTHE_DATA}
(see paper/env.example.sh).
"""
import argparse
import json
import os
import re
import sys

VAR = re.compile(r"\$(\$)?\{([A-Za-z_][A-Za-z0-9_]*)\}")


def names(text):
    return sorted({m.group(2) for m in VAR.finditer(text) if not m.group(1)})


def render(text, env):
    missing = [n for n in names(text) if not env.get(n)]
    if missing:
        raise KeyError(missing)

    def sub(m):
        if m.group(1):                       # $${NAME} -> literal ${NAME}
            return "${%s}" % m.group(2)
        return env[m.group(2)]
    return VAR.sub(sub, text)


def check_syntax(text, path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        json.loads(text)
    elif ext in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError:
            return
        yaml.safe_load(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("template")
    ap.add_argument("-o", "--out")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    with open(a.template) as fh:
        text = fh.read()
    if a.list:
        print("\n".join(names(text)))
        return 0
    env = dict(os.environ)
    for kv in a.set:
        if "=" not in kv:
            ap.error("--set needs NAME=VALUE, got %r" % kv)
        k, v = kv.split("=", 1)
        env[k] = v
    try:
        out = render(text, env)
    except KeyError as e:
        sys.stderr.write("render_spec.py: %s: unset variable(s): %s\n"
                         % (a.template, ", ".join(e.args[0])))
        return 2
    try:
        check_syntax(out, a.out or a.template)
    except Exception as e:   # noqa: BLE001 - report any parser error
        sys.stderr.write("render_spec.py: %s: rendered text does not parse: %s\n" % (a.template, e))
        return 3
    if a.out:
        d = os.path.dirname(os.path.abspath(a.out))
        os.makedirs(d, exist_ok=True)
        tmp = a.out + ".tmp"
        with open(tmp, "w") as fh:
            fh.write(out)
        os.replace(tmp, a.out)
    else:
        sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
