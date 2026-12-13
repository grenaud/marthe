"""Root pytest configuration: never write outside the project.

pytest's assertion rewriting writes .pyc caches next to rewritten modules, which can be in the
user's site-packages (outside the project).  Disable bytecode writing for test runs.
"""
import sys

sys.dont_write_bytecode = True
