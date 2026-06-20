"""Durable incremental logging: append each result line to results/<name>.log and
flush immediately, so progress survives a kill / crash mid-run. Also prints to stdout.

Usage:  from jot import jot ;  jot("prop_authenticity", "init=20 -> final=22")
"""
import os


def jot(name, line):
    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", name + ".log")
    with open(path, "a", encoding="utf-8") as f:
        f.write(str(line).rstrip("\n") + "\n")
        f.flush()
    print(line, flush=True)
