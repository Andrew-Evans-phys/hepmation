"""Rewrite the speed values of scene scripts written for v0.1.0.

v0.1.0 measured speed in the old "time speed" units, where the default was
0.3. Since then speed 1 is that old 0.3, so an old value v becomes v / 0.3.

    python -m hepmation.migrate_speed my_scenes.py [more.py ...] [--dry-run]

Changes `speed = v` (class attribute or keyword, e.g. self.set(speed=v)) and
`ramp('speed', v, ...)`. Writes a .bak copy next to each file it changes.
"""
import re
import shutil
import sys

SPEED_UNIT = 0.3
NUM = r'(\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)'
PATTERNS = [
    re.compile(r'(\bspeed\s*=\s*)' + NUM),
    re.compile(r'''(\bramp\(\s*['"]speed['"]\s*,\s*(?:to\s*=\s*)?)''' + NUM),
]


def fmt(v):
    s = f'{v:.6g}'
    return s if any(c in s for c in '.e') else s + '.0'


def migrate(text):
    changes = []

    def sub(m):
        old = m.group(2)
        new = fmt(float(old) / SPEED_UNIT)
        changes.append((old, new))
        return m.group(1) + new

    for p in PATTERNS:
        text = p.sub(sub, text)
    return text, changes


def main(argv):
    dry = '--dry-run' in argv
    files = [a for a in argv if a != '--dry-run']
    if not files:
        print(__doc__)
        return 2
    for f in files:
        with open(f, encoding='utf-8') as fh:
            src = fh.read()
        out, ch = migrate(src)
        if not ch:
            print(f'{f}: no speed values')
            continue
        print(f'{f}: ' + ', '.join(f'{a} -> {b}' for a, b in ch))
        if not dry:
            shutil.copyfile(f, f + '.bak')
            with open(f, 'w', encoding='utf-8') as fh:
                fh.write(out)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
