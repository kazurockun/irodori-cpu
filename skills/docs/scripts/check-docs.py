"""Checks irodori-cpu's README.md, README.en.md and docs/*.md for what a reader of GitHub's page would trip on.

    python3 skills/docs/scripts/check-docs.py [--fix] [REPOSITORY]

- In the Japanese pages (README.md, docs/*.md): a paragraph or list item broken over lines, which GitHub shows as a
  space inside Japanese text, and a space between a number and the Japanese word next to it (「20 文」「は 0.374」).
- In every page: a relative link to a file that does not exist, or to a heading it does not have.
- README.md against README.en.md: the same number of sections, tables, table rows and code blocks.

Prints one line per problem as FILE:LINE: message, and exits with 1 if there is any. --fix first removes the spaces
between numbers and Japanese, outside code, and reports what is left.
"""
import os
import re
import sys

args = [a for a in sys.argv[1:] if a != "--fix"]
fix = "--fix" in sys.argv[1:]
root = os.path.abspath(args[0] if args else ".")
JA = re.compile(r"[ぁ-んァ-ヶー一-龠々]")
OPEN = re.compile(r"[ぁ-んァ-ヶー一-龠々、。(（「]")
NUMBER = re.compile(r"(?<![\w.\-/+])\d+(?:\.\d+)?")
problems = []


def spaced_numbers(line):
    """Each number that sits among Japanese words with a space beside it: its span with the spaces around it."""
    for m in NUMBER.finditer(line):
        before, after = line[:m.start()], line[m.end():]
        left_space = before.endswith(" ") and OPEN.match(before[-2:-1] or "")
        left = before == "" or OPEN.match(before[-1:]) or left_space
        right_space = after.startswith(" ") and JA.match(after[1:2] or "")
        right = JA.match(after[:1] or "") or right_space
        if left and right and (left_space or right_space):
            yield m.start() - (1 if left_space else 0), m.end() + (1 if right_space else 0), m.group()


def unspaced(line):
    """The line with those spaces removed, outside code spans."""
    pieces = re.split(r"(`[^`]*`)", line)
    for i in range(0, len(pieces), 2):
        text = pieces[i]
        for start, end, number in reversed(list(spaced_numbers(text))):
            text = text[:start] + number + text[end:]
        pieces[i] = text
    return "".join(pieces)


def pages():
    names = ["README.md", "README.en.md"]
    docs = os.path.join(root, "docs")
    if os.path.isdir(docs):
        names += sorted(os.path.join("docs", n) for n in os.listdir(docs) if n.endswith(".md"))
    return [n for n in names if os.path.exists(os.path.join(root, n))]


def prose(lines):
    """Each line with its number, outside code blocks, with code spans blanked."""
    fenced = False
    for n, line in enumerate(lines, 1):
        if line.startswith("```"):
            fenced = not fenced
            continue
        if not fenced:
            yield n, re.sub(r"`[^`]*`", "``", line)


def slug(heading):
    text = re.sub(r"<[^>]+>|`", "", heading).strip().lower()
    return re.sub(r"\s", "-", re.sub(r"[^\w\- ]", "", text))


def anchors(path):
    return {slug(line.lstrip("#")) for _, line in prose(open(path, encoding="utf-8").read().splitlines()) if line.startswith("#")}


def structural(line):
    return not line.strip() or line.lstrip().startswith(("#", "|", "<", ">")) or re.match(r"\s*([-*]|\d+\.) ", line)


def check_japanese(name, lines):
    previous = ""
    for n, line in prose(lines):
        if line.strip() and not structural(line) and previous.strip() and not previous.lstrip().startswith(("#", "|", "<")):
            problems.append(f"{name}:{n}: a paragraph or list item goes on from the line before; join them into one line")
        for start, end, _ in spaced_numbers(line):
            problems.append(f"{name}:{n}: a space between a number and Japanese: 「{line[max(0, start - 4):end + 4]}」")
        previous = line


def check_links(name, lines):
    for n, line in prose(lines):
        for target in re.findall(r"\]\(([^)\s]+)\)|(?:href|src)=\"([^\"]+)\"", line):
            target = target[0] or target[1]
            if re.match(r"[a-z]+:", target):
                continue
            path, _, anchor = target.partition("#")
            full = os.path.normpath(os.path.join(root, os.path.dirname(name), path)) if path else os.path.join(root, name)
            if not os.path.exists(full):
                problems.append(f"{name}:{n}: the link {target} names no file")
            elif anchor and full.endswith(".md") and anchor.lower() not in anchors(full):
                problems.append(f"{name}:{n}: the link {target} names no heading of {os.path.relpath(full, root)}")


def shape(lines):
    text = [line for _, line in prose(lines)]
    tables = sum(1 for i, line in enumerate(text) if line.startswith("|") and (i == 0 or not text[i - 1].startswith("|")))
    return {
        "sections": sum(1 for line in text if line.startswith("## ")),
        "tables": tables,
        "table rows": sum(1 for line in text if line.startswith("|")),
        "code blocks": sum(1 for line in lines if line.startswith("```")) // 2,
    }


for name in pages():
    path = os.path.join(root, name)
    lines = open(path, encoding="utf-8").read().splitlines()
    if fix and name != "README.en.md":
        fenced = False
        for i, line in enumerate(lines):
            fenced = fenced != line.startswith("```")
            if not fenced and not line.startswith("```"):
                lines[i] = unspaced(line)
        open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    if name != "README.en.md":
        check_japanese(name, lines)
    check_links(name, lines)
if os.path.exists(os.path.join(root, "README.en.md")):
    ja, en = (shape(open(os.path.join(root, n), encoding="utf-8").read().splitlines()) for n in ("README.md", "README.en.md"))
    for key in ja:
        if ja[key] != en[key]:
            problems.append(f"README.en.md: {en[key]} {key}, where README.md has {ja[key]}")

print("\n".join(problems) if problems else "the docs are fine")
sys.exit(1 if problems else 0)
