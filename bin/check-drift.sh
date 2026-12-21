#!/usr/bin/env bash
# Drift detector for the Dynamo TL knowledge base.
# For each KB doc, list the pytorch files it cites (path:line) that CHANGED since
# that doc was last verified (per-doc baseline in verified.json). Output is a
# worklist of possibly stale docs. Mechanical only (git + citation parsing) - it
# flags likely staleness, it does not read code.
#
# RANKING: SCORE = sum over cited files of (commits to it since the baseline) *
# (times the doc cites it). Each citation has roughly one chance per commit of
# having been invalidated, so the score estimates EXPECTED STALE CITATIONS.
# Commits/files/age are also shown, unweighted, so the score stays auditable.
#
# CITATION RESOLUTION. A citation's path part resolves as:
#   - exact tracked path        -> resolved (preferred style)
#   - contains a `/`            -> SUFFIX match against tracked files; unique wins.
#   - bare basename             -> resolved ONLY if unambiguous: unique across torch/,
#                                  or unique within torch/_dynamo/ (this is a Dynamo
#                                  KB, so a bare cite reads as the _dynamo one).
#   - otherwise                 -> UNRESOLVED, reported at the end rather than silently
#                                  dropped, so ambiguity is visible not inflationary.
#
# A doc that cites ONE file heavily may declare it once and use bare `:NNN` anchors:
#     <!-- cite-default: torch/_dynamo/symbolic_convert.py -->
# The declared path counts as cited. Without the marker such a doc parses to ZERO
# citations and can never rank at all - so a doc with many bare anchors and no
# marker is reported as a WARNING.
set -eu
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/config.env" ] && . "$ROOT/config.env"
REPO="${PYTORCH_SYNC_REPO:-${PYTORCH_REPO:-$HOME/pytorch}}"

ROOT="$ROOT" REPO="$REPO" python3 - <<'PY'
import collections, json, os, re, subprocess, time

ROOT = os.environ["ROOT"]
REPO = os.environ["REPO"]
VF = os.path.join(ROOT, "verified.json")


def git(*args):
    r = subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True)
    return r.stdout.splitlines()


head = git("rev-parse", "--short", "HEAD")[0]
tracked = [f for f in git("ls-files", "torch/") if f.endswith((".py", ".cpp"))]
n_all = collections.Counter(os.path.basename(f) for f in tracked)
n_dyn = collections.Counter(
    os.path.basename(f) for f in tracked if f.startswith("torch/_dynamo/")
)
tracked_set = set(tracked)
# Suffix index: every trailing path segment sequence -> the files ending with it.
by_suffix: dict[str, list[str]] = collections.defaultdict(list)
for f in tracked:
    parts = f.split("/")
    for i in range(1, len(parts)):
        by_suffix["/".join(parts[i:])].append(f)

CITE = re.compile(r"[A-Za-z0-9_./-]+\.(?:py|cpp):[0-9]+")
# A bare `:NNN` anchor: colon+digits NOT preceded by a path character.
BARE_ANCHOR = re.compile(r"(?<![A-Za-z0-9_./-]):[0-9]+\b")
CITE_DEFAULT = re.compile(r"<!--\s*cite-default:\s*(\S+?)\s*-->")
SHA = re.compile(r"[0-9a-f]{40}")

docs = json.load(open(VF))["docs"]

diff_cache: dict[str, collections.Counter] = {}
age_cache: dict[str, int] = {}
rows = []
amb_bare: dict[str, set[str]] = {}
amb_partial: dict[str, set[str]] = {}
unmatched: dict[str, set[str]] = {}
missing_default: list[tuple[str, int, int]] = []
cite_totals: dict[str, collections.Counter] = {}
now = time.time()

for doc in sorted(docs):
    path = os.path.join(ROOT, "kb", doc)
    base = docs[doc]
    if not os.path.isfile(path):
        continue
    if not base:
        cite_totals[doc] = collections.Counter()
        rows.append((10**9, 999, 999, 9999, doc, ["NEVER VERIFIED (no baseline)"]))
        continue
    if base not in diff_cache:
        # One log pass per baseline gives PER-FILE commit counts, which the weighted
        # score needs; a plain --name-only diff only says "changed at all".
        counts: collections.Counter = collections.Counter()
        for line in git("log", "--pretty=format:%H", "--name-only",
                        f"{base}..HEAD", "--", "torch/"):
            if line and not SHA.fullmatch(line):
                counts[line] += 1
        diff_cache[base] = counts
        ts = git("log", "-1", "--format=%ct", base)
        age_cache[base] = int((now - int(ts[0])) / 86400) if ts else -1
    changed = diff_cache[base]
    if not changed:
        continue

    text = open(path, encoding="utf-8", errors="replace").read()
    # Count OCCURRENCES, not distinct paths: how often a doc cites a file is the
    # weight the score needs. Resolution is memoized per raw citation so an
    # ambiguity is still reported once, not once per occurrence.
    cite_counts: collections.Counter = collections.Counter()
    resolved: dict[str, str] = {}
    for c in (m.rsplit(":", 1)[0] for m in CITE.findall(text)):
        if c not in resolved:
            resolved[c] = ""
            if c in tracked_set:
                resolved[c] = c
            elif "/" in c:
                hits = by_suffix.get(c.lstrip("./"), [])
                if len(hits) == 1:
                    resolved[c] = hits[0]
                elif len(hits) > 1:
                    amb_partial.setdefault(c, set()).add(doc)
                else:
                    unmatched.setdefault(c, set()).add(doc)
            elif n_all[c] == 1:
                resolved[c] = next(f for f in tracked if os.path.basename(f) == c)
            elif n_dyn[c] == 1:
                resolved[c] = next(
                    f for f in tracked
                    if f.startswith("torch/_dynamo/") and os.path.basename(f) == c
                )
            else:
                amb_bare.setdefault(c, set()).add(doc)
        if resolved[c]:
            cite_counts[resolved[c]] += 1
    cited = set(cite_counts)

    default = CITE_DEFAULT.search(text)
    if default:
        # Every bare anchor is a citation to the declared file, so it carries the
        # weight it earns - otherwise a single-file doc would score as if it cited
        # that file once.
        cite_counts[default.group(1)] += max(len(BARE_ANCHOR.findall(text)), 1)
        cited.add(default.group(1))
    else:
        # Bare `:NNN` anchors are fine when they refine a file the same paragraph
        # already cited by full path - that file is resolved either way. They only
        # HIDE a file when they are its sole reference, which shows up as a doc with
        # many anchors and almost nothing resolved.
        n_anchors = len(BARE_ANCHOR.findall(text))
        if n_anchors >= 20 and len(cited) <= 2:
            missing_default.append((doc, n_anchors, len(cited)))

    cite_totals[doc] = cite_counts
    hits = sorted(f for f in cited if changed[f])
    if not hits:
        continue
    score = sum(changed[f] * cite_counts[f] for f in hits)
    n_commits = len(git("rev-list", f"{base}..HEAD", "--", *hits))
    rows.append((score, n_commits, len(hits), age_cache[base], doc, hits))

rows.sort(key=lambda r: (-r[0], -r[3], r[4]))

print(f"Dynamo KB drift report (pytorch HEAD {head})")
print("  score = sum over cited files of (commits to it) * (times the doc cites it),")
print("  i.e. expected stale citations. commits/files/age shown unweighted.")
print()
if not rows:
    print("All docs current - no cited files changed since their baselines.")
else:
    for score, n_commits, n_files, age, doc, files in rows:
        print(f"  {score:6d}  {n_commits:4d} commits  {n_files:2d} files  {age:4d}d  {doc}")
        for f in files:
            print(f"                                            {f}  (x{cite_totals[doc][f]})")

if missing_default:
    print()
    print("WARNING - doc leans on bare `:NNN` anchors but resolves almost nothing, so")
    print("it cannot rank. Declare its file: <!-- cite-default: PATH -->")
    for doc, n, c in sorted(missing_default, key=lambda x: -x[1]):
        print(f"  {doc}  ({n} bare anchors, {c} files resolved)")

for label, table in (
    ("Ambiguous bare-basename citations (rewrite as full paths)", amb_bare),
    ("Ambiguous partial paths - suffix matches >1 file (qualify them)", amb_partial),
    ("Citations matching NO tracked torch/ file (typo, moved, or outside torch/)", unmatched),
):
    if table:
        print()
        print(f"{label}:")
        for c in sorted(table):
            print(f"  {c}  cited by: {', '.join(sorted(table[c]))}")

print()
print("Top-ranked docs are the most likely to be stale; check their cited code before relying on them.")
PY
