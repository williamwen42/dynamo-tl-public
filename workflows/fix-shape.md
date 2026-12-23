# Fix shape: is the change too complicated, or too specific?

Read by `agents/dynamo-review.md` for every diff that changes behavior or adds a
type, helper or test, and by `commands/fix.md` / `agents/dynamo-impl.md` before a
candidate is staged. A correct change can still fail either question.

First list, for yourself, every condition the diff adds (including names in a
table and early-exit checks) and every construct it adds (type, helper, state,
loop, test). Put each condition through "Too specific" and each construct through
"Too complicated"; do not stop at the first hit. "Neither" is a normal answer and
needs one line.

## Too complicated
Look for these, and search the tree before claiming one:
- **New construct that existing machinery covers.** For each new class, helper,
  flag, state field, guard or cache: which existing one could carry it, and what
  would break? A subclass that only toggles a policy, or that exists to share a
  few lines, usually does not earn its place.
- **The same condition at many sites.** One type or flag tested across files or
  VT families belongs in its own representation or at one choke point.
- **Work done twice.** A value converted, grouped, looked up or scanned again
  after a caller or fallback already did it.
- **Leftovers.** Branches, parameters, casts or helpers no live caller needs,
  including ones an earlier revision of this change needed.
- **Test out of proportion.** A large test for a small change, mocks where a
  plain call would do, new fixtures or helpers where an existing test extends,
  or new tests for a refactor that existing tests already pin.
- **Fixes on fixes.** Most of the diff handles cases found in review rather than
  the original problem, or a mechanical migration keeps needing behavior fixes.
  Consider restarting from what was learned, or leaving the awkward site as is.

A finding names the concrete simpler form, the lines it removes, and why behavior
is unchanged (tests run on it, or the invariant that makes it equivalent). Fewer
lines alone is not a reason: do not trade away a guard, a tested case or clarity.

## Too specific
Write the root cause in one sentence without the repro's type, op, rank, name or
config. If the change's condition is narrower than that sentence, it is suspect:
- it keys on an exact name, class, dtype, layout, rank, opcode sequence or
  argument position that stands in for the property that matters;
- it patches the caller in the report while siblings reach the same defect;
- a suppression or graph break names one function when a rule for the family, or
  an existing suppression mechanism, already says it;
- an optimization fires only in the measured case though its precondition holds
  more widely.

Vary the repro along the suspicious condition (another type, rank, call form or
wrapper) and run it, on the base too. A finding needs either a sibling that still
fails for the SAME cause, or, for an optimization, one that still pays the cost.
Propose the condition that states the property, and check it on a case that must
NOT match: a wider rule that adds graph breaks, guards, recompiles or a wrong
result elsewhere is worse than the narrow one.

## Limits
- Generalize to the root cause, not past it. A sibling needing a different
  assumption is a follow-up, and two narrow sites are right when the runtime
  really has two representations. A narrow containment that says so is fine.
- When the two questions pull apart, prefer the version with fewer concepts that
  still covers the root cause.
- Severity: nonblocking by default. Blocking only when the narrowness leaves
  behavior the PR claims to fix still wrong under the SEVERITY RUBRIC. Never a
  bare "consider simplifying": without the concrete form or the failing sibling,
  drop it. Write up the two strongest; give any others that meet this bar one
  line each.
