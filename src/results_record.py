"""Import retained results into a consumer's result records and render them.

A consumer keeps one directory of result records: `<slug>.json` is the one
source of one machine's results, one record per profile, a session part and
a capability part, each the harnesses' own row projection (`--show FILE
--format row`) of a retained document with the engine version its model
identity states (`runtime_version`, null when it states none), plus hand-set
fields an import never touches. `<slug>.md` is hand-written prose with the tables rendered between
`<!-- results:NAME -->` markers, NAME one of the tables `TABLES` renders:
the rule-made usage picks, the audit ranking, the interactive profiles and
the capability results, each narrow, with its long columns in collapsed
`<details>` tables. `runtimes.json` in the same directory maps
each runtime the consumer serves to its display label:

    {"vllm": {"label": "vLLM", "harness": "vllm-cuda"},
     "ollama": {"label": "Ollama", "kv_pool": "allocated"}}

`harness` names the runtime as a row reports it, where it differs from the
consumer's name; `kv_pool: allocated` marks a runtime whose KV figure is an
allocation rather than a fungible pool. This module holds no machine,
runtime or model data of its own.

    python -m results_record import DIR SLUG FILE PROFILE...   add or replace one part
    python -m results_record render DIR                        rewrite every page's tables

PROFILE lists the consumer's valid `<runtime>/<tag>` keys; an import whose
row names another profile is refused before anything is written.
"""

import json
from pathlib import Path
import re
import subprocess
import sys
import textwrap

# Hand-set per profile; an import creates them empty and never overwrites them.
HAND = ("role", "tier", "engine", "campaign", "note")
ROLES = ("audit", "interactive")

# Retained document protocol: record part and the harness module projecting it.
# A session of any other protocol stays in its record but never ranks; a
# capability row of one keeps its verdict, and its score is never shown.
PARTS = {"audit-v4": ("session", "audit_bench"),
         "capability-v4": ("capability", "capability_check")}

MARKER = re.compile(r"(<!-- results:(\w+) -->\n).*?(<!-- /results:\2 -->)", re.S)


def runtimes(directory: Path) -> dict:
    path = directory / "runtimes.json"
    if not path.exists():
        sys.exit(f"no runtime map {path}")
    return json.loads(path.read_text())


def load(directory: Path, slug: str) -> dict:
    path = directory / f"{slug}.json"
    return json.loads(path.read_text()) if path.exists() else {"profiles": {}}


def save(directory: Path, slug: str, records: dict) -> None:
    (directory / f"{slug}.json").write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")


def project(file: str) -> tuple[str, dict]:
    """The harness's row of one retained document, through its public CLI.

    FILE is a path or a name as `--list` prints it, which only the harness
    resolves, so each harness is asked in turn.
    """
    errors = []
    for part, module in PARTS.values():
        show = [sys.executable, "-m", module, "--show", file, "--format"]
        done = subprocess.run([*show, "row"], capture_output=True, text=True)
        if not done.returncode:
            document = json.loads(subprocess.check_output([*show, "json"], text=True))
            return part, {**json.loads(done.stdout), "runtime_version": runtime_version(document)}
        errors.append(done.stderr.strip() or f"{module} --show failed")
    sys.exit("\n".join(errors))


def runtime_version(document: dict) -> str | None:
    """The engine version the adapter states in the document's model identity."""
    identity = document.get("identity") or document.get("metadata", {}).get("model_identity")
    return (identity or {}).get("runtime_version")


def runtime_of(names: dict, reported: str) -> str:
    """The consumer's runtime name for one a row reports."""
    for name, entry in names.items():
        if entry.get("harness", name) == reported:
            return name
    sys.exit(f"runtime {reported!r} is not in runtimes.json")


def import_row(directory: Path, slug: str, file: str, profiles: list[str]) -> None:
    if not (directory / f"{slug}.md").exists():
        sys.exit(f"no page {directory / slug}.md; write the page before importing into it")
    part, row = project(file)
    key = f"{runtime_of(runtimes(directory), row['runtime'])}/{row['tag']}"
    if key not in profiles:
        sys.exit(f"{file}: {key} is not a profile of this repository")
    records = load(directory, slug)
    record = records["profiles"].setdefault(key, {field: None for field in HAND})
    # A profile's two rows describe one artifact: a row for another identity
    # makes the other part stale, so it is dropped until that artifact is
    # measured again.
    other = "capability" if part == "session" else "session"
    if record.get(other) and record[other]["model_identity"] != row["model_identity"]:
        print(f"{slug}: {key} {other} {record[other]['artifact']} dropped: it measured "
              f"{record[other]['model_identity']}, not {row['model_identity']}")
        record[other] = None
    old = record.get(part)
    record[part] = row
    save(directory, slug, records)
    print(f"{slug}: {key} {part} " + (f"{old['artifact']} -> " if old else "") + row["artifact"])


# --- rendering ---
#
# A page reads on a normal screen: each table keeps to a few short columns,
# the long or diagnostic ones (artifact names, models, per-stream rates, the
# feature grid) go into collapsed detail tables, and rows that do not rank
# get a table of their own with the reason.

def number(value, places: int) -> str:
    return "--" if value is None else f"{value:,.{places}f}"


def ordered(streams: dict) -> list[tuple[str, dict]]:
    return sorted(streams.items(), key=lambda item: int(item[0]))


def at_1x(session: dict, field: str, places: int) -> str:
    section = session["streams"].get("1")
    return number(section[field], places) if section else "--"


def complete(session: dict) -> str:
    cells = [(count, f"{section['sessions'] - section['sessions_incomplete']}/{section['sessions']}")
             for count, section in ordered(session["streams"])]
    return cells[0][1] if len(cells) == 1 else ", ".join(f"{count}x {text}" for count, text in cells)


def kv_pool(entry: dict, session: dict) -> str:
    text = number(session["kv_pool_tokens"], 0)
    return f"{text} allocated" if entry.get("kv_pool") == "allocated" else text


def reference(session: dict) -> str:
    ref = session["reference"]
    return f"{number(ref['pp512'], 0)} / {number(ref['tg128'], 1)}" if ref else "--"


def best(session: dict) -> float | None:
    optimal = session["optimal_streams"]
    return session["streams"][str(optimal)]["sessions_per_hour"] if optimal else None


def weighted(record: dict, count) -> float | None:
    """score^2*s/h at one stream count: sessions/h times the vuln score squared."""
    section = record["session"]["streams"].get(str(count))
    if not section or not scored(record.get("capability")):
        return None
    return max(vuln_score(record["capability"]), 0) ** 2 * section["sessions_per_hour"]


def range_text(session: dict, count) -> str:
    section = session["streams"].get(str(count)) if count else None
    bounds = section and section.get("sessions_per_hour_range")
    return f"{number(bounds[0], 2)}-{number(bounds[1], 2)}" if bounds else "--"


def measured(row: dict) -> str:
    """The run date: the row's own, else the one its artifact name starts with."""
    if row.get("measured"):
        return row["measured"]
    found = re.match(r"(\d{4})(\d{2})(\d{2})T", row.get("artifact") or "")
    return "-".join(found.groups()) if found else "--"


def ranked(record: dict) -> bool:
    session, capability = record.get("session"), record.get("capability")
    return bool(session and capability and capability["status"] == "passed"
                and session["protocol"] in PARTS and scored(capability)
                and session["publishable"] and session["optimal_streams"])


def scored(capability: dict | None) -> bool:
    return bool(capability and capability["protocol"] in PARTS
                and capability["audit_aptitude"].get("scored"))


def vuln_score(capability: dict) -> float:
    """The score without its last float digits, so that equal scores tie."""
    return round(capability["audit_aptitude"]["vuln_score"], 6)


def score(capability: dict | None) -> str:
    if not capability:
        return "--"
    aptitude = capability["audit_aptitude"]
    if not aptitude.get("scored"):
        return "not scored"
    if capability["protocol"] not in PARTS:
        return "re-measure"
    low, high = aptitude["interval"]
    return f"{vuln_score(capability):+.2f} [{low:+.2f}, {high:+.2f}]"


def flagged(capability: dict | None, side: str, field: str = "reported") -> str:
    """Of one side's cases how many the model reported: the vulnerabilities
    it found ("real") or its false alarms ("safe"); or how many are unjudged."""
    if not scored(capability):
        return "--"
    counts = capability["audit_aptitude"]["vuln_cases"][side]
    return f"{counts[field]}/{counts['cases']}"


def table(headers: list[str], rows: list[list[str]]) -> list[str]:
    align = ["--:" if header in NUMERIC else "--" for header in headers]
    return ["| " + " | ".join(row) + " |" for row in (headers, align, *rows)]


def details(summary: str, lines: list[str]) -> list[str]:
    """A collapsed table: GitHub renders the markdown inside <details>."""
    return ["", "<details>", f"<summary>{summary}</summary>", "", *lines, "", "</details>"]


NUMERIC = {"#", "Context", "Slots", "KV pool", "`score^2*s/h`", "`score^2*s/h` 1x",
           "Sessions/h", "Sessions/h 1x", "Vulns found", "False alarms", "Out tok/session",
           "Prefill tok/s", "Report decode tok/s"}


def label(names: dict, key: str) -> str:
    runtime = key.split("/", 1)[0]
    if runtime not in names:
        sys.exit(f"runtime {runtime!r} of {key} is not in runtimes.json")
    return names[runtime]["label"]


def engine(names: dict, key: str, row: dict | None) -> str:
    """The runtime's label with the version the row ran on, a commit cut short."""
    version = re.sub(r"\b([0-9a-f]{7})[0-9a-f]{33}\b", r"\1",
                     (row or {}).get("runtime_version") or "")
    return f"{label(names, key)} {version}".rstrip()


def name(key: str) -> str:
    return f"`{key.split('/', 1)[1]}`"


def notes(keys: list[str], profiles: dict) -> list[str]:
    lines = [f"- {name(key)}: {profiles[key]['note']}" for key in keys if profiles[key]["note"]]
    return ["", *lines] if lines else []


def why_not_ranked(record: dict) -> str:
    session, capability = record.get("session"), record.get("capability")
    if not capability:
        return "no Capability Check"
    if capability["status"] != "passed":
        return f"Capability Check {compatibility(capability)}"
    if not session:
        return "no session"
    if session["protocol"] not in PARTS:
        return f"measured under {session['protocol']}; re-measure"
    if not session["publishable"]:
        return "not publishable (" + (", ".join(session["publication_reasons"]) or "provenance") + ")"
    if not session["optimal_streams"]:
        return "no stream count completed 3/4 of its sessions"
    return f"vuln score: {score(capability)}"


def operating_point(session: dict) -> str:
    optimal = session["optimal_streams"]
    return f"{number(best(session), 2)} @{optimal}x" if optimal else "--"


def session_details(names: dict, keys: list[str], profiles: dict) -> list[str]:
    """The collapsed detail tables shared by the audit and interactive tables."""
    with_session = [key for key in keys if profiles[key].get("session")]
    if not with_session:
        return []
    point = [[name(key), f"`{profiles[key]['session']['model']}`", profiles[key]["engine"],
              number(profiles[key]["session"]["configured_context"], 0),
              str(profiles[key]["session"]["active_slots"]),
              kv_pool(names[key.split("/", 1)[0]], profiles[key]["session"]),
              complete(profiles[key]["session"])] for key in with_session]
    rates = [[name(key), at_1x(profiles[key]["session"], "output_tokens_per_session", 0),
              at_1x(profiles[key]["session"], "prefill_tokens_per_second", 1),
              at_1x(profiles[key]["session"], "report_decode_tokens_per_second", 1),
              reference(profiles[key]["session"])] for key in with_session]
    runs = [[name(key), profiles[key]["tier"],
             range_text(profiles[key]["session"], profiles[key]["session"]["optimal_streams"]),
             flagged(profiles[key].get("capability"), "real", "unjudged"),
             flagged(profiles[key].get("capability"), "safe", "unjudged"),
             measured(profiles[key]["session"])] for key in with_session]
    evidence = [[name(key), f"`{profiles[key]['session']['artifact']}`"] for key in with_session]
    return (details("Tier, measured range, unjudged cases and date", table(
                ["Profile", "Tier", "Sessions/h range", "Unjudged real", "Unjudged safe",
                 "Measured"], runs))
            + details("Model, operating point and completed sessions", table(
                ["Profile", "Model", "Engine", "Context", "Slots", "KV pool", "Complete"], point))
            + details("Rates at one stream", table(
                ["Profile", "Out tok/session", "Prefill tok/s", "Report decode tok/s",
                 "pp512 / tg128"], rates))
            + details("Session JSON per row", table(["Profile", "Session JSON"], evidence)))


SCORE_HEADERS = ["Vuln score [95% CI]", "Vulns found", "False alarms"]


def score_cells(record: dict) -> list[str]:
    capability = record.get("capability")
    return [score(capability), flagged(capability, "real"), flagged(capability, "safe")]


def by_weight(keys: list[str], profiles: dict, count_of) -> list[str]:
    """Highest score^2*s/h first, the rows without one last."""
    def order(key: str) -> tuple:
        value = weighted(profiles[key], count_of(key))
        return value is None, -(value or 0), key
    return sorted(keys, key=order)


def audit_table(names: dict, profiles: dict) -> list[str]:
    def optimal(key: str) -> int:
        return profiles[key]["session"]["optimal_streams"]

    keys = [key for key, record in profiles.items() if record["role"] == "audit"]
    order = by_weight([key for key in keys if ranked(profiles[key])], profiles, optimal)
    rows = [[str(rank), name(key), engine(names, key, profiles[key]["session"]),
             f"{number(weighted(profiles[key], optimal(key)), 1)} @{optimal(key)}x",
             number(weighted(profiles[key], 1), 1), operating_point(profiles[key]["session"]),
             at_1x(profiles[key]["session"], "sessions_per_hour", 2),
             *score_cells(profiles[key])] for rank, key in enumerate(order, 1)]
    lines = table(["#", "Profile", "Runtime", "`score^2*s/h`", "`score^2*s/h` 1x",
                   "Sessions/h", "Sessions/h 1x", *SCORE_HEADERS],
                  rows) if rows else ["No ranked profile yet."]
    rest = sorted(key for key in keys if not ranked(profiles[key]))
    if rest:
        lines += ["", "Not ranked:", ""] + table(
            ["Profile", "Runtime", "Sessions/h", "Why"],
            [[name(key), engine(names, key, profiles[key].get("session")),
              operating_point(profiles[key]["session"]) if profiles[key].get("session") else "--",
              why_not_ranked(profiles[key])] for key in rest])
    return lines + session_details(names, order + rest, profiles) + notes(order + rest, profiles)


def interactive_table(names: dict, profiles: dict) -> list[str]:
    """The interactive profiles at one stream, the way they are used."""
    keys = by_weight([key for key, record in profiles.items()
                      if record["role"] == "interactive" and record.get("session")],
                     profiles, lambda key: 1)
    rows = [[str(place) if weighted(profiles[key], 1) is not None else "--", name(key),
             engine(names, key, profiles[key]["session"]), number(weighted(profiles[key], 1), 1),
             at_1x(profiles[key]["session"], "sessions_per_hour", 2),
             *score_cells(profiles[key])] for place, key in enumerate(keys, 1)]
    return (table(["#", "Profile", "Runtime", "`score^2*s/h` 1x", "Sessions/h 1x",
                   *SCORE_HEADERS], rows)
            + session_details(names, keys, profiles) + notes(keys, profiles))


def picks(names: dict, profiles: dict) -> list[str]:
    """The rule-made picks: the ranked rows' highest score^2*s/h, at each
    row's best stream count and at one stream."""
    keys = [key for key, record in profiles.items() if record["role"] == "audit" and ranked(record)]
    if not keys:
        return ["No ranked profile yet."]

    def pick(use: str, count_of) -> str:
        top = by_weight(keys, profiles, count_of)[0]
        count = count_of(top)
        value = number(weighted(profiles[top], count), 1)
        return (f"**{use}:** {name(top)} ({label(names, top)}), `score^2*s/h` {value} at "
                + ("one stream." if count == 1 else f"{count} streams."))

    items = [pick("Many agents in parallel",
                  lambda key: profiles[key]["session"]["optimal_streams"])]
    if any(weighted(profiles[key], 1) is not None for key in keys):
        items.append(pick("One agent at a time", lambda key: 1))
    return [textwrap.fill(item, 79, initial_indent="- ", subsequent_indent="  ",
                          break_on_hyphens=False) for item in items]


def compatibility(capability: dict) -> str:
    why = ", ".join(capability["failed_checks"] or []) or ("halted" if capability["halted"] else "")
    return f"{capability['status']} ({why})" if why else capability["status"]


FEATURES = (("thinking_disabled", "thinking off"), ("tool_call", "tool call"),
            ("streaming_tool_call", "streaming tool call"), ("tool_round_trip", "tool loop"),
            ("structured_json", "JSON"))


def exceptions(capability: dict) -> str:
    """Every capability fact that is not the plain pass, or "none"."""
    features = capability["features"] or {}
    found = [f"{text} {features[key]}" for key, text in FEATURES
             if features.get(key, "supported") != "supported"]
    for check in ("identity_check", "reasoning"):
        if capability[check] != "passed":
            found.append(f"{check.replace('_', ' ')} {capability[check]}")
    if capability["unaided_document"] not in (None, "valid"):
        found.append(f"unaided document {capability['unaided_document']}")
    schema = features.get("json_schema", "--")
    if schema != "supported":
        found.append(f"schema {capability['schema_enforcement']} ({schema})")
    return "; ".join(found) or "none"


def capability_table(names: dict, profiles: dict) -> list[str]:
    def aptitude(record: dict) -> str:
        capability = record["capability"]
        details_ = capability["audit_aptitude"]
        sound = (f"sound {details_['sound_samples']} of {details_['judged_samples']}"
                 if details_.get("scored") else "")
        # A ranked or listed audit row shows its score in the audit table.
        shown = score(capability) if record["role"] != "audit" or not details_.get("scored") else ""
        return "; ".join(part for part in (shown, sound) if part) or "--"

    def clean(capability: dict) -> str:
        if capability["clean_rate"] is None:
            return "--"
        text = f"{capability['clean_samples']} of {capability['samples']}"
        if capability["fitness_samples"]:
            text += f"; fitness {capability['fitness_clean']} of {capability['fitness_samples']}"
        return text

    keys = sorted((key for key, record in profiles.items() if record.get("capability")),
                  key=lambda key: (profiles[key]["role"] != "audit",
                                   not ranked(profiles[key]), key))
    rows = [[engine(names, key, profiles[key]["capability"]), name(key), compatibility(profiles[key]["capability"]),
             clean(profiles[key]["capability"]), exceptions(profiles[key]["capability"]),
             aptitude(profiles[key])] for key in keys]
    evidence = [[name(key), "yes" if profiles[key]["campaign"] else "no",
                 f"`{(profiles[key]['capability']['model_identity'] or '--')[:12]}`",
                 measured(profiles[key]["capability"]),
                 f"`{profiles[key]['capability']['artifact']}`"] for key in keys]
    return (table(["Runtime", "Profile", "Compatibility", "Clean samples", "Exceptions",
                   "Audit aptitude"], rows)
            + details("Campaign, identity and capability JSON per row", table(
                ["Profile", "Campaign", "Model identity", "Measured", "Capability JSON"],
                evidence)))


TABLES = {"picks": picks, "audit": audit_table, "interactive": interactive_table,
          "capability": capability_table}


def unset(record: dict) -> list[str]:
    return [field for field in ("role", "tier", "engine", "campaign") if record.get(field) is None]


def check(slug: str, profiles: dict) -> None:
    for key, record in profiles.items():
        if unset(record):
            sys.exit(f"{slug}.json {key}: set {', '.join(unset(record))} by hand")
        if record["role"] not in ROLES:
            sys.exit(f"{slug}.json {key}: role must be one of {ROLES}")


def page(directory: Path, slug: str) -> str:
    """The page with its tables rendered from its record."""
    names = runtimes(directory)
    profiles = load(directory, slug)["profiles"]
    check(slug, profiles)
    text = (directory / f"{slug}.md").read_text()

    def fill(match: re.Match) -> str:
        if match.group(2) not in TABLES:
            sys.exit(f"{slug}.md: unknown table marker {match.group(2)!r}")
        lines = TABLES[match.group(2)](names, profiles)
        return match.group(1) + "\n" + "\n".join(lines) + "\n\n" + match.group(3)

    return MARKER.sub(fill, text)


def pages(directory: Path) -> dict[Path, str]:
    found = sorted(directory.glob("*.md"))
    if not found:
        sys.exit(f"no pages in {directory}")
    return {path: page(directory, path.stem) for path in found}


def main(argv: list[str]) -> None:
    if argv[:1] == ["import"] and len(argv) >= 5:
        directory = Path(argv[1])
        import_row(directory, argv[2], argv[3], argv[4:])
        new = [key for key, record in load(directory, argv[2])["profiles"].items() if unset(record)]
        if new:
            print(f"set the hand fields of {', '.join(new)} in {argv[2]}.json, then render")
            return
    elif len(argv) == 2 and argv[0] == "render":
        directory = Path(argv[1])
    else:
        sys.exit(__doc__)
    for path, text in pages(directory).items():
        path.write_text(text)


if __name__ == "__main__":
    main(sys.argv[1:])
