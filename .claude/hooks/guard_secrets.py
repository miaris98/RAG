"""Stops AI agents from reading, printing or writing API keys.

Claude Code runs this before every tool call, also for subagents (see .claude/settings.json).
It reads the call as JSON from standard input and prints a "deny" decision if the call
touches a secret file, prints secret variables, skips the commit scan or contains a key.
It never repeats a key in its message. This is one layer: it catches mistakes and simple
attacks, not a determined attacker who hides a file name inside a script.
"""

import json
import re
import sys

EXAMPLE_FILES = re.compile(r"\.env\.(?:example|sample|template)$")
SECRET_PATH = re.compile(
    r"""(?:^|[\s"'`=(<>/:,@])(
        \.env(?:\.[\w.-]+|\*)?
      | secrets/[^\s"'`)]*
      | [\w.*~/-]+\.(?:pem|key|p12|pfx)
      | id_(?:rsa|dsa|ecdsa|ed25519)
      | \.(?:netrc|pgpass)
      | \.ssh/(?!known_hosts|config\b)[^\s"'`)]*
      | \.aws/credentials
      | \.?credentials\.json
    )(?=$|[\s"'`)<>;|&,])""",
    re.VERBOSE | re.IGNORECASE,
)

KEY_SHAPES = {
    "an Anthropic key": r"sk-ant-[\w-]{20,}",
    "an OpenAI-style key": r"sk-(?!ant-)(?:proj-|svcacct-|lf-)?[A-Za-z0-9_-]{24,}",
    "a GitHub token": r"(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_\w{40,})",
    "an AWS access key": r"(?:AKIA|ASIA)[0-9A-Z]{16}",
    "a Google API key": r"AIza[\w-]{35}",
    "a Hugging Face token": r"hf_[A-Za-z0-9]{30,}",
    "a Slack token": r"xox[abeoprs]-[\w-]{20,}",
    "a Groq key": r"gsk_[A-Za-z0-9]{40,}",
    "a private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
}
PLACEHOLDER = re.compile(r"example|placeholder|dummy|fake|your[-_]|x{8,}", re.IGNORECASE)

SECRET_NAME = r"\w*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)\w*"
PRINTS_VARIABLE = re.compile(
    rf"^(?:echo|printf|write-output|write-host)\b.*\$(?:env:|\{{)?{SECRET_NAME}", re.IGNORECASE
)
DUMPS_ENVIRONMENT = re.compile(
    rf"^(?:env|printenv|export(?:\s+-p)?|declare\s+-[px]+|set)\s*$"
    rf"|^printenv\s+{SECRET_NAME}"
    rf"|\benv:(?:\\?\*?)?(?:\s|$)"
    rf"|\benv:\\?{SECRET_NAME}\s*$"
    rf"|GetEnvironmentVariables?\b"
    rf"|^docker(?:-|\s+)compose\b(?!.*\s(?:-q|--quiet|--services|--images)\b).*\sconfig\b"
    rf"|^gh\s+auth\s+(?:token|status\s+.*(?:-t\b|--show-token))",
    re.IGNORECASE,
)
SKIPS_SCAN = re.compile(
    r"--no-verify\b|\bSKIP=\S*gitleaks"
    r"|\bgit\b.*\scommit\s+(?:.*\s)?-[a-z]*n[a-z]*(?=\s|$)"
    r"|core\.hooksPath(?!\s+\.githooks\s*$)"
)
# These name a file without showing what is in it.
HARMLESS_WITH_SECRET_FILE = re.compile(
    r"^(?:ls|test|\[|echo|printf|stat|chmod|test-path|get-childitem|write-output|write-host"
    r"|git\s+(?:check-ignore|ls-files|status|log|commit|rm)|docker\s+compose|docker-compose)(?=\s|$)",
    re.IGNORECASE,
)
RUNS_ITS_INPUT = re.compile(r"\b(?:python[\d.]*|py|node|bash|sh|ruby|perl|pwsh|powershell)(?:\.exe)?\b", re.IGNORECASE)
HEREDOC = re.compile(r"^(?P<head>[^\n]*<<-?\s*(['\"]?)(?P<tag>\w+)\2[^\n]*)\n(?P<body>.*?)\n\s*(?P=tag)\s*$", re.S | re.M)

FILE_ADVICE = "Do not read or change secret files. Use .env.example for the names, and ask the user to enter values."


def names_secret_file(text: str) -> bool:
    text = re.sub(r"/{2,}", "/", text.replace("\\", "/"))
    return any(not EXAMPLE_FILES.search(match.group(1)) for match in SECRET_PATH.finditer(text))


def find_key(text: str):
    for name, pattern in KEY_SHAPES.items():
        for match in re.finditer(rf"(?<![A-Za-z0-9]){pattern}", text):
            if not PLACEHOLDER.search(match.group(0)):
                return name
    return None


def strings_in(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings_in(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings_in(item)


def check_command(command: str):
    # Text written with a heredoc may mention .env. Code given to an interpreter may read it.
    def heredoc(match):
        return match.group("head") + ("\n" + match.group("body") if RUNS_ITS_INPUT.search(match.group("head")) else "")

    command = HEREDOC.sub(heredoc, command)
    for part in re.split(r"&&|\|\||[;|\n]|\$\(|`(?=\w)|<\(", command):
        part = part.strip().lstrip("({ ")
        # The commit message may contain any words, so look at the options only.
        if SKIPS_SCAN.search(re.sub(r"'[^']*'|\"[^\"]*\"", "''", part)):
            return "This would skip the scan for keys before a commit. Fix the finding instead."
        program = re.sub(r"^(?:\w+=\S*\s+|sudo\s+)+", "", part)
        if DUMPS_ENVIRONMENT.search(program) or PRINTS_VARIABLE.search(program):
            return "This would print secret environment variables. Check only whether a variable is set."
        if re.match(r"git\s+add\b.*\s(?:-\w*f\w*|--force)\b", program) and names_secret_file(program):
            return FILE_ADVICE
        # Starting a program with an env file loads the keys without showing them.
        program = re.sub(r"\s--env-file[=\s]+\S+", "", program)
        if names_secret_file(program) and not HARMLESS_WITH_SECRET_FILE.match(program):
            return FILE_ADVICE
    return None


def find_problem(tool: str, tool_input: dict):
    """Returns the reason to block a tool call, or None if it is fine."""
    # Removing a key from a file must stay possible, so the old text is not checked.
    new_text = {key: value for key, value in tool_input.items() if key != "old_string"}
    if tool == "MultiEdit":
        new_text = [edit.get("new_string", "") for edit in tool_input.get("edits", [])]
    key = next(filter(None, map(find_key, strings_in(new_text))), None)
    if key:
        return f"This call contains what looks like {key}. Keep keys in environment variables, and tell the user to revoke it if it is real."
    if tool in ("Bash", "PowerShell", "Monitor"):
        return check_command(str(tool_input.get("command", "")))
    fields = ["file_path", "path", "notebook_path", "glob"] + (["pattern"] if tool == "Glob" else [])
    if any(names_secret_file(str(tool_input.get(field) or "")) for field in fields):
        return FILE_ADVICE
    return None


def main() -> int:
    try:
        call = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        reason = find_problem(call["tool_name"], call.get("tool_input") or {})
    except Exception as error:  # an unreadable call must not slip through
        print(f"guard_secrets.py could not check this call ({type(error).__name__}).", file=sys.stderr)
        return 2
    if reason:
        decision = {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": reason}
        print(json.dumps({"hookSpecificOutput": decision}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
