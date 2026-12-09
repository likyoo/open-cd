"""Read-only Bash forms with deterministic line windows and recoverable evidence."""

from pathlib import Path
import re
import shlex
import subprocess

from minisweagent.environments.local import LocalEnvironment


class ReadOnlyEnvironment(LocalEnvironment):
    def __init__(self, *, evidence_root: Path, **kwargs):
        super().__init__(**kwargs)
        self.evidence_root = evidence_root.resolve()

    def execute(self, action):
        command = action.get("command", "").strip()
        if command == "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT":
            return super().execute(action)
        window = re.fullmatch(r"(.+) [|] sed -n '([1-9][0-9]*),([1-9][0-9]*)p'", command)
        head = re.fullmatch(r"(.+) [|] head (?:-n ?|-)([1-9][0-9]*)", command)
        base = window[1] if window else head[1] if head else command
        start, end = (int(window[2]), int(window[3])) if window else (1, min(int(head[2]),200) if head else 200)
        end = min(end,start+199)
        if end < start:
            return dict(returncode=1, output="", exception_info="Read at most 200 lines per window.")
        path_pattern = r"[a-zA-Z0-9_./-]+"
        show = re.fullmatch(r"git show HEAD:(" + path_pattern + r")", base)
        search = None
        tokens = shlex.split(base) if base.startswith("git grep ") else []
        if tokens[:2] == ["git", "grep"]:
            split = tokens.index("--") if "--" in tokens else -1
            flags = tokens[2:split] if split >= 2 else []
            rest = tokens[split+1:] if split >= 2 else []
            if flags and all(x in ("-n", "-i", "-F") for x in flags) and "-F" in flags and len(rest)>=2 and rest[1]=="HEAD":
                paths = rest[3:] if len(rest)>2 and rest[2]=="--" else []
                if (len(rest)==2 or (rest[2]=="--" and paths)) and all(re.fullmatch(path_pattern,x) for x in paths):
                    search = tokens
        if base in ("git ls-files", "git remote -v", "git rev-parse HEAD") or show or search:
            if search:
                args = search
            else:
                args = base.split()
            result = subprocess.run(args,cwd=self.config.cwd,capture_output=True,text=True,
                                    encoding="utf8",errors="replace",timeout=20)
            raw = result.stdout + result.stderr
            rc = result.returncode
        elif base.startswith("cat "):
            parts = shlex.split(base)
            if len(parts) != 2:
                return dict(returncode=1,output="",exception_info="Use cat with one evidence path.")
            path = Path(parts[1]).resolve()
            if not path.is_relative_to(self.evidence_root) or not path.is_file() or path.suffix != ".json":
                return dict(returncode=1,output="",exception_info="Evidence path must belong to this task.")
            import json
            data = json.loads(path.read_text(encoding="utf8"))
            raw = data.get("extra",{}).get("raw_output",data.get("content",""))
            if not isinstance(raw,str):
                raw = json.dumps(raw,ensure_ascii=False)
            rc = 0
        else:
            return dict(returncode=1,output="",exception_info="Use git show HEAD:<path>, git ls-files, git grep -n -F -- \"text\" HEAD, or cat task evidence. Append | sed -n 'START,ENDp' for a line window.")
        lines = raw.splitlines()
        selected = []
        used = 0
        for number in range(start,min(end,len(lines))+1):
            line = lines[number-1]
            if used + len(line) > 8000:
                if not selected:
                    line = line[:7500] + " [long line clipped]"
                else:
                    break
            selected.append(f"{number}: {line}")
            used += len(line)
        last = start + len(selected)-1
        next_command = f"{base} | sed -n '{last+1},{last+120}p'" if selected and last < len(lines) else ""
        output = f"[Read {start}-{last} of {len(lines)} lines]\n" + "\n".join(selected)
        if next_command:
            output += "\nNext window: " + next_command
        return dict(returncode=rc,output=output,exception_info="",extra={"source_command":base,"start_line":start,"end_line":last,"total_lines":len(lines)})
