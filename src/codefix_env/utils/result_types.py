from dataclasses import dataclass
@dataclass
class ExecutionResult:
    stdout: str = ""
    stderr: str = ""
    exception: str = ""
    passed: bool = False
    runtime_ms: float = 0.0
    timed_out: bool = False
