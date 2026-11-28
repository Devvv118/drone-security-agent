"""Rule engine: fans each frame / telemetry record out to every rule."""
from typing import List, Optional

from .config import RuleConfig
from .models import Alert, Frame, Telemetry
from .rules import Rule, default_rules


class RuleEngine:
    def __init__(self, cfg: Optional[RuleConfig] = None, rules: Optional[List[Rule]] = None):
        self.cfg = cfg or RuleConfig()
        self.rules = rules if rules is not None else default_rules(self.cfg)

    def update_cfg(self, cfg: RuleConfig) -> None:
        """Point the engine and every rule at a new config (rule state is kept)."""
        self.cfg = cfg
        for r in self.rules:
            r.cfg = cfg

    def reset(self) -> None:
        for r in self.rules:
            r.reset()

    def on_telemetry(self, tel: Telemetry) -> List[Alert]:
        out: List[Alert] = []
        for r in self.rules:
            out.extend(r.on_telemetry(tel))
        return out

    def on_frame(self, frame: Frame, tel: Optional[Telemetry]) -> List[Alert]:
        out: List[Alert] = []
        for r in self.rules:
            out.extend(r.on_frame(frame, tel))
        return out
