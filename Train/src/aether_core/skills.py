from dataclasses import dataclass, field


@dataclass
class Skill:
    name: str
    preconditions: dict
    action: str
    effects: dict
    attempts: int = 0
    successes: int = 0
    provenance: list[str] = field(default_factory=list)
    scope: str = "local"
    domain: str | None = None
    evidence_domains: list[str] = field(default_factory=list)
    evidence_stats: dict[str, list[int]] = field(default_factory=dict)

    @property
    def success_rate(self):
        return self.successes / self.attempts if self.attempts else 0.0


class SkillLibrary:
    """Evidence-backed skills; promotion requires replication across source domains."""

    def __init__(self):
        self.skills = {}

    def record(self, name, state, action, effects, success, evidence_id,
               scope=None, domain=None, evidence_domain=None):
        skill = self.skills.get(name)
        if skill is None:
            scope = "local" if scope is None else scope
            if scope != "local":
                raise ValueError("new skills start local; use promote() to make them portable")
            skill = Skill(name, dict(state), action, dict(effects),
                          scope="local", domain=domain)
            self.skills[name] = skill
        else:
            effective_scope = skill.scope if scope is None else scope
            effective_domain = skill.domain if domain is None else domain
            if effective_scope not in ("local", "global"):
                raise ValueError("skill scope must be local or global")
            if (skill.preconditions, skill.action, skill.effects, skill.scope, skill.domain) != (
                    dict(state), action, dict(effects), effective_scope, effective_domain):
                raise ValueError("conflicting definition for an existing skill")
        # Evidence identifiers are idempotency keys: retries must not inflate confidence.
        if evidence_id in skill.provenance:
            return skill
        skill.attempts += 1
        skill.successes += int(bool(success))
        skill.provenance.append(evidence_id)
        if evidence_domain is not None:
            domain_key = str(evidence_domain)
            if domain_key not in skill.evidence_domains:
                skill.evidence_domains.append(domain_key)
            stats = skill.evidence_stats.setdefault(domain_key, [0, 0])
            stats[0] += 1
            stats[1] += int(bool(success))
        return skill

    def retrieve(self, state):
        found = [skill for skill in self.skills.values()
                 if all(state.get(key) == value for key, value in skill.preconditions.items())]
        return sorted(found, key=lambda skill: (skill.success_rate, skill.attempts), reverse=True)

    def promote(self, name, min_attempts=10, min_success=0.9, domain=None,
                min_domains=2, min_domain_attempts=3):
        """Promote only when every counted source domain independently replicates the result."""
        skill = self.skills[name]
        if (min_attempts < 1 or min_domains < 2 or min_domain_attempts < 1
                or not 0 <= min_success <= 1):
            raise ValueError("invalid promotion evidence threshold")
        replicated = {
            source: stats for source, stats in skill.evidence_stats.items()
            if stats[0] >= min_domain_attempts and stats[0] > 0
            and stats[1] / stats[0] >= min_success
        }
        if (skill.attempts < min_attempts or skill.success_rate < min_success
                or len(replicated) < min_domains):
            return {"promoted": False, "attempts": skill.attempts,
                    "success_rate": skill.success_rate, "source_domains": len(replicated),
                    "required_attempts": min_attempts, "required_success_rate": min_success,
                    "required_domains": min_domains,
                    "required_attempts_per_domain": min_domain_attempts}
        skill.scope, skill.domain = "global", domain
        return {"promoted": True, "name": skill.name, "domain": domain,
                "source_domains": len(replicated)}

    def transferable(self, domain=None, legal_actions=None, min_attempts=5, min_success=0.8,
                     min_domains=2, min_domain_attempts=3):
        """Return only independently replicated global skills legal in the target environment."""
        if (min_attempts < 1 or min_domains < 2 or min_domain_attempts < 1
                or not 0 <= min_success <= 1):
            raise ValueError("invalid transfer evidence threshold")
        legal = None if legal_actions is None else set(legal_actions)
        found = [skill for skill in self.skills.values()
                 if skill.scope == "global"
                 and sum(1 for stats in skill.evidence_stats.values()
                         if stats[0] >= min_domain_attempts and stats[0] > 0
                         and stats[1] / stats[0] >= min_success) >= min_domains
                 and (skill.domain is None or skill.domain == domain)
                 and skill.attempts >= min_attempts
                 and skill.success_rate >= min_success
                 and (legal is None or skill.action in legal)]
        return sorted(found, key=lambda skill: (skill.success_rate, skill.attempts, skill.name),
                      reverse=True)

    def import_transferable(self, source, domain=None, legal_actions=None,
                            min_attempts=5, min_success=0.8, min_domains=2):
        """Copy validated portable skills; incompatible local definitions are reported, not overwritten."""
        imported, skipped = [], []
        for incoming in source.transferable(domain, legal_actions, min_attempts, min_success, min_domains):
            current = self.skills.get(incoming.name)
            signature = (incoming.preconditions, incoming.action, incoming.effects,
                         incoming.scope, incoming.domain)
            if current is not None:
                existing = (current.preconditions, current.action, current.effects,
                            current.scope, current.domain)
                if existing != signature:
                    skipped.append(incoming.name)
                    continue
                if set(current.provenance).intersection(incoming.provenance):
                    skipped.append(incoming.name)
                    continue
                current.attempts += incoming.attempts
                current.successes += incoming.successes
                current.provenance = list(dict.fromkeys(current.provenance + incoming.provenance))
                current.evidence_domains = list(dict.fromkeys(
                    current.evidence_domains + incoming.evidence_domains))
                for source, stats in incoming.evidence_stats.items():
                    current_stats = current.evidence_stats.setdefault(source, [0, 0])
                    current_stats[0] += stats[0]
                    current_stats[1] += stats[1]
            else:
                self.skills[incoming.name] = Skill(
                    incoming.name, dict(incoming.preconditions), incoming.action,
                    dict(incoming.effects), incoming.attempts, incoming.successes,
                    list(incoming.provenance), incoming.scope, incoming.domain,
                    list(incoming.evidence_domains),
                    {source: list(stats) for source, stats in incoming.evidence_stats.items()})
            imported.append(incoming.name)
        return {"imported": imported, "skipped_conflicts": skipped}

    def export(self):
        return [{"name": skill.name, "preconditions": skill.preconditions,
                 "action": skill.action, "effects": skill.effects,
                 "attempts": skill.attempts, "successes": skill.successes,
                 "provenance": skill.provenance, "scope": skill.scope,
                 "domain": skill.domain, "evidence_domains": skill.evidence_domains,
                 "evidence_stats": skill.evidence_stats}
                for skill in self.skills.values()]
