# src/skills/errors.py
"""What can go wrong with a skill, in words fit for the operator or the model."""


class SkillError(ValueError):
    """The request cannot be carried out; the message says why."""


class SkillNotFound(SkillError):
    """No such source or skill in the library."""
