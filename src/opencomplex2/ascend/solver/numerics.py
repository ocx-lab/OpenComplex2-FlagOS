# Adapted from open-complex-hw b711ca7 for standalone OC2 inference.
"""Explicit numerical rejection, with no replacement of valid target values."""


class NonFiniteTrial(RuntimeError):
    def __init__(self, reason, diagnostics=None):
        super().__init__(reason)
        self.reason = reason
        self.diagnostics = diagnostics or {}


class InvalidCandidate(RuntimeError):
    def __init__(self, reason, diagnostics=None):
        super().__init__(reason)
        self.reason = reason
        self.diagnostics = diagnostics or {}
