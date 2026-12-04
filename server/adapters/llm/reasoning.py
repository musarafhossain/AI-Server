"""Removes model reasoning (<think>...</think>, also <thinking>) from user-visible LLM text.

ReasoningFilter works on a stream: a tag split across chunks is held back until it can be decided, so no
fragment of a tag or of the reasoning inside it is ever emitted. An unterminated reasoning block is dropped.
"""
import re

_OPEN = ('<think>', '<thinking>')
_CLOSE = {'<think>': '</think>', '<thinking>': '</thinking>'}
_BLOCK = re.compile(r'<(think|thinking)>.*?(</\1>|\Z)', re.DOTALL | re.IGNORECASE)


class ReasoningFilter:
    def __init__(self):
        self.pending = ''
        self.closing = None     # the close tag we are waiting for while inside a reasoning block
        self.started = False    # becomes True at the first visible character

    def feed(self, chunk):
        self.pending += chunk
        out = []
        while self.pending:
            lower = self.pending.lower()
            if self.closing:
                end = lower.find(self.closing)
                if end < 0:
                    # Keep only a possible partial close tag; the reasoning itself is discarded.
                    self.pending = self.pending[-(len(self.closing) - 1):] if len(self.closing) > 1 else ''
                    break
                self.pending = self.pending[end + len(self.closing):]
                self.closing = None
                continue
            starts = [(lower.find(tag), tag) for tag in _OPEN if lower.find(tag) >= 0]
            if starts:
                start, tag = min(starts)
                out.append(self.pending[:start])
                self.pending = self.pending[start + len(tag):]
                self.closing = _CLOSE[tag]
                continue
            hold = self._partial_open(lower)
            out.append(self.pending[:len(self.pending) - hold])
            self.pending = self.pending[len(self.pending) - hold:]
            break
        text = ''.join(out)
        if not self.started:
            text = text.lstrip()    # whitespace before the first visible text (e.g. after a removed block)
        if text:
            self.started = True
        return text

    @staticmethod
    def _partial_open(lower):
        """Length of the longest suffix that could still grow into an opening tag."""
        best = 0
        for tag in _OPEN:
            for size in range(min(len(tag) - 1, len(lower)), 0, -1):
                if tag.startswith(lower[-size:]):
                    best = max(best, size)
                    break
        return best

    def finish(self):
        text = '' if self.closing else self.pending
        if not self.started:
            text = text.lstrip()
        self.pending, self.closing = '', None
        return text


def strip_reasoning(text):
    return _BLOCK.sub('', text).lstrip() if text else text
