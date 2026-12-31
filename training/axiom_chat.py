"""The Axiom chat format: four reserved tokens, one template, and the rule for which tokens are trained on.

    <|system|> ...system prompt... <|end|> <|user|> ...question... <|end|> <|assistant|> ...answer... <|end|>

The four tokens are ordinary ids placed right after the tokenizer's own vocabulary (so they work with the byte tokenizer or any Hugging Face
tokenizer). They have to exist in the model's embedding table BEFORE pretraining starts: run prepare_tokens.py with --reserve-chat-tokens for
every Axiom pretraining corpus. Adding them later means new, untrained embedding rows, which is the weaker path.

Supervised fine-tuning trains only on what the assistant says: its answer and the closing <|end|>. Never on the system prompt, the user's
turns, or the role tokens. `encode` returns (ids, labels) with -100 wherever there is no loss.
"""
import json
from pathlib import Path

CHAT_TOKENS = ['<|system|>', '<|user|>', '<|assistant|>', '<|end|>']
IGNORE = -100


def chat_token_map(base_vocab: int) -> dict:
    return {t: base_vocab + i for i, t in enumerate(CHAT_TOKENS)}


class ChatEncoder:
    """Built from the meta.json that prepare_tokens.py wrote next to the pretraining tokens. Raises a plain message if the chat tokens were not reserved."""

    def __init__(self, meta: dict, source: str = 'meta.json'):
        if not meta.get('chat_tokens'):
            raise SystemExit(f'{source} has no chat_tokens. The Axiom chat tokens must be reserved when the pretraining corpus is tokenised: '
                             f're-run prepare_tokens.py (or prepare_tokens_sharded.py) with --reserve-chat-tokens, then pretrain on that. See AXIOM_STAGES.md.')
        self.meta = meta
        self.tokenizer = meta.get('tokenizer', 'byte')
        self.base_vocab = int(meta['base_vocab'])
        self.vocab = int(meta['vocab_size'])
        self.ct = {k: int(v) for k, v in meta['chat_tokens'].items()}
        if sorted(self.ct) != sorted(CHAT_TOKENS) or max(self.ct.values()) >= self.vocab:
            raise SystemExit(f'{source}: the chat tokens do not fit the vocabulary.')
        self.bos = meta.get('bos')
        self.pad = int(meta.get('pad', self.base_vocab - 1 if self.tokenizer == 'byte' else 0))
        self._tok = None
        if self.tokenizer != 'byte':
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.tokenizer)

    @classmethod
    def from_dir(cls, data_dir):
        p = Path(data_dir) / 'meta.json'
        if not p.exists():
            raise SystemExit(f'{p} not found. Point at the folder prepare_tokens.py wrote for pretraining.')
        return cls(json.load(open(p)), str(p))

    def plain(self, text: str):
        if self._tok is None:
            return list(text.encode('utf-8'))
        return self._tok.encode(text, add_special_tokens=False)

    def decode(self, ids):
        if self._tok is None:
            return bytes(i for i in ids if i < 256).decode('utf-8', errors='replace')
        return self._tok.decode([i for i in ids if i < self.base_vocab])

    def _turn(self, role, text, train):
        """ids and loss mask of one turn. The role token and the text are never trained for system/user; for the assistant the text and <|end|> are."""
        ids = [self.ct['<|' + role + '|>']] + self.plain(text) + [self.ct['<|end|>']]
        if role != 'assistant':
            return ids, [IGNORE] * len(ids)
        return ids, [IGNORE] + ids[1:] if train else [IGNORE] * len(ids)

    def prompt(self, messages, system=None):
        """Ids for everything up to and including the opening <|assistant|> token: the input when generating, and the prompt part of a preference pair."""
        ids = [self.bos] if self.bos is not None else []
        if system:
            ids += self._turn('system', system, False)[0]
        for m in messages:
            if m['role'] not in ('user', 'assistant'):
                raise ValueError('messages must be user or assistant turns (the system prompt goes in `system`).')
            ids += self._turn(m['role'], m['content'], False)[0]
        return ids + [self.ct['<|assistant|>']]

    def encode(self, messages, system=None, max_len=None, train_all_assistant=True):
        """(ids, labels) for a whole conversation, or None if it is longer than max_len. The conversation must end with an assistant turn.
        labels[i] is ids[i] where the model should learn to produce it, else -100 (the trainer shifts by one)."""
        if not messages or messages[-1]['role'] != 'assistant':
            raise ValueError('a conversation for fine-tuning must end with an assistant turn.')
        ids = [self.bos] if self.bos is not None else []
        labels = [IGNORE] * len(ids)
        if system:
            t, l = self._turn('system', system, False)
            ids += t; labels += l
        last = len(messages) - 1
        for i, m in enumerate(messages):
            t, l = self._turn(m['role'], m['content'], m['role'] == 'assistant' and (train_all_assistant or i == last))
            ids += t; labels += l
        if max_len and len(ids) > max_len:
            return None
        return ids, labels

    def encode_response(self, messages, response, system=None, max_len=None):
        """(ids, labels) for prompt + one response (used for preference pairs): only the response and its <|end|> are trained/scored."""
        p = self.prompt(messages, system)
        r = self.plain(response) + [self.ct['<|end|>']]
        if max_len and len(p) + len(r) > max_len:
            return None
        return p + r, [IGNORE] * len(p) + r
