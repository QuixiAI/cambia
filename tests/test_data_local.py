"""Real-tokenizer data tests — local gate (needs the cached pinned tokenizer)."""

import os

import pytest

from cambia.config import CambiaConfig
from cambia.data import (
    TURN_CLOSE,
    format_chat_document,
    load_tokenizer,
    tokenize_raw_document,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LOCAL_GATES") != "1",
    reason="local gate: needs the pinned tokenizer snapshot (RUN_LOCAL_GATES=1)",
)


def _tok():
    return load_tokenizer(CambiaConfig.from_yaml("configs/cambia_primary.yaml"))


def test_chat_mask_covers_exactly_assistant_turns():
    tok = _tok()
    msgs = [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "It equals 4."},
        {"role": "user", "content": "And 3+3?"},
        {"role": "assistant", "content": "That is 6."},
    ]
    doc = format_chat_document(msgs, tok)
    assert len(doc.ids) == len(doc.ce_mask)
    masked = tok.decode([i for i, m in zip(doc.ids, doc.ce_mask, strict=True) if m])
    unmasked = tok.decode([i for i, m in zip(doc.ids, doc.ce_mask, strict=True) if not m])
    # Assistant contents (and their closing turn markers) are IN; prompts are OUT.
    assert "It equals 4." in masked and "That is 6." in masked
    assert TURN_CLOSE in masked  # the model learns to end its turn
    assert "What is 2+2?" not in masked and "And 3+3?" not in masked
    assert "What is 2+2?" in unmasked
    # No thinking content anywhere (phase-1 pin: template defaults enable_thinking=false)
    assert "<|think|>" not in masked + unmasked and "<|channel>thought" not in masked + unmasked


def test_thinking_marker_is_a_hard_error():
    tok = _tok()
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "sure <|think|> pondering"},
    ]
    with pytest.raises(ValueError, match="thinking marker"):
        format_chat_document(msgs, tok)


def test_raw_document_bos_eos():
    tok = _tok()
    doc = tokenize_raw_document("Plain web text.", tok, "web")
    assert doc.ids[0] == tok.bos_token_id and doc.ids[-1] == tok.eos_token_id
    assert doc.ce_mask is None  # raw rows: CE everywhere
