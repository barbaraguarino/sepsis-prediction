"""Notas clínicas: preparo do texto, divisão em blocos e representação com o ClinicalBERT (§13 do Planejamento)."""

import hashlib
import re
import time
from pathlib import Path

import numpy as np
import torch
from sqlalchemy import text
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "emilyalsentzer/Bio_ClinicalBERT"
MODEL_REVISION = "0aa3af6be2703318323bbe5c7673511f5da26408"   # §13
MODEL_SHA256 = "a18c4c260fb5c0978b86658615106d5617050b5f14dac6ceb5e0d8beb2f9f719"   # pytorch_model.bin
BLOCK_TOKENS = 128             # §13: blocos de até 128 tokens, contando [CLS] e [SEP]
BATCH_BLOCKS = 32              # tamanho de lote fixo (§13, estimativa de tempo)

# Marcadores de desidentificação do MIMIC-III, por exemplo "[**Hospital1 18**]". Todos viram o mesmo token
# genérico, que mantém a forma vista no pré-treino sem o conteúdo, que varia (decisão da autora em 29/10/2026).
DEID_RE = re.compile(r"\[\*\*.*?\*\*\]", re.DOTALL)
DEID_TOKEN = "[** **]"
# Mascaramento do rótulo: sai a sentença que contém "sepsis" ou "septic", em qualquer caixa e também dentro de
# outras palavras ("urosepsis", "septicemia"). Sentença termina em ponto final seguido de espaço ou quebra de linha.
LABEL_RE = re.compile(r"sepsis|septic", re.IGNORECASE)
SENTENCE_END_RE = re.compile(r"(?<=\.)(?=[ \n])")


def preprocess(text: str) -> str:
    """Troca os marcadores de desidentificação e remove as sentenças com menção ao rótulo; nada mais (§13)."""
    text = DEID_RE.sub(DEID_TOKEN, text)
    return "".join(s for s in SENTENCE_END_RE.split(text) if not LABEL_RE.search(s))


def load_tokenizer(model_dir: Path):
    # O checkpoint não traz tokenizer_config.json, e o padrão do BERT converteria tudo para minúsculas,
    # mas o vocabulário diferencia maiúsculas (28.996 tokens, como o BERT-base cased). Mantém a caixa
    # (decisão da autora em 29/10/2026).
    return AutoTokenizer.from_pretrained(model_dir, do_lower_case=False)


def split_blocks(tokenizer, texts: list[str]) -> list[list[list[int]]]:
    """Divide cada texto em blocos de ids, cada um com [CLS] e [SEP] e no máximo BLOCK_TOKENS, sem truncar."""
    size = BLOCK_TOKENS - 2
    ids = tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id
    return [[[cls, *t[i:i + size], sep] for i in range(0, len(t), size)] for t in ids]


def load_model(model_dir: Path):
    model = AutoModel.from_pretrained(model_dir)
    model.eval()
    return model


@torch.inference_mode()
def embed_blocks(model, blocks: list[list[int]], pad_id: int) -> torch.Tensor:
    """Vetor do token [CLS] na última camada para um lote de blocos (§13); devolve (n_blocos, 768)."""
    width = max(len(b) for b in blocks)
    input_ids = torch.tensor([b + [pad_id] * (width - len(b)) for b in blocks])
    attention = torch.tensor([[1] * len(b) + [0] * (width - len(b)) for b in blocks])
    return model(input_ids=input_ids, attention_mask=attention).last_hidden_state[:, 0, :]


def verify_model(model_dir: Path) -> bool:
    """Confere o SHA-256 do pytorch_model.bin com o publicado pelo Hugging Face para a revisão da §13."""
    digest = hashlib.sha256()
    with open(Path(model_dir) / "pytorch_model.bin", "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest() == MODEL_SHA256


def count_blocks(engine, tokenizer) -> dict:
    """Estimativa de tempo, passo 1 (§13): prepara e tokeniza todas as notas de sepsis.notes_window e conta os blocos.

    Lê o texto aos poucos, só na memória; devolve apenas agregados.
    """
    per_category, blocks_per_note, n_markers, n_openings = {}, [], 0, 0
    with engine.connect().execution_options(stream_results=True, max_row_buffer=2000) as conn:
        rows = conn.execute(text("""
            SELECT w.category, n.text
            FROM sepsis.notes_window w
            JOIN mimiciii.noteevents n USING (row_id)
            ORDER BY w.row_id
        """))
        while chunk := rows.fetchmany(2000):
            raw = [r.text for r in chunk]
            n_markers += sum(len(DEID_RE.findall(x)) for x in raw)
            n_openings += sum(x.count("[**") for x in raw)
            counts = [len(b) for b in split_blocks(tokenizer, [preprocess(x) for x in raw])]
            for r, k in zip(chunk, counts):
                per_category[r.category] = per_category.get(r.category, 0) + k
            blocks_per_note += counts
    bpn = np.array(blocks_per_note)
    return {
        "n_notes": int(len(bpn)),
        "n_blocks": int(bpn.sum()),
        "n_blocks_cap4": int(np.minimum(bpn, 4).sum()),     # contingência da §13: só os 4 primeiros blocos
        "n_notes_empty": int((bpn == 0).sum()),             # notas sem texto depois do preparo
        "blocks_per_note_q1": float(np.percentile(bpn, 25)),
        "blocks_per_note_median": float(np.median(bpn)),
        "blocks_per_note_q3": float(np.percentile(bpn, 75)),
        "blocks_per_note_p95": float(np.percentile(bpn, 95)),
        "deid_markers": n_markers,
        "deid_openings": n_openings,                        # igual a deid_markers: o padrão cobre todos
        "blocks_per_category": dict(sorted(per_category.items(), key=lambda kv: -kv[1])),
    }


def time_sample(engine, tokenizer, model, n_notes: int = 200, seed: int = 42) -> dict:
    """Estimativa de tempo, passo 2 (§13): ClinicalBERT em n_notes notas sorteadas do treino.

    Sorteio com numpy.random.default_rng(seed) sobre os row_id ordenados; lotes de BATCH_BLOCKS blocos na ordem das
    notas; o primeiro lote é descartado, porque inclui o aquecimento do modelo. Devolve o tempo médio por bloco.
    """
    with engine.connect() as conn:
        ids = [r.row_id for r in conn.execute(text("""
            SELECT w.row_id
            FROM sepsis.notes_window w
            JOIN sepsis.split s USING (subject_id)
            WHERE NOT s.is_test
            ORDER BY w.row_id
        """))]
        pick = sorted(np.random.default_rng(seed).choice(ids, size=n_notes, replace=False).tolist())
        texts = [r.text for r in conn.execute(
            text("SELECT text FROM mimiciii.noteevents WHERE row_id = ANY(:ids) ORDER BY row_id"), {"ids": pick})]
    blocks = [b for note in split_blocks(tokenizer, [preprocess(x) for x in texts]) for b in note]
    times, sizes = [], []
    for i in range(0, len(blocks), BATCH_BLOCKS):
        batch = blocks[i:i + BATCH_BLOCKS]
        start = time.perf_counter()
        embed_blocks(model, batch, tokenizer.pad_token_id)
        times.append(time.perf_counter() - start)
        sizes.append(len(batch))
    return {
        "n_sample_blocks": len(blocks),
        "n_batches": len(times),
        "first_batch_s": round(times[0], 2),
        "seconds_per_block": sum(times[1:]) / sum(sizes[1:]),
        "torch_threads": torch.get_num_threads(),
    }
