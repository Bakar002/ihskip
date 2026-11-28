"""Utility-based layer scores (the standard "which blocks matter least" baselines) on calibration text disjoint from IHEval.

Two scores per layer, computed on the UNSKIPPED model:
  bi   Block Influence, as defined in ShortGPT (Men et al. 2024, arXiv 2403.03853):
       BI_i = 1 - E_{X,t}[ cos(h_i[t], h_{i+1}[t]) ], h_i = input of block i, h_{i+1} = its output; lowest BI is removed first.
       (HF's last hidden state has the final norm applied, so block 27 is not comparable; it is outside the eligible pool anyway.)
  ppl  single-layer perplexity cost: NLL(model without layer i) - NLL(full model); smallest cost is removed first.
For k layers both baselines take the k lowest-scoring ELIGIBLE layers (2-26, the same pool the random baseline samples from).
That is an additive approximation: the k layers are not re-scored jointly (as in ShortGPT's one-shot ranking).

Calibration text is my choice (wikitext-2-raw train, 64 x 256 tokens); the papers use PG19 / BookCorpus. Not a replication.
Usage: python -m ihskip.utility --out util.json
"""
import argparse
import json

ELIGIBLE = list(range(2, 27))
N_SEQ, SEQ_LEN = 64, 256


def chunk_ids(ids, n_seq=N_SEQ, seq_len=SEQ_LEN):
    """Flat token list -> n_seq non-overlapping chunks of seq_len (error if the text is too short)."""
    need = n_seq * seq_len
    if len(ids) < need:
        raise ValueError(f"calibration text has {len(ids)} tokens, need {need}")
    return [ids[i * seq_len:(i + 1) * seq_len] for i in range(n_seq)]


def select_lowest(scores, k, eligible=ELIGIBLE):
    """Indices of the k lowest scores among eligible layers; ties broken by lower layer index."""
    return sorted(sorted(eligible, key=lambda i: (scores[i], i))[:k])


def config_string(layers):
    return "+".join(f"L{i}" for i in sorted(layers))


def block_influence(model, ids, bs=16):
    """ids: LongTensor [N, L] on the model device. Returns list of BI per block (length = number of blocks)."""
    import torch
    n_layers = len(model.model.layers)
    sums, count = torch.zeros(n_layers, dtype=torch.float64), 0
    with torch.no_grad():
        for s in range(0, ids.shape[0], bs):
            hs = model(input_ids=ids[s:s + bs], output_hidden_states=True, use_cache=False).hidden_states
            for i in range(n_layers):
                a, b = hs[i].float(), hs[i + 1].float()
                sums[i] += torch.nn.functional.cosine_similarity(a, b, dim=-1).sum().item()
            count += ids[s:s + bs].numel()
    return [float(1 - x / count) for x in sums]


def mean_nll(model, ids, bs=16):
    import torch
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for s in range(0, ids.shape[0], bs):
            x = ids[s:s + bs]
            logits = model(input_ids=x, use_cache=False).logits[:, :-1].float()
            nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="sum")
            tot += nll.item()
            cnt += x[:, 1:].numel()
    return tot / cnt


def ppl_cost(model, sk, ids):
    """NLL increase when each single layer is removed (restores the full model afterwards)."""
    sk.set([])
    base = mean_nll(model, ids)
    cost = []
    for i in range(sk.n):
        sk.set([i])
        cost.append(mean_nll(model, ids) - base)
    sk.set([])
    return base, cost


def calibration_text():
    """wikitext-2-raw train text, joined. datasets first, then a direct parquet download."""
    try:
        from datasets import load_dataset
        return "\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
    except Exception as e:  # noqa: BLE001 - report and try the direct route
        print("datasets route failed:", repr(e)[:200])
        import pandas as pd
        from huggingface_hub import hf_hub_download
        p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", repo_type="dataset")
        return "\n".join(pd.read_parquet(p)["text"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="util.json")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--ks", nargs="+", type=int, default=[2, 3])
    a = ap.parse_args(argv)
    import torch
    from . import core as C
    model, tok = C.load_model(a.model)
    sk = C.LayerSkipper(model)
    text = calibration_text()
    flat = tok(text[:2_000_000], add_special_tokens=False)["input_ids"]
    ids = torch.tensor(chunk_ids(flat), device=model.device)
    bi = block_influence(model, ids)
    base, cost = ppl_cost(model, sk, ids)
    res = dict(calibration="wikitext-2-raw-v1 train", n_seq=N_SEQ, seq_len=SEQ_LEN, base_nll=base, bi=bi, ppl_cost=cost, picks={})
    for k in a.ks:
        res["picks"][f"bi_k{k}"] = config_string(select_lowest(bi, k))
        res["picks"][f"ppl_k{k}"] = config_string(select_lowest(cost, k))
    json.dump(res, open(a.out, "w"), indent=1)
    print("base NLL", round(base, 4))
    for i in range(sk.n):
        print(f"  L{i:2d}  BI={bi[i]:.4f}  ppl_cost={cost[i]:+.4f}")
    print(json.dumps(res["picks"]))


if __name__ == "__main__":
    main()
