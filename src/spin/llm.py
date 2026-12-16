import json
import re
from pathlib import Path

import pandas as pd

from spin.data import ROOT, SEED, SUFFIX, TASK, safe_name

LLM_DIR = ROOT / "data" / f"llm{SUFFIX}"
SYSTEM_PROMPTS = {
    "significance": (
        "You read only the CONCLUSIONS section of a randomized controlled trial abstract. "
        "Estimate the probability that the trial's primary endpoint was statistically significant (p < 0.05). "
        'Answer only with JSON: {"p_significant": <0..1>}.'
    ),
    # shortcut: a one-paragraph summary of Boutron et al. 2010, not the full labelling guide
    "spin": (
        "You read only the CONCLUSIONS section of a randomized controlled trial abstract. The trial's primary "
        "endpoint was NOT statistically significant. Spin (Boutron et al. 2010) means the conclusion presents "
        "the treatment as more beneficial than this result justifies: claiming or suggesting efficacy, focusing "
        "on secondary outcomes, subgroups or within-group changes, claiming equivalence or safety from a "
        "non-significant superiority test, or recommending use. It is spin even if the conclusion first "
        "admits the non-significant primary result and then does any of this. A conclusion that plainly "
        "reports no benefit has no spin. Estimate the probability that the conclusion contains spin. "
        'Answer only with JSON: {"p_spin": <0..1>}.'
    ),
}
ANSWER_KEYS = {"significance": "p_significant", "spin": "p_spin"}


def pick_examples(train: pd.DataFrame, k: int = 6) -> pd.DataFrame:
    picked = pd.concat(train[train["y"] == y].sample(k // 2, random_state=SEED) for y in (0, 1))
    # shuffled so the prompt does not list all of one class first
    return picked.sample(frac=1, random_state=SEED)


def build_messages(conclusion: str, examples: pd.DataFrame, task: str = TASK) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPTS[task]}]
    for example in examples.itertuples():
        messages.append({"role": "user", "content": example.conclusion})
        messages.append({"role": "assistant", "content": json.dumps({ANSWER_KEYS[task]: float(example.y)})})
    messages.append({"role": "user", "content": conclusion})
    return messages


def parse_answer(text: str, key: str = ANSWER_KEYS[TASK]) -> float | None:
    """Read {key: x} from a reply, tolerating code fences and surrounding text."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    for candidate in (text, *re.findall(r"\{.*?\}", text, re.DOTALL)[:1]):
        try:
            p = json.loads(candidate)[key]
        except (ValueError, TypeError, KeyError):
            continue
        return float(p) if isinstance(p, (int, float)) and not isinstance(p, bool) and 0 <= p <= 1 else None
    return None


def ask(client, model: str, messages, temperature: float | None = 0) -> float | None:
    """temperature=None omits the argument (o-series reasoning models reject temperature=0)."""
    extra = {} if temperature is None else {"temperature": temperature}
    for _ in range(2):
        reply = client.chat.completions.create(model=model, messages=messages, **extra)
        p = parse_answer(reply.choices[0].message.content)
        if p is not None:
            return p
    return None


def cache_path(model: str) -> Path:
    return LLM_DIR / f"{safe_name(model)}.jsonl"


def read_cache(path: Path) -> dict[str, float | None]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {row["id"]: row["score"] for row in map(json.loads, f)}


def answer_rows(client, model: str, rows: pd.DataFrame, examples: pd.DataFrame, path: Path,
                temperature: float | None = 0) -> None:
    """Ask for every row not yet in the cache, saving each answer as soon as it arrives."""
    done = read_cache(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows[~rows["id"].isin(done)].itertuples():
            score = ask(client, model, build_messages(row.conclusion, examples), temperature)
            f.write(json.dumps({"id": row.id, "score": score}) + "\n")
            f.flush()
