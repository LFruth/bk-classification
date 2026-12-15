# Decision model client that classifies text resources into Basisklassifikation subjects
# level by level using a self-hosted Kev decision model server (System One API,
# POST /v1/systemone). Rank-then-verify: one choice question ranks the level's options,
# then the top-k candidates are each verified with a noul (yes/no) question, all sent in
# one request (the server caches the state, so the extra questions are cheap).
import time

import requests

from bk_parser import Basisklassifikation

MODEL = "kev-latest"
TIMEOUT = 600.0 


class KEVClassifier:
    """Classifies text resources into Basisklassifikation subjects level by level via a Kev server."""


    def __init__(self, base_url="http://127.0.0.1:8008", model=MODEL, threshold=0.5, always_best=True):
        self.bk = Basisklassifikation()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.threshold = 0.5 if threshold is None else threshold
        self.always_best = always_best

    def _instructions(self, context=None, scope="top-level areas"):
        # build the question instructions: task framing, the option scope plus, for level 2, the parent areas
        if not context:
            return (
                "The state contains the title and, if available, the abstract and subject keywords of a scholarly "
                "work. Which subject area(s) does the work belong to? "
                f"The options are the {scope} of the Basisklassifikation, described in German "
                "with English glosses in parentheses. Judge only by the work's subject matter, "
                "not by its language or document type. Select every option that matches a main "
                "topic of the work."
            )
        parents = "; ".join(self.bk.get_option_label(k) for k in context)
        return (
            "The state contains the title, if available, the abstract and subject keywords of a scholarly work that was already "
            f"assigned to the broader area(s): {parents}. Which of their subarea(s) does the "
            "work belong to? The options are those subareas of the Basisklassifikation, "
            "described in German with English glosses in parentheses. Judge only by the work's "
            "subject matter, not by its language or document type. Select every subarea that "
            "matches a main topic of the work."
        )

    def _post(self, payload):
        # POST one ticket to the server with one retry on connection errors and return the parsed body
        for attempt in (1, 2):
            try:
                response = requests.post(self.base_url + "/v1/systemone", json=payload, timeout=TIMEOUT)
                response.raise_for_status()
                return response.json()
            except requests.ConnectionError as exc:
                if attempt == 2:
                    raise SystemExit(
                        f"Cannot reach the Kev server at {self.base_url} - start it first, "
                        "e.g. 'docker compose up -d kev', and check its logs."
                    ) from exc
                time.sleep(2)

    def _ask(self, text, criteria, instructions):
        # send one choice question to the server and return the ranked (key, probability) pairs
        payload = {
            "state": text,
            "model": self.model,
            "questions": {
                "bk_subject": {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": criteria,
                }
            },
        }
        answer = self._post(payload)["answers"]["bk_subject"]
        probs = answer.get("probabilities", {})
        return sorted(probs.items(), key=lambda kv: kv[1], reverse=True)

    def _verify_instruction(self, key, context=None):
        # build the yes/no verification instruction for one candidate option
        label = self.bk.get_option_label(key)
        if not context:
            return (
                f"Does the scholarly work described in the state belong to the subject area "
                f"'{label}'? Answer yes only if this area covers a main topic of the work."
            )
        parents = "; ".join(self.bk.get_option_label(parent) for parent in context)
        return (
            f"The state describes a scholarly work already assigned to the broader area(s): "
            f"{parents}. Does it belong to the subarea '{label}'? Answer yes only if this "
            f"subarea covers a main topic of the work."
        )

    def _verify(self, text, keys, context=None):
        # send one noul question per candidate, all in one request, and return the p(yes) per key
        if not keys:
            return {}
        questions = {
            f"vrf_{i}": {"type": "noul", "instructions": self._verify_instruction(key, context)}
            for i, key in enumerate(keys)
        }
        payload = {"state": text, "model": self.model, "questions": questions}
        answers = self._post(payload)["answers"]
        return {key: answers[f"vrf_{i}"].get("noul", 0.0) for i, key in enumerate(keys)}

    def classify_level(self, text, level_keys=None, threshold=None, context=None):
        # score the text against the given level's options and return those above threshold
        level_keys = level_keys or sorted(self.bk.top_level)
        threshold = threshold if threshold is not None else self.threshold
        criteria = {k: self.bk.get_option_label(k) for k in level_keys}
        ranked = self._ask(text, criteria, self._instructions(context))
        labels = [{"key": k, "label": self.bk.get_label(k), "score": p} for k, p in ranked if p >= threshold]

        if not labels and self.always_best and ranked:
            labels = [{"key": ranked[0][0], "label": self.bk.get_label(ranked[0][0]), "score": ranked[0][1]}]
        return {"labels": labels, "all_scores": [
            {"key": k, "label": self.bk.get_label(k), "score": p} for k, p in ranked]}

    def classify_level_verified(self, text, level_keys=None, threshold=None, k=10, context=None, scope="top-level areas"):
        # rank the level's options with one choice question, then verify the top k candidates
        # with noul questions sent in one request; labels are the candidates whose noul
        # probability reaches the threshold, ordered by verification confidence (the choice
        # probability is kept under "choice"); falls back to the top choice option when none verify
        level_keys = level_keys or sorted(self.bk.top_level)
        threshold = threshold if threshold is not None else self.threshold
        criteria = {key: self.bk.get_option_label(key) for key in level_keys}
        ranked = self._ask(text, criteria, self._instructions(context, scope))
        choice_p = dict(ranked)
        verified = self._verify(text, [key for key, _ in ranked[:k]], context)
        labels = [
            {"key": key, "label": self.bk.get_label(key), "score": p, "choice": choice_p[key]}
            for key, p in sorted(verified.items(), key=lambda kv: kv[1], reverse=True) if p >= threshold
        ]

        if not labels and self.always_best and ranked:
            labels = [{"key": ranked[0][0], "label": self.bk.get_label(ranked[0][0]), "score": ranked[0][1]}]
        return {"labels": labels, "all_scores": [
            {"key": key, "label": self.bk.get_label(key), "score": p} for key, p in ranked],
            "verify": verified}

    def classify(self, text, threshold=None, k=10):
        # classify a text at level 1 (entry point for level-by-level classification)
        return self.classify_level_verified(text, threshold=threshold, k=k)


if __name__ == "__main__":
    test_texts = [
        ("Single-subject: philosophy", "Die Abhandlung untersucht Kants Kritik der reinen Vernunft und die Frage nach den Grenzen der menschlichen Erkenntnis."),
        ("Single-subject: biology", "Diese Studie analysiert das Verhalten von Honigbienen bei der Nahrungssuche und die Rolle der Pheromonkommunikation im Bienenvolk."),
        ("Multi-subject: CS + law", "Der Beitrag betrachtet rechtliche Fragen des Datenschutzes bei der Entwicklung von KI-Systemen im Maschinenbau, insbesondere Haftung und Regulierung autonomer Systeme."),
        ("Multi-subject: history + sociology", "Eine sozialhistorische Untersuchung der Migration in Deutschland im 20. Jahrhundert mit soziologischer Analyse von Integration und Demographie."),
        ("Ambiguous: library science", "Katalogisierung und Metadatenformate in wissenschaftlichen Bibliotheken: eine Einfuehrung in RDA und die Sacherschliessung."),
    ]
    clf = KEVClassifier()
    for name, text in test_texts:
        res = clf.classify(text)
        print(f"\n{name}")
        for lab in res["labels"]:
            print(f"  -> {lab['key']:>4} {lab['label']}  (score={lab['score']:.3f})")
        print("  scores: " + ", ".join(f"{r['key']}={r['score']:.2f}" for r in res["all_scores"]))
