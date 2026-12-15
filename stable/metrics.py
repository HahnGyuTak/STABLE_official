def summarize(rows, matrix):
    units = {}
    for row in rows:
        contexts = units.setdefault(row["unit_id"], {})
        if row["context_id"] in contexts:
            raise ValueError("Duplicate context")
        contexts[row["context_id"]] = row
    output = {}
    for name, column in (("YesNoScore", "yesno_score"), ("VQAScore", "vqa_score")):
        counts = {"text": 0, "image": 0, "group": 0} if matrix else {"accuracy": 0}
        for records in units.values():
            if matrix:
                if set(records) != {"S00", "S01", "S10", "S11"}:
                    raise ValueError("Incomplete 2x2 score matrix")
                a, b, c, d = (records[k][column] for k in ("S00", "S01", "S10", "S11"))
                text, image = a > b and d > c, a > c and d > b
                counts["text"] += int(text)
                counts["image"] += int(image)
                counts["group"] += int(text and image)
            else:
                if set(records) != {"correct", "incorrect"}:
                    raise ValueError("Incomplete caption pair")
                counts["accuracy"] += int(records["correct"][column] > records["incorrect"][column])
        output[name] = {k: 100.0 * v / len(units) for k, v in counts.items()}
    return {"samples": len(units), "contexts": len(rows), "scores_percent": output,
            "positive_gates": sum(r["gate"] for r in rows),
            "steered_contexts": sum(r["steering_active"] for r in rows)}
