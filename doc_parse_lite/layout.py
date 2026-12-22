"""Post-processing for the PP-DocLayoutV4 ONNX graph."""
from collections import defaultdict

import numpy as np


def _cycle_free_edges(logits):
    """Keep positive successor links while removing the weakest edge from each cycle."""
    n = logits.shape[0]
    weights = {
        (int(i), int(j)): float(logits[i, j])
        for i, j in zip(*np.nonzero(logits > 0))
        if i != j
    }

    while True:
        outgoing = [[] for _ in range(n)]
        for i, j in weights:
            outgoing[i].append(j)
        state = [0] * n
        path = []
        cycle = None

        def visit(node):
            nonlocal cycle
            state[node] = 1
            path.append(node)
            for following in outgoing[node]:
                if state[following] == 0:
                    visit(following)
                    if cycle is not None:
                        return
                elif state[following] == 1:
                    cycle = path[path.index(following):] + [following]
                    return
            path.pop()
            state[node] = 2

        for node in range(n):
            if state[node] == 0:
                visit(node)
                if cycle is not None:
                    break
        if cycle is None:
            return list(weights)
        weakest = min(zip(cycle, cycle[1:]), key=lambda edge: weights[edge])
        del weights[weakest]


def _reading_order(relative_logits, successor_logits):
    """Decode D²RO successor links and relative-order votes into query ranks."""
    n = relative_logits.shape[0]
    if n < 2:
        return np.zeros(n, dtype=np.int64)

    edges = _cycle_free_edges(successor_logits)
    adjacency = [[] for _ in range(n)]
    for i, j in edges:
        adjacency[i].append(j)
        adjacency[j].append(i)

    components = []
    seen = set()
    for node in range(n):
        if node in seen:
            continue
        component, pending = [], [node]
        seen.add(node)
        while pending:
            current = pending.pop()
            component.append(current)
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    pending.append(neighbor)
        components.append(component)

    magnitude = np.exp(-np.abs(relative_logits))
    scores = np.where(relative_logits >= 0, 1 / (1 + magnitude), magnitude / (1 + magnitude))
    np.fill_diagonal(scores, 0)
    sequences = []

    for component in components:
        if len(component) == 1:
            sequence = component
        else:
            members = set(component)
            indegree = {node: 0 for node in component}
            forward = defaultdict(list)
            for i, j in edges:
                if i in members and j in members:
                    forward[i].append(j)
                    indegree[j] += 1
            ready = [node for node in component if indegree[node] == 0]
            sequence = []
            while ready:
                node = max(
                    ready,
                    key=lambda current: (
                        sum(scores[current, other] for other in ready if other != current),
                        -current,
                    ),
                )
                ready.remove(node)
                sequence.append(node)
                for following in forward[node]:
                    indegree[following] -= 1
                    if indegree[following] == 0:
                        ready.append(following)
        sequences.append(sequence)

    # Components not linked to each other are merged as contiguous blocks, largest first, each at the position
    # that agrees most with the pairwise relative-order scores (scores[i, j]: i is read before j).
    sequences.sort(key=lambda sequence: (-len(sequence), sequence[0]))
    merged = sequences[0]
    for block in sequences[1:]:
        before = scores[np.ix_(merged, block)].sum(axis=1)
        after = scores[np.ix_(block, merged)].sum(axis=0)
        agreement = np.concatenate(([0.0], np.cumsum(before))) + np.concatenate((np.cumsum(after[::-1])[::-1], [0.0]))
        position = int(agreement.argmax())
        merged = merged[:position] + block + merged[position:]

    ranks = np.zeros(n, dtype=np.int64)
    ranks[merged] = np.arange(n)
    return ranks


def _nms(classes, scores, boxes):
    remaining = np.argsort(-scores, kind="stable").tolist()
    kept = []
    while remaining:
        current = remaining.pop(0)
        kept.append(current)
        if not remaining:
            break
        candidates = np.asarray(remaining, dtype=np.int64)
        other = boxes[candidates]
        intersection = (
            np.maximum(0, np.minimum(boxes[current, 2], other[:, 2]) - np.maximum(boxes[current, 0], other[:, 0]))
            * np.maximum(0, np.minimum(boxes[current, 3], other[:, 3]) - np.maximum(boxes[current, 1], other[:, 1]))
        )
        area_current = (boxes[current, 2] - boxes[current, 0]) * (boxes[current, 3] - boxes[current, 1])
        area_other = (other[:, 2] - other[:, 0]) * (other[:, 3] - other[:, 1])
        overlap = intersection / (area_current + area_other - intersection + 1e-9)
        limits = np.where(classes[candidates] == classes[current], 0.6, 0.98)
        remaining = candidates[overlap <= limits].tolist()
    return np.asarray(kept, dtype=np.int64)


def decode_layout(outputs, height, width, labels, threshold):
    """Convert the V4 graph outputs for one page into the engine's region format."""
    detections, counts, query_ids, relative, successor = outputs[:5]
    counts = np.asarray(counts).reshape(-1)
    count = int(counts[0])
    rows = np.asarray(detections)[:count]
    selected = np.flatnonzero((rows[:, 0] >= 0) & (rows[:, 1] >= threshold))
    if not len(selected):
        return []

    rows = rows[selected]
    query_ids = np.asarray(query_ids)[0, :count][selected]
    query_ids, inverse = np.unique(query_ids, return_inverse=True)
    order = _reading_order(
        np.asarray(relative)[0][np.ix_(query_ids, query_ids)],
        np.asarray(successor)[0][np.ix_(query_ids, query_ids)],
    )[inverse]

    classes = rows[:, 0].astype(np.int64)
    scores = rows[:, 1]
    quads = rows[:, 2:10].reshape(-1, 4, 2).astype(np.float32)
    boxes = np.column_stack((quads.min(axis=1), quads.max(axis=1)))

    kept = _nms(classes, scores, boxes)
    image_class = labels.index("image") if "image" in labels else -1
    if len(kept) > 1 and image_class in classes[kept]:
        area_limit = 0.82 if width > height else 0.93
        area = (boxes[kept, 2] - boxes[kept, 0]) * (boxes[kept, 3] - boxes[kept, 1])
        full_page = (classes[kept] == image_class) & (area > area_limit * width * height)
        if not full_page.all():
            kept = kept[~full_page]

    regions = []
    for index in kept:
        class_id = int(classes[index])
        if class_id >= len(labels):
            raise ValueError(f"layout model returned unknown class id {class_id}")
        x1, y1, x2, y2 = boxes[index]
        bbox = [max(0.0, float(x1)), max(0.0, float(y1)),
                min(float(width), float(x2)), min(float(height), float(y2))]
        if bbox[2] - bbox[0] < 2 or bbox[3] - bbox[1] < 2:
            continue
        regions.append({
            "label": labels[class_id],
            "score": float(scores[index]),
            "bbox": bbox,
            "order": int(order[index]),
        })
    return regions
