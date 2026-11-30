"""Sentence-level speaker clustering (used by whisperx_cli.py).

Each sentence gets one voice embedding. Sentences are grouped with average-linkage agglomerative clustering on
cosine distance, cut at a fixed threshold (or at a given number of speakers). Clusters with too little speech in
total are then merged into the most similar remaining cluster: they are almost always short sentences whose
embeddings are noisy, not extra people.

On the 10 test meetings (test_audio/) this beat both pyannote's diarization and NeMo's NME-SC estimate, also when
the threshold was tuned on one language and tested on the other.
"""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

WESPEAKER_THRESHOLD = 0.44  # cosine distance for pyannote's WeSpeaker embeddings (WhisperX), stable from 0.36 to 0.44
MIN_EMBED_SEC = 1.5  # shorter sentences are widened to this length before embedding
MIN_SPEAKER_SEC = 6.0  # a cluster with less speech than this in total is merged into its nearest cluster


def split_units(words, max_gap=0.3, max_len=6.0):
    """Group timed words into speaker units: split at . ? !, at pauses >= max_gap s, and before max_len s.

    Punctuation alone is not enough: Whisper sometimes writes a long stretch without any punctuation, and such a
    "sentence" holding two speakers gets an embedding of neither (on a real podcast it became a third speaker).
    Speaker changes come with a pause, which needs accurate word timing (wav2vec2 alignment, not Whisper's own).
    Returns lists of the words; each word needs "word", "start", "end".
    """
    units, cur = [], []
    for w in words:
        if cur and (w["start"] - cur[-1]["end"] >= max_gap or w["end"] - cur[0]["start"] > max_len):
            units.append(cur)
            cur = []
        cur.append(w)
        if w["word"].rstrip().endswith((".", "?", "!")):
            units.append(cur)
            cur = []
    if cur:
        units.append(cur)
    return units


def widen(start, end, total, min_len=MIN_EMBED_SEC):
    """Widen a short (start, end) span symmetrically to min_len seconds, within [0, total]."""
    if end - start >= min_len:
        return start, end
    center = (start + end) / 2
    return max(0.0, center - min_len / 2), min(total, center + min_len / 2)


SILHOUETTE_TOLERANCE = 0.05  # silhouette method: most speakers whose score is within this of the best
SINGLE_SPEAKER_SILHOUETTE = 0.2  # ...and one speaker when no split scores at least this


def _merge_small(labels, e, durations, min_speaker_sec):
    """Merge clusters with less than min_speaker_sec of speech into their most similar cluster."""
    labels = labels.copy()
    while len(set(labels)) > 1:
        ids = sorted(set(labels))
        speech = {c: durations[labels == c].sum() for c in ids}
        smallest = min(ids, key=speech.get)
        if speech[smallest] >= min_speaker_sec:
            break
        centroids = {c: e[labels == c].mean(0) for c in ids}
        centroids = {c: v / np.linalg.norm(v) for c, v in centroids.items()}
        target = max((c for c in ids if c != smallest), key=lambda c: centroids[smallest] @ centroids[c])
        labels[labels == smallest] = target
    return labels


def _silhouette_labels(dist, tree, e, durations, min_speaker_sec, max_speakers=8):
    """Estimate the speaker count from how clearly the sentences separate (silhouette score of each cut)."""
    from sklearn.metrics import silhouette_score

    candidates = {}
    for k in range(2, min(max_speakers, len(e) - 1) + 1):
        labels = _merge_small(fcluster(tree, k, "maxclust") - 1, e, durations, min_speaker_sec)
        found = len(set(labels))
        if 2 <= found < len(e) and found not in candidates:
            candidates[found] = (silhouette_score(dist, labels, metric="precomputed"), labels)
    best = max((s for s, _ in candidates.values()), default=0.0)
    if best < SINGLE_SPEAKER_SILHOUETTE:
        return np.zeros(len(e), dtype=int)
    return candidates[max(k for k, (s, _) in candidates.items() if s >= best - SILHOUETTE_TOLERANCE)][1]


def cluster_sentences(embeddings, durations, threshold, num_speakers=None, min_speaker_sec=MIN_SPEAKER_SEC,
                      method="threshold"):
    """Return one integer label per sentence, numbered in order of first appearance.

    embeddings: (n, dim) array, one voice embedding per sentence
    durations:  (n,) sentence lengths in seconds
    threshold:  cosine distance at which the dendrogram is cut (method "threshold", without num_speakers)
    method:     how to estimate the number of speakers when num_speakers is not given:
      "threshold"  cut at a fixed distance. Tuned on the synthetic test meetings (97 % there), but real voices vary
                   more than TTS voices: on a real podcast one speaker was split in two.
      "silhouette" choose the cut whose clusters separate most clearly (silhouette score), preferring more speakers
                   when the scores are close. Correct on the real podcast; 96 % on the synthetic meetings (it can
                   merge look-alike voices). One speaker when no split separates clearly.
    """
    n = len(embeddings)
    if n < 2 or num_speakers == 1:
        return [0] * n
    e = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    dist = np.clip(1 - e @ e.T, 0, 2)
    np.fill_diagonal(dist, 0)
    tree = linkage(squareform(dist, checks=False), "average")
    durations = np.asarray(durations, dtype=float)
    if num_speakers:
        labels = fcluster(tree, min(num_speakers, n), "maxclust") - 1
    elif method == "silhouette":
        labels = _silhouette_labels(dist, tree, e, durations, min_speaker_sec) if n >= 3 else np.zeros(n, dtype=int)
    else:
        labels = _merge_small(fcluster(tree, threshold, "distance") - 1, e, durations, min_speaker_sec)

    order = {}
    for lab in labels:
        order.setdefault(lab, len(order))
    return [order[lab] for lab in labels]
