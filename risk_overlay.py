"""Elenen riskli alanları ve en iyi adayları tek görselde gösterir.

Renkler:
- kırmızı: pürüzlü / kenarlı arazi (kaya, krater kenarı, çatlak); doku ve kenar eşiğini geçemedi
- mor: koyu gölge (zemin görünmüyor) veya gökyüzü
- turuncu: tespit edilen nesneler (YOLO)
- sarı: düz ama rover + güvenlik payı + bırakma payı sığmıyor (dar alan)
- renksiz: aday alan
Dış kutu rover + güvenlik payı + bırakma payı, iç kutu rover'ın kendisidir.
Kutu 1 en güvenli öneridir; 2 ve 3 çakışmayan sonraki adaylardır.
"""

import cv2
import numpy as np

COLORS_BGR = {"rough": (40, 40, 220), "shadow": (170, 60, 150), "object": (0, 140, 255), "narrow": (0, 215, 255)}
LABELS_TR = {"rough": "Pürüzlü/kenarlı (kaya, krater kenarı)", "shadow": "Gölge veya gökyüzü",
             "object": "Tespit edilen nesne", "narrow": "Düz ama dar (rover sığmıyor)"}
RANK_COLORS = ((80, 220, 40), (230, 200, 40), (200, 200, 200))


def risk_layers(frame):
    """Her piksel için bir eleme nedeni; öncelik: nesne > gölge > pürüz > dar."""
    candidates = frame.candidates
    shape = candidates.threshold_mask.shape
    layers = {name: np.zeros(shape, dtype=bool) for name in COLORS_BGR}
    if frame.obstacles is not None:
        layers["object"] = frame.obstacles.exclusion_mask.copy()
    for mask in (frame.shadow_mask, frame.sky_mask):
        if mask is not None:
            layers["shadow"] |= mask & ~layers["object"]
    taken = layers["object"] | layers["shadow"]
    layers["rough"] = ~candidates.cleaned_mask & ~taken
    layers["narrow"] = candidates.cleaned_mask & ~candidates.candidate_mask
    return layers


def fractions(layers):
    total = next(iter(layers.values())).size
    return {name: float(mask.sum()) / total for name, mask in layers.items()}


def top_candidates(frame, k=3):
    """Birbirinin güvenlik alanıyla çakışmayan en iyi `k` başlangıç noktası.

    İlk eleman işlem hattının seçtiği en iyi öneridir. Sonrakiler aynı puan haritasından,
    önceki seçimlerin ayak izi + pay kutusuyla çakışmayan en yüksek puanlı merkezlerdir.
    """
    scoring = frame.scoring
    if scoring is None or scoring.best is None or k < 1:
        return []
    seg = frame.candidates.config
    width = seg.rover_width + 2 * seg.safety_margin
    height = seg.rover_height + 2 * seg.safety_margin
    scores, clearance = scoring.score_map, scoring.clearance_map
    ys, xs = np.nonzero(np.isfinite(scores) & (scores >= scoring.config.min_score))
    order = np.lexsort((ys, -clearance[ys, xs], -scores[ys, xs]))

    def item(x, y):
        return {"center": (int(x), int(y)), "score": float(scores[y, x]), "clearance_px": float(clearance[y, x]),
                "footprint_box": (int(x) - seg.rover_width // 2, int(y) - seg.rover_height // 2,
                                  seg.rover_width, seg.rover_height),
                "margin_box": (int(x) - width // 2, int(y) - height // 2, width, height)}

    picked = [item(*scoring.best.center)]
    for index in order:
        if len(picked) >= k:
            break
        x, y = int(xs[index]), int(ys[index])
        if all(abs(x - p["center"][0]) >= width or abs(y - p["center"][1]) >= height for p in picked):
            picked.append(item(x, y))
    return picked


def render_risk(frame, top_k=3, alpha=0.45):
    """BGR görsel: risk katmanları ve numaralı en iyi `top_k` aday."""
    image = frame.preprocessing.original_bgr.copy()
    if frame.candidates is None:
        return image
    tint = image.copy()
    for name, mask in risk_layers(frame).items():
        tint[mask] = COLORS_BGR[name]
    image = cv2.addWeighted(tint, alpha, image, 1 - alpha, 0)
    ranked = top_candidates(frame, top_k)
    for rank in reversed(range(len(ranked))):
        point = ranked[rank]
        color = RANK_COLORS[min(rank, len(RANK_COLORS) - 1)]
        x, y, w, h = point["margin_box"]
        cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), color, 2 if rank else 3)
        x, y, w, h = point["footprint_box"]
        cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), color, -1 if w * h < 400 else 2)
        label = str(rank + 1)
        mx, my = point["margin_box"][:2]
        cv2.putText(image, label, (mx + 3, my + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(image, label, (mx + 3, my + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return image
