# SPDX-License-Identifier: GPL-3.0-or-later
#
# Derived from KH Coder (Koichi Higuchi), network.txt (wordlayout, ggplot2 drawing)
# and the wordcloud package (is_overlap.cpp).
#
# The label step of KH Coder's network drawing: it moves the NODES, so the
# positions it returns are the ones the edges and labels use too. Pure Python.
"""KH Coder's word layout (overlap step) for the co-occurrence network."""

from __future__ import annotations

import math
import re
from typing import Sequence

import numpy as np

from . import khnet as qkhnet


# Advance widths of Meiryo UI in 2048 units per em, for the characters that
# appear in the word lists (KH Coder measures labels with this font). Any other
# character counts as one em (2048), as in the reference picture.
MEIRYO_UI_ADVANCE = {
    32:696, 33:776, 34:920, 35:1646, 36:1272, 37:2114, 38:1488, 39:530, 40:900, 41:900, 42:1272,
    43:1646, 44:715, 45:900, 46:715, 47:920, 48:1272, 49:1272, 50:1272, 51:1272, 52:1272, 53:1272,
    54:1272, 55:1272, 56:1272, 57:1272, 58:880, 59:880, 60:1646, 61:1646, 62:1646, 63:1087,
    64:2088, 65:1388, 66:1378, 67:1377, 68:1533, 69:1265, 70:1170, 71:1491, 72:1522, 73:826,
    74:910, 75:1353, 76:1140, 77:1701, 78:1518, 79:1561, 80:1220, 81:1561, 82:1398, 83:1300,
    84:1302, 85:1493, 86:1398, 87:2051, 88:1371, 89:1292, 90:1333, 91:900, 92:1272, 93:900,
    94:1646, 95:1272, 96:1272, 97:1188, 98:1246, 99:1038, 100:1246, 101:1182, 102:687, 103:1243,
    104:1266, 105:520, 106:673, 107:1129, 108:520, 109:1965, 110:1266, 111:1216, 112:1246,
    113:1246, 114:846, 115:1020, 116:776, 117:1266, 118:1159, 119:1706, 120:1138, 121:1159,
    122:1036, 123:1228, 124:900, 125:1228, 126:1646, 161:776, 162:1272, 163:1272, 164:1272,
    165:1272, 166:900, 167:1272, 168:1272, 169:2048, 170:1087, 171:1350, 172:1646, 173:1646,
    174:2048, 175:1272, 176:1080, 177:1646, 178:950, 179:950, 180:1272, 181:1280, 182:1272,
    183:715, 184:1272, 185:950, 186:1087, 187:1350, 188:2212, 189:2212, 190:2212, 191:1087,
    192:1388, 193:1388, 194:1388, 195:1388, 196:1388, 197:1388, 198:2031, 199:1377, 200:1265,
    201:1265, 202:1265, 203:1265, 204:826, 205:826, 206:826, 207:826, 208:1543, 209:1518, 210:1561,
    211:1561, 212:1561, 213:1561, 214:1561, 215:1646, 216:1561, 217:1493, 218:1493, 219:1493,
    220:1493, 221:1292, 222:1250, 223:1238, 224:1188, 225:1188, 226:1188, 227:1188, 228:1188,
    229:1188, 230:1916, 231:1038, 232:1182, 233:1182, 234:1182, 235:1182, 236:520, 237:520,
    238:520, 239:520, 240:1216, 241:1266, 242:1216, 243:1216, 244:1216, 245:1216, 246:1216,
    247:1646, 248:1216, 249:1266, 250:1266, 251:1266, 252:1266, 253:1159, 254:1246, 255:1159,
    8208:900, 8209:900, 8210:900, 8211:1272, 8212:2048, 8213:2048, 8214:2048, 8215:1272, 8216:530,
    8217:530, 8218:530, 8219:648, 8220:920, 8221:920, 8222:920, 8223:1024, 8224:2048, 8225:2048,
    8226:1087, 8227:2048, 8228:715, 8229:2048, 8230:2048, 12288:1360, 12289:1360, 12290:1360,
    12291:2048, 12292:2048, 12293:2048, 12294:2048, 12295:2048, 12296:1024, 12297:1024, 12298:1024,
    12299:1024, 12300:1024, 12301:1024, 12302:1024, 12303:1024, 12304:1024, 12305:1024, 12306:2048,
    12307:2048, 12308:1024, 12309:1024, 12310:2048, 12311:2048, 12312:2048, 12313:2048, 12314:2048,
    12315:2048, 12316:2048, 12317:2048, 12318:2048, 12319:2048, 12320:2048, 12336:2048, 12337:2048,
    12338:2048, 12339:2048, 12340:2048, 12341:2048, 12342:2048, 12343:2048, 12347:2048, 12348:2048,
    12349:2048, 12353:1304, 12354:1672, 12355:1352, 12356:1672, 12357:968, 12358:1309, 12359:1288,
    12360:1608, 12361:1352, 12362:1672, 12363:1672, 12364:1672, 12365:1544, 12366:1640, 12367:1032,
    12368:1288, 12369:1672, 12370:1672, 12371:1416, 12372:1576, 12373:1416, 12374:1576, 12375:1480,
    12376:1480, 12377:1736, 12378:1736, 12379:1736, 12380:1736, 12381:1528, 12382:1632, 12383:1608,
    12384:1608, 12385:1560, 12386:1608, 12387:1288, 12388:1608, 12389:1672, 12390:1608, 12391:1672,
    12392:1288, 12393:1288, 12394:1752, 12395:1608, 12396:1736, 12397:1816, 12398:1672, 12399:1752,
    12400:1752, 12401:1752, 12402:1672, 12403:1704, 12404:1704, 12405:1672, 12406:1672, 12407:1672,
    12408:1672, 12409:1672, 12410:1672, 12411:1752, 12412:1752, 12413:1752, 12414:1544, 12415:1816,
    12416:1672, 12417:1672, 12418:1560, 12419:1416, 12420:1736, 12421:1352, 12422:1752, 12423:1224,
    12424:1544, 12425:1416, 12426:1288, 12427:1560, 12428:1816, 12429:1560, 12430:1416, 12431:1736,
    12432:1752, 12433:1752, 12434:1544, 12435:1672, 12436:1570, 12437:1376, 12438:1384, 12441:2048,
    12442:2048, 12443:1024, 12444:1024, 12445:1504, 12446:1504, 12447:2048, 12448:2048, 12449:1200,
    12450:1544, 12451:1160, 12452:1480, 12453:1200, 12454:1520, 12455:1224, 12456:1544, 12457:1352,
    12458:1568, 12459:1464, 12460:1640, 12461:1672, 12462:1704, 12463:1416, 12464:1576, 12465:1608,
    12466:1672, 12467:1416, 12468:1576, 12469:1672, 12470:1704, 12471:1672, 12472:1704, 12473:1568,
    12474:1672, 12475:1672, 12476:1704, 12477:1544, 12478:1640, 12479:1416, 12480:1480, 12481:1608,
    12482:1608, 12483:1184, 12484:1504, 12485:1640, 12486:1568, 12487:1672, 12488:1448, 12489:1448,
    12490:1640, 12491:1528, 12492:1480, 12493:1672, 12494:1352, 12495:1656, 12496:1736, 12497:1736,
    12498:1336, 12499:1448, 12500:1512, 12501:1384, 12502:1544, 12503:1544, 12504:1672, 12505:1672,
    12506:1672, 12507:1672, 12508:1672, 12509:1672, 12510:1544, 12511:1224, 12512:1672, 12513:1416,
    12514:1544, 12515:1352, 12516:1672, 12517:1352, 12518:1672, 12519:1032, 12520:1288, 12521:1416,
    12522:1200, 12523:1672, 12524:1544, 12525:1480, 12526:1192, 12527:1544, 12528:1672, 12529:1672,
    12530:1448, 12531:1528, 12532:1608, 12533:1184, 12534:1352, 12535:1544, 12536:1810, 12537:1976,
    12538:1448, 12539:1024, 12540:1672, 12541:1528, 12542:1528, 12543:2048, 65377:1024, 65378:1024,
    65379:1024, 65380:1024, 65381:1024, 65382:1024, 65383:1024, 65384:1024, 65385:1024, 65386:1024,
    65387:1024, 65388:1024, 65389:1024, 65390:1024, 65391:1024, 65392:1024, 65393:1024, 65394:1024,
    65395:1024, 65396:1024, 65397:1024, 65398:1024, 65399:1024, 65400:1024, 65401:1024, 65402:1024,
    65403:1024, 65404:1024, 65405:1024, 65406:1024, 65407:1024, 65408:1024, 65409:1024, 65410:1024,
    65411:1024, 65412:1024, 65413:1024, 65414:1024, 65415:1024, 65416:1024, 65417:1024, 65418:1024,
    65419:1024, 65420:1024, 65421:1024, 65422:1024, 65423:1024, 65424:1024, 65425:1024, 65426:1024,
    65427:1024, 65428:1024, 65429:1024, 65430:1024, 65431:1024, 65432:1024, 65433:1024, 65434:1024,
    65435:1024, 65436:1024, 65437:1024, 65438:1024, 65439:1024,
}
ADVANCE_UNITS_PER_EM = 2048
DEFAULT_ADVANCE = 2048

# R's cex used for the label layout (wordlayout(..., cex = 1.28)) and the
# 12 pt base size of KH Coder's plot device.
LAYOUT_CEX = 1.28
BASE_POINTS = 12.0
# Box scale of KH Coder's wordlayout call (limits -1..1 of the plot region).
BOX_SCALE = 2.16
TAIL_RE = re.compile("g|j|p|q|y")


def plot_geometry(plot_size: int) -> dict:
    """Image size and plot region of KH Coder's network picture (4:3, margins 4,4,1,1 lines)."""
    size = int(plot_size)
    dpi = 72 if size <= 640 else int(72 * size / 640)
    height = size
    width = int(size * 4 / 3)
    margin = 0.2 * dpi
    return {
        "dpi": dpi,
        "width": width,
        "height": height,
        "region_width": width - 5 * margin,
        "region_height": height - 5 * margin,
        "k": dpi / 72.0,
        "em": BASE_POINTS * LAYOUT_CEX * dpi / 72.0,
    }


def advance_units(char: str) -> int:
    return MEIRYO_UI_ADVANCE.get(ord(char), DEFAULT_ADVANCE)


def text_size_px(word: str, em: float) -> tuple[float, float]:
    """Width and height of a label in pixels as wordlayout measures it (ceil per character)."""
    width = sum(math.ceil(advance_units(ch) / ADVANCE_UNITS_PER_EM * em) for ch in word)
    height = math.ceil(0.75 * em)
    return float(width), float(height)


def _overlaps(x1, y1, w1, h1, boxes) -> bool:
    """wordcloud's is_overlap.cpp."""
    for x2, y2, w2, h2 in boxes:
        if (x1 + w1 > x2 if x1 < x2 else x2 + w2 > x1) and (y1 + h1 > y2 if y1 < y2 else y2 + h2 > y1):
            return True
    return False


def wordlayout(x, y, words: Sequence[str], angles, widths, heights, xlim=(-1.0, 1.0), ylim=(-1.0, 1.0),
               max_iterations: int = 500000):
    """KH Coder's wordlayout (network.txt 2083-2154): a spiral search from each word's own start.

    ``angles`` holds the start angle of each word (runif(1, 0, 2*pi) in order), ``widths`` and
    ``heights`` the box sizes in layout units. Returns the box centres (x, y) and the iteration count.
    """
    x = [float(v) for v in x]
    y = [float(v) for v in y]
    sdx = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    sdy = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
    if sdx == 0:
        sdx = 1.0
    if sdy == 0:
        sdy = 1.0
    boxes: list = []
    iterations = 0
    for i, word in enumerate(words):
        radius = 0.0
        theta = float(angles[i])
        xo, yo = x[i], y[i]
        x1, y1 = xo, yo
        wid, ht = float(widths[i]), float(heights[i])
        if TAIL_RE.search(word):
            ht = ht + ht * 0.2
        while True:
            fits = (
                x1 - 0.5 * wid > xlim[0] and y1 - 0.5 * ht > ylim[0]
                and x1 + 0.5 * wid < xlim[1] and y1 + 0.5 * ht < ylim[1]
            )
            if fits and not _overlaps(x1 - 0.5 * wid, y1 - 0.5 * ht, wid, ht, boxes):
                boxes.append((x1 - 0.5 * wid, y1 - 0.5 * ht, wid, ht))
                break
            theta += 0.1
            radius += 0.1 * 0.1 / (2 * math.pi)
            x1 = xo + sdx * radius * math.cos(theta)
            y1 = yo + sdy * radius * math.sin(theta)
            iterations += 1
            if iterations > max_iterations:
                boxes.append((x1 - 0.5 * wid, y1 - 0.5 * ht, wid, ht))
                break
    centres_x = [b[0] + 0.5 * b[2] for b in boxes]
    centres_y = [b[1] + 0.5 * b[3] for b in boxes]
    return centres_x, centres_y, iterations


def start_angles(count: int) -> np.ndarray:
    """runif(1, 0, 2*pi) for each word in order, from the same R stream as khnet (seed 100)."""
    return qkhnet.r_runif(100, count) * 2 * math.pi


def min_max(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    low, high = arr.min(), arr.max()
    if high == low:
        return np.zeros_like(arr)
    return (arr - low) / (high - low)


def final_positions(layout, words: Sequence[str], plot_size: int = 640, avoid_overlap: bool = True) -> np.ndarray:
    """Node positions in 0..1 per axis.

    With ``avoid_overlap`` the label step moves the nodes first (KH Coder's wordlayout, with the
    label boxes measured as in the picture); without it the layout is only min-max scaled.
    """
    xy = np.asarray(layout, dtype=float).reshape(-1, 2)
    if len(words) != len(xy):
        raise ValueError("one word per layout row is needed")
    if avoid_overlap and len(words) > 1:
        geo = plot_geometry(plot_size)
        widths, heights = [], []
        for word in words:
            w_px, h_px = text_size_px(word, geo["em"])
            widths.append(w_px / geo["region_width"] * BOX_SCALE)
            heights.append(h_px / geo["region_height"] * BOX_SCALE)
        cx, cy, _ = wordlayout(xy[:, 0], xy[:, 1], words, start_angles(len(words)), widths, heights)
        xy = np.column_stack([cx, cy])
    return np.column_stack([min_max(xy[:, 0]), min_max(xy[:, 1])])
