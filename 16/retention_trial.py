from math import sqrt

# Segment, control churns, offer churns, customers per arm
for name, c, t, n in [("A", 700, 650, 1000), ("B", 400, 150, 1000)]:
    pc, pt = c / n, t / n
    effect = pc - pt
    se = sqrt((pc * (1 - pc) + pt * (1 - pt)) / n)
    margin = 180 * effect - 35
    print(name, round(effect, 3), round(margin, 2),
          round(margin - 1.96 * 180 * se, 2),
          round(margin + 1.96 * 180 * se, 2))
