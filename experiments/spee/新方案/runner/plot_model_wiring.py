"""Render the XLinear and SPEE wiring for the Figure 2 comparison."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUTPUT = Path(__file__).resolve().parents[1] / "reports/paper-examples/figure2-model-wiring.png"
INK = "#1b2b43"
MUTED = "#475974"
ACCENT = "#006e62"
FONT = FontProperties(family=["Microsoft YaHei", "DejaVu Sans"])


def main():
    figure, axis = plt.subplots(figsize=(12, 7.4), facecolor="white")
    axis.set_position((0, 0, 1, 1))
    axis.set(xlim=(0, 14), ylim=(0, 8))
    axis.axis("off")

    def label(x, y, words, size=12, color=INK, align="left"):
        axis.text(x, y, words, fontproperties=FONT, fontsize=size,
                  color=color, ha=align, va="center", linespacing=1.5)

    def box(x, y, width, height, words, add_on=False):
        color, fill = (ACCENT, "#edf7f4") if add_on else ("#a6b7cc", "#f2f6fb")
        axis.add_patch(FancyBboxPatch((x, y), width, height,
                                     boxstyle="round,pad=0.02,rounding_size=0.10",
                                     edgecolor=color, facecolor=fill, linewidth=1.2))
        label(x + width / 2, y + height / 2, words, color=ACCENT if add_on else INK, align="center")

    def arrow(start, end, add_on=False, bend=0.0):
        axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
                                       mutation_scale=12, linewidth=1.3,
                                       linestyle="--" if add_on else "-",
                                       connectionstyle=f"arc3,rad={bend}",
                                       color=ACCENT if add_on else MUTED))

    label(0.55, 7.46, "图 2   XLinear 与 SPEE 的预测接线", 21)
    label(0.55, 6.96, "蓝灰色为两版共用路径，绿色虚线为 SPEE 的历史统计旁路。", 11, MUTED)

    box(0.55, 4.59, 1.75, 0.97, "标准化后的\n历史窗口")
    box(2.82, 4.59, 2.23, 0.97, "逐窗归一化\n历史投影 + Dropout")
    box(5.70, 4.59, 2.07, 0.97, "TGM\n目标嵌入 + 令牌")
    box(5.70, 3.04, 2.07, 0.93, "VGM 源嵌入\nSPEE 在此相加")
    box(8.46, 3.04, 1.78, 0.93, "VGM\n源 + 目标令牌")
    box(10.90, 4.59, 2.54, 0.97, "预测头与反归一化\n目标特征 + 门控令牌")
    box(0.55, 3.04, 4.50, 0.93,
        "历史均值 μ、对数标准差 log σ\n无偏置、零初始化的 2 → d 投影", add_on=True)

    arrow((2.32, 5.08), (2.79, 5.08))
    arrow((5.07, 5.08), (5.67, 5.08))
    arrow((5.02, 4.57), (5.72, 3.99), bend=0.10)
    arrow((1.43, 4.57), (1.43, 3.99), add_on=True)
    arrow((5.07, 3.50), (5.67, 3.50), add_on=True)
    arrow((7.80, 3.50), (8.43, 3.50))
    arrow((7.76, 4.58), (8.55, 3.98))
    arrow((7.80, 5.08), (10.87, 5.08))
    arrow((10.19, 3.99), (10.99, 4.57))
    label(9.27, 5.35, "TGM 原特征", 10, MUTED, align="center")

    for x, title, body in (
        (0.55, "MS · 单目标预测",
         "TGM 接末列目标。SPEE 只加到前 C−1 路源。\nVGM 使用 C 个输入，预测形状 [B, H, 1]。"),
        (7.08, "M · 多目标预测",
         "TGM 接每路目标嵌入。SPEE 加到全部 C 路源。\nVGM 使用 2C 个输入，预测形状 [B, H, C]。"),
    ):
        axis.plot([x, x + 6.34], [2.45, 2.45], color="#c9d5e2", lw=1)
        label(x, 2.09, title, 15)
        label(x, 1.43, body, 11, MUTED)

    label(0.55, 0.61, "表 7 的 GT 保持全通道骨干和仅令牌预测头。GT-MS 仍排除末列目标统计。", 10, MUTED)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=165)
    plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
