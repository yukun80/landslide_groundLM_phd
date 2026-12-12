"""检查旧主题、绿色色相和实例配色。"""

import colorsys
import re

from backend.settings import HOME


def main() -> None:
    src = HOME / "frontend/src"
    files = [p for p in src.rglob("*") if p.suffix in (".css", ".tsx", ".ts")]
    colors = set()
    for file in files:
        data = file.read_text()
        assert not re.search(
            r"\b(?:green|lime|teal|seagreen|mintcream|emerald)\b", data, re.IGNORECASE
        ), file
        for code in re.findall(r"(?<![\w-])#([0-9a-fA-F]{3,8})\b", data):
            if len(code) in (3, 4):
                code = "".join(x * 2 for x in code[:3])
            if len(code) >= 6:
                colors.add(tuple(bytes.fromhex(code[:6])))
        for values in re.findall(r"rgba?\(([\d ,]+)", data):
            colors.add(tuple(map(int, re.findall(r"\d+", values)[:3])))
    for rgb in colors:
        hue, sat, _val = colorsys.rgb_to_hsv(*(v / 255 for v in rgb))
        assert not (75 <= hue * 360 <= 174 and sat >= 0.04), rgb
    tokens = (src / "styles/tokens.css").read_text()
    for name in ("landslide", "selected", "debris_flow", "water", "primary", "nav"):
        assert "--" + name + ":" in tokens
    print(
        "PASS", len(files), "files", len(colors), "colors, 0 legacy green theme colors"
    )


if __name__ == "__main__":
    main()
