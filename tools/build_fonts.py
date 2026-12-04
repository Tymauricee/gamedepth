"""Schriften für die Live-Demo erzeugen (einmalig, Ergebnis liegt in fonts/).

Quelle: Mona Sans von GitHub, variable Schrift mit Breite und Stärke, SIL Open Font License 1.1
  https://raw.githubusercontent.com/google/fonts/main/ofl/monasans/MonaSans%5Bwdth,wght%5D.ttf

Daraus werden feste Schnitte (Breite × Stärke) geschnitten und auf lateinische Zeichen gekürzt. Bei der
Zahlenschrift sind die Ziffern gleich breit („Tabellenziffern“), damit die Rechenzeit beim Wechsel von
z. B. 11 auf 16 ms nicht hin und her springt. Weil die Schrift dabei verändert wird, darf sie laut Lizenz
nicht mehr „Mona“ heißen – sie heißt deshalb „GameDepth Sans“.

  python tools/build_fonts.py MonaSans[wdth,wght].ttf
"""
import sys
from pathlib import Path

from fontTools.subset import Options, Subsetter
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

FAMILY = "GameDepth Sans"
CUTS = {  # Dateiname: (Breite, Stärke, Tabellenziffern)
    "GameDepthSans-Regular.ttf": (100, 400, False),
    "GameDepthSans-Medium.ttf": (100, 500, False),
    "GameDepthSans-SemiBold.ttf": (100, 600, False),
    "GameDepthSans-WideSemiBold.ttf": (112, 600, False),
    "GameDepthSans-Numbers.ttf": (88, 560, True),
}
TEXT = ("".join(chr(c) for c in range(0x20, 0x7F)) + "".join(chr(c) for c in range(0xA0, 0x100))
        + "–—‘’‚“”„…•·×→←↑↓●−∑ŷ≈≤≥₁₂")  # dazu Zeichen für Formeln (Poster)


def freeze_tabular_figures(font):
    """Ziffern dauerhaft auf ihre gleich breiten Varianten umstellen (OpenType-Feature tnum)."""
    gsub = font["GSUB"].table
    lookups = {i for rec in gsub.FeatureList.FeatureRecord if rec.FeatureTag == "tnum"
               for i in rec.Feature.LookupListIndex}
    mapping = {}
    for i in lookups:
        for sub in gsub.LookupList.Lookup[i].SubTable:
            mapping.update(getattr(sub, "mapping", {}) or {})
    for table in font["cmap"].tables:
        for code in range(ord("0"), ord("9") + 1):
            if code in table.cmap and table.cmap[code] in mapping:
                table.cmap[code] = mapping[table.cmap[code]]


def rename(font, style):
    name = font["name"]
    for rec in list(name.names):
        if rec.nameID in (1, 2, 3, 4, 6, 16, 17, 21, 22, 25):
            name.removeNames(nameID=rec.nameID)
    full = f"{FAMILY} {style}"
    for nid, value in ((1, full), (2, "Regular"), (3, f"{full};gamedepth"), (4, full),
                       (6, full.replace(" ", "")), (16, FAMILY), (17, style)):
        name.setName(value, nid, 3, 1, 0x409)
        name.setName(value, nid, 1, 0, 0)


def main(src, out_dir="fonts"):
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    for file, (width, weight, tabular) in CUTS.items():
        font = instantiateVariableFont(TTFont(src), {"wdth": width, "wght": weight})
        if tabular:
            freeze_tabular_figures(font)
        opts = Options()
        opts.layout_features = ["kern", "liga", "calt", "ccmp", "locl", "mark", "mkmk"]
        opts.name_IDs = ["*"]
        opts.notdef_outline = True
        sub = Subsetter(opts)
        sub.populate(text=TEXT)
        sub.subset(font)
        rename(font, file.removeprefix("GameDepthSans-").removesuffix(".ttf"))
        font.save(out / file)
        print(f"{out / file}: Breite {width}, Stärke {weight}{', Tabellenziffern' if tabular else ''}")


if __name__ == "__main__":
    main(sys.argv[1])
