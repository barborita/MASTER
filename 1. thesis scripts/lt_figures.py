"""
LITHUANIAN COPIES OF THE THESIS FIGURES
=======================================
Used by Master_thesis_code.py, simulation.py and financial_analysis.py.
After a figure is saved in English as  name.pdf / name.png, save_lithuanian()
translates every text in it (titles, axis labels, tick labels, legends, notes)
and saves the same figure as  MASTER/graphs_lt/name_lt.pdf / name_lt.png.

- Translations are in the table TRANSLATIONS below: change a Lithuanian term
  there and it changes in every figure.
- Numbers get a decimal comma (0.975 -> 0,975), as Lithuanian requires.
- Any text that is left in English is listed in lt_untranslated.txt, so nothing
  slips through unnoticed.
"""

import os
import re
from pathlib import Path
from matplotlib.text import Text
from matplotlib.axis import Axis
from matplotlib.ticker import Formatter

LT_FOLDER = "graphs_lt"       # Lithuanian figures are saved in this subfolder
COLLECT_FILE = os.environ.get("LT_COLLECT")   # test runs only: list all figure texts


# ---------------------------------------------------------------------------
# English -> Lithuanian. Longer phrases are replaced before shorter ones,
# so a phrase is translated as a whole before its single words are.
# ---------------------------------------------------------------------------
TRANSLATIONS = {
    # ---- risk measures and general terms -----------------------------------
    "Extremile": "Ekstremilis",
    "Expectile": "Ekspektilis",
    "Extr.": "Ekstr.",
    " vs ": " / ",
    "other measures": "kiti matai",
    "All measures together": "Visi matai kartu",

    # ---- matched-capital sweeps (storms and S&P 500) -----------------------
    "Statistical price at equal capital - bootstrap":
        "Statistinė kaina esant vienodam kapitalui – savirankos metodas",
    "Statistical price at equal capital - asymptotic formulas":
        "Statistinė kaina esant vienodam kapitalui – asimptotinės formulės",
    "(severe storms 1980-2024, n = ": "(stiprios audros 1980–2024, n = ",
    "Statistical price at equal capital, S&P 500 GARCH residuals (n = ":
        "Statistinė kaina esant vienodam kapitalui, S&P 500 GARCH liekanos (n = ",
    "Capital ($bn, 2024)": "Kapitalas (mlrd. $, 2024 m. kainomis)",
    "Capital (standardised loss, units of sigma_t)":
        "Kapitalas (standartizuotas nuostolis, $\\sigma_t$ vienetais)",
    "Relative width of 95% bootstrap CI": "95% savirankos PI santykinis plotis",
    "Relative width of 95% CI (formula)": "95% PI santykinis plotis (formulė)",
    "VaR level p at this capital": "VaR lygis p, atitinkantis šį kapitalą",
    "ES level τ at this capital": "ES lygis τ, atitinkantis šį kapitalą",
    "Extremile level τ at this capital": "Ekstremilio lygis τ, atitinkantis šį kapitalą",
    "Expectile level δ at this capital": "Ekspektilio lygis δ, atitinkantis šį kapitalą",
    "VaR level at this capital": "VaR lygis, atitinkantis šį kapitalą",
    "ES level at this capital": "ES lygis, atitinkantis šį kapitalą",
    "Extremile level at this capital": "Ekstremilio lygis, atitinkantis šį kapitalą",
    "Expectile level at this capital": "Ekspektilio lygis, atitinkantis šį kapitalą",
    "reliable up to": "patikimas iki",
    "$bn": "mlrd. $",
    ("How to read this figure\n\nBottom axis: a capital requirement in $bn.\n"
     "At each value, all four measures are tuned\nto give exactly this amount.\n\n"
     "Top axis (coloured): the level each measure\nneeds to give that amount, "
     "e.g. VaR at p = 0.95.\n\nVertical axis: relative width of the 95%\n"
     "confidence interval = (upper - lower) / capital.\nLower = the amount is "
     "pinned down more precisely.\n\nDashed vertical line: beyond it, fewer than 10\n"
     "observations lie above the capital, so the\nmeasure is not shown (same rule for all four)."):
    ("Kaip skaityti šį paveikslą\n\nApatinė ašis: kapitalo reikalavimas, mlrd. $.\n"
     "Kiekvienoje reikšmėje visi keturi matai\nsuderinti taip, kad duotų būtent šią sumą.\n\n"
     "Viršutinė ašis (spalvota): lygis, kurio reikia\nkiekvienam matui šiai sumai, "
     "pvz., VaR, kai p = 0.95.\n\nVertikali ašis: 95% pasikliautinojo intervalo\n"
     "santykinis plotis = (viršutinis − apatinis) / kapitalas.\nMažesnis – suma "
     "nustatoma tiksliau.\n\nUž brūkšninės vertikalios linijos virš kapitalo\n"
     "yra mažiau nei 10 stebėjimų, todėl matas\nnerodomas (ta pati taisyklė visiems keturiems)."),
    "How to read this figure\n\nData: GARCH-standardised S&P 500 losses,\n":
        "Kaip skaityti šį paveikslą\n\nDuomenys: GARCH standartizuoti S&P 500 nuostoliai,\n",
    ("\n\nBottom axis: capital for one day, in units of\nthat day's volatility; "
     "capital = mu + sigma_t x value.\nAll four measures are tuned to this capital;\n"
     "the top axis shows each measure's own level.\n\nVertical axis: relative width "
     "of the asymptotic\n95% interval (VaR: Hall-Sheather). Lower = more\n"
     "precise. Dotted: bootstrap width, as a check."):
    ("\n\nApatinė ašis: vienos dienos kapitalas tos dienos\nkintamumo vienetais; "
     "kapitalas = μ + $\\sigma_t$ × reikšmė.\nVisi keturi matai suderinti su šiuo kapitalu;\n"
     "viršutinė ašis rodo kiekvieno mato lygį.\n\nVertikali ašis: asimptotinio 95% "
     "intervalo\nsantykinis plotis (VaR – Hall–Sheather). Mažesnis –\n"
     "tikslesnis. Taškinė linija: savirankos plotis, patikrai."),
    "bootstrap (check)": "saviranka (patikra)",

    # ---- weight shapes (storms) ---------------------------------------------
    "Weight shapes at equal capital (": "Svorių formos esant vienodam kapitalui (",
    ", severe storms)": ", stiprios audros)",
    "Weight d(u)": "Svoris d(u)",
    "Position u in the sorted sample (0 = smallest, 1 = largest loss)":
        "Padėtis u surikiuotoje imtyje (0 – mažiausias, 1 – didžiausias nuostolis)",
    "Mean (flat weight)": "Vidurkis (pastovus svoris)",
    "(hard cut-off)": "(staigus nukirtimas)",
    "(smooth ramp)": "(tolygus didėjimas)",
    "largest storm": "didžiausia audra",

    # ---- simulation ---------------------------------------------------------
    "True statistical price at matched capital":
        "Tikroji statistinė kaina esant vienodam kapitalui",
    "Capital level (true ES at this level)": "Kapitalo lygis (tikroji ES šiame lygyje)",
    "True relative width (95%)": "Tikrasis santykinis plotis (95%)",
    "Tail index": "Uodegos indeksas",
    "(variance infinite)": "(dispersija begalinė)",
    "(heavier tail →)": "(sunkesnė uodega →)",
    "(heavier tail ↓)": "(sunkesnė uodega ↓)",
    "< 10 obs. expected above capital": "< 10 tikėtinų steb. virš kapitalo",
    "< 10 observations expected above the capital":
        "< 10 tikėtinų stebėjimų virš kapitalo",
    ("How to read this figure\n\nLosses are simulated from a Pareto distribution\n"
     "with tail index a (smaller a = heavier tail).\n\nAt each capital level, all four "
     "measures are set\nto the level that gives exactly the TRUE capital.\n\n"
     "Vertical axis: spread of the R = 2000 estimates\naround the truth (2.5%-97.5%), "
     "relative to the\ncapital. Lower = the measure pins down the capital\nmore "
     "precisely. No formula is involved.\n\nHollow markers: the sample barely reaches "
     "this\ncapital, so every estimate is mostly extrapolation."):
    ("Kaip skaityti šį paveikslą\n\nNuostoliai modeliuojami iš Pareto skirstinio\n"
     "su uodegos indeksu a (mažesnis a – sunkesnė uodega).\n\nKiekviename kapitalo "
     "lygyje visi keturi matai\nnustatomi tokio lygio, kuris duoda TIKRĄJĮ kapitalą.\n\n"
     "Vertikali ašis: R = 2000 įverčių sklaida\napie tikrąją reikšmę (2.5%–97.5%), "
     "santykinai\nsu kapitalu. Mažesnė – matas tiksliau nustato\nkapitalą. "
     "Formulės nenaudojamos.\n\nTuščiaviduriai žymekliai: imtis vos pasiekia šį\n"
     "kapitalą, todėl kiekvienas įvertis – daugiausia\nekstrapoliacija."),
    "Which risk measure pins down the capital most precisely?":
        "Kuris rizikos matas tiksliausiai nustato kapitalą?",
    ("Each cell: the most precise measure at matched capital, with its true relative "
     "width vs the second best.\nGrey cells with '≈': the two best differ by less than "
     "5% (within simulation noise). Hatched cells: fewer than 10 observations expected "
     "above the capital."):
    ("Kiekvienas langelis: tiksliausias matas esant vienodam kapitalui ir jo tikrasis "
     "santykinis plotis, palyginti su antruoju geriausiu.\nPilki langeliai su „≈“: du "
     "geriausi skiriasi mažiau nei 5% (modeliavimo triukšmo ribose). Užbrūkšniuoti "
     "langeliai: virš kapitalo tikimasi mažiau nei 10 stebėjimų."),
    "Do the framework's asymptotic intervals hold? (share containing the truth)":
        "Ar galioja asimptotiniai pasikliautinieji intervalai? (dalis, apimanti tikrąją reikšmę)",
    "Coverage of VaR 95% interval": "VaR 95% intervalo padengimas",
    "Coverage of the paper's 95% interval": "Straipsnio 95% intervalo padengimas",
    "(capital = true ES-90)": "(kapitalas = tikroji ES-90)",
    "nominal 95%": "nominalus 95%",
    "Sample size n": "Imties dydis n",
    "VaR (paper's density rule)": "VaR (straipsnio tankio taisyklė)",
    "Why the VaR interval fails: the density estimate, not the formula":
        "Kodėl VaR intervalas neveikia: kaltas tankio įvertis, o ne formulė",
    "density at the quantile": "tankis kvantilyje",
    "paper rule": "straipsnio taisyklė",
    "true f": "tikrasis f",
    "How far off are the estimates? (paper-style boxplots)":
        "Kiek įverčiai nutolę nuo tikrosios reikšmės? (stačiakampės diagramos kaip straipsnyje)",
    "Estimate / true capital": "Įvertis / tikrasis kapitalas",
    ("Each box: 2000 estimates of the same true capital (true ES-90), divided by the "
     "truth; dashed line = perfect estimate.\nBox = middle 50% of estimates, whiskers = "
     "middle 95%. Shorter whiskers = more precise. All four measures target the same "
     "capital."):
    ("Kiekviena dėžutė: 2000 to paties tikrojo kapitalo (tikroji ES-90) įverčių, "
     "padalytų iš tikrosios reikšmės; brūkšninė linija – tobulas įvertis.\nDėžutė – "
     "vidurinieji 50% įverčių, ūsai – vidurinieji 95%. Trumpesni ūsai – didesnis "
     "tikslumas. Visi keturi matai skirti tam pačiam kapitalui."),
    ("Is the estimator asymptotically normal? (paper-style, true standard error), "
     "capital = true ES-90"):
    ("Ar įvertinys asimptotiškai normalusis? (kaip straipsnyje, tikroji standartinė "
     "paklaida), kapitalas = tikroji ES-90"),
    "(estimate − truth) / true asymptotic s.e.":
        "(įvertis − tiesa) / tikr. asimpt. st. pakl.",
    "ideal N(0,1): theorem holds": "idealus N(0,1): teorema galioja",
    ("Errors divided by the TRUE asymptotic standard error of the theorem (as in "
     "Figures 2 and 5 of Debrauwer et al.).\nIf the asymptotic theory holds at this "
     "sample size, the curves match the dashed bell; share inside the grey band (top "
     "right) should be 95%."):
    ("Paklaidos, padalytos iš TIKROSIOS teoremos asimptotinės standartinės paklaidos "
     "(kaip Debrauwer ir kt. 2 ir 5 paveiksluose).\nJei asimptotinė teorija galioja "
     "esant šiai imties apimčiai, kreivės sutampa su brūkšniniu varpu; dalis pilkoje "
     "juostoje (viršuje dešinėje) turėtų būti 95%."),
    "coverage\n": "padengimas\n",

    # ---- S&P 500: overview ----------------------------------------------------
    "1. S&P 500 closing price (log scale)": "1. S&P 500 uždarymo kaina (logaritminė skalė)",
    "2. Daily loss in % (positive = the index fell)":
        "2. Dienos nuostolis, % (teigiamas – indeksas krito)",
    "3. 21-day rolling standard deviation of the losses":
        "3. Nuostolių 21 dienos slankusis standartinis nuokrypis",
    "4. Distribution of daily losses (log scale)":
        "4. Dienos nuostolių skirstinys (logaritminė skalė)",
    "Index level": "Indekso reikšmė",
    "Loss (%)": "Nuostolis (%)",
    "Std. dev. (%)": "Stand. nuokrypis (%)",
    "Density (log scale)": "Tankis (logaritminė skalė)",
    "daily losses": "dienos nuostoliai",
    "normal, same mean and s.d.": "normalusis, tas pats vidurkis ir st. nuokrypis",
    "dot-com": "dot-com burbulas",
    "financial crisis": "finansų krizė",
    "tariffs": "muitai",

    # ---- S&P 500: GARCH diagnostics and Hill ----------------------------------
    "AR(1)-GARCH(1,1)-t filtering: diagnostics": "AR(1)-GARCH(1,1)-t filtravimas: diagnostika",
    "GARCH volatility sigma_t (%)": "GARCH kintamumas $\\sigma_t$ (%)",
    "Standardised residuals Z_t": "Standartizuotos liekanos $Z_t$",
    "Autocorrelation of squared losses": "Nuostolių kvadratų autokoreliacija",
    "Autocorrelation of losses": "Nuostolių autokoreliacija",
    "before (L)": "prieš (L)",
    "after (Z)": "po (Z)",
    "Lag (days)": "Vėlavimas (dienomis)",
    "QQ-plot against the fitted Student-t": "QQ grafikas: palyginimas su pritaikytu Stjudento t",
    "Quantiles of the fitted standardised Student-t":
        "Pritaikyto standartizuoto Stjudento t kvantiliai",
    "Ordered residuals Z": "Surikiuotos liekanos Z",
    ("How to read this figure\n\nTop: GARCH removes the volatility clusters;\nthe "
     "residuals Z look homogeneous over time.\n\nMiddle: bars outside the grey band are "
     "significant\nautocorrelations. Squared losses (before) are\nstrongly "
     "autocorrelated: volatility clustering.\nAfter filtering, the bars stay inside the "
     "band.\n\nBottom left: points on the dashed line mean the\nStudent-t fits the "
     "residuals. The right end is the\nloss tail used in the analysis."):
    ("Kaip skaityti šį paveikslą\n\nViršuje: GARCH pašalina kintamumo sankaupas;\n"
     "liekanos Z laike atrodo homogeniškos.\n\nViduryje: stulpeliai už pilkos juostos "
     "ribų –\nreikšmingos autokoreliacijos. Nuostolių kvadratai\n(prieš) stipriai "
     "autokoreliuoti: kintamumo telkimasis.\nPo filtravimo stulpeliai lieka juostos "
     "viduje.\n\nApačioje kairėje: taškai ant brūkšninės linijos\nreiškia, kad Stjudento "
     "t tinka liekanoms.\nDešinysis galas – analizėje naudojama nuostolių uodega."),
    "Tail index of the GARCH residuals (loss tail)":
        "GARCH liekanų uodegos indeksas (nuostolių uodega)",
    "Number k of largest residuals used": "Naudojamų didžiausių liekanų skaičius k",
    "Hill estimate of the tail index": "Uodegos indekso Hill įvertis",
    "Student-t of the GARCH fit: nu = ": "GARCH modelio Stjudento t: ν = ",
    "finite-variance boundary (2)": "baigtinės dispersijos riba (2)",

    # ---- robustness.py: Hill estimates with confidence bands -----------------
    "Tail index: Hill estimates with 95% confidence bands":
        "Uodegos indeksas: Hill įverčiai su 95% pasikliautinosiomis juostomis",
    "95% confidence band": "95% pasikliautinoji juosta",
    "Hill estimate": "Hill įvertis",
    "Number k of largest observations used": "Naudojamų didžiausių stebėjimų skaičius k",
    "S&P 500 GARCH residuals, loss tail": "S&P 500 GARCH liekanos, nuostolių uodega",
    "Severe storms": "Stiprios audros",

    # ---- simulation.py, Part F: Student-t -------------------------------------
    "Student-t: true statistical price at matched capital":
        "Stjudento t: tikroji statistinė kaina esant vienodam kapitalui",
    "dotted: asymptotic formula at the true distribution":
        "taškinė: asimptotinė formulė, apskaičiuota tikrajam skirstiniui",
    "asymptotic formula at the true distribution":
        "asimptotinė formulė, apskaičiuota tikrajam skirstiniui",
    "dashed: Pareto theorem with a = nu (deep-tail limit)":
        "brūkšninė: Pareto teorema, kai a = ν (riba giliai uodegoje)",
    "ES width / VaR width": "ES plotis / VaR plotis",
    "Expectile width / ES width": "Ekspektilio plotis / ES plotis",
    "Ratio of true relative widths": "Tikrųjų santykinių pločių santykis",
    "above 1: VaR more precise\nbelow 1: ES more precise":
        "virš 1: tikslesnė VaR\nžemiau 1: tikslesnė ES",
    "above 1: expectile less precise than ES": "virš 1: ekspektilis mažiau tikslus nei ES",
    "Does the Pareto theorem hold for Student-t? (n = ":
        "Ar Pareto teorema galioja Stjudento t skirstiniui? (n = ",
    ", markers = simulation)": ", žymekliai – modeliavimas)",

    # ---- S&P 500: subsamples ---------------------------------------------------
    "Precision at regulatory sample sizes (S&P 500 GARCH residuals)":
        "Tikslumas esant reguliacinėms imties apimtims (S&P 500 GARCH liekanos)",
    "Estimate / full-sample capital": "Įvertis / visos imties kapitalas",
    ", capital = ": ", kapitalas = ",
    " obs. above)": " steb. virš)",
    "Each box: ": "Kiekviena dėžutė: ",
    (" random subsamples of the GARCH residuals; whiskers = middle 95%. n = 250 is the "
     "Basel one-year window."):
    (" atsitiktinių GARCH liekanų poimčių; ūsai – vidurinieji 95%. n = 250 – Bazelio "
     "vienerių metų langas."),

    # ---- earlier storm figures (week 1 versions in graphs/) -------------------
    "Capital ($bn, 2023)": "Kapitalas (mlrd. $, 2023 m. kainomis)",
    "Capital requirement, expressed as the ES level giving the same capital":
        "Kapitalo reikalavimas, išreikštas ES lygiu, duodančiu tą patį kapitalą",
    "Capital level (equivalent ES level τ)": "Kapitalo lygis (atitinkamas ES lygis τ)",
    "Relative width of 95% CI": "95% PI santykinis plotis",
    "Statistical price of risk measures, severe storms (n = ":
        "Rizikos matų statistinė kaina, stiprios audros (n = ",
    "unreliable": "nepatikima",
    "(grid mass < ": "(svorio dalis imtyje < ",
    "Mean (flat)": "Vidurkis (pastovus svoris)",
    "(unbounded spike)": "(neaprėžtas smaigalys)",
}

# patterns with numbers that change between runs (applied before TRANSLATIONS)
PATTERNS = [
    (r"n = (\d+) days, (\d{4}) to (\d{4}-\d{2})\.",
     r"imties dydis n = \1, laikotarpis \2–\3."),
]


def _decimal_comma(s):
    """Lithuanian number format: 20,000 -> 20 000 (thousands) and 0.975 -> 0,975."""
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "\u00a0", s)
    return re.sub(r"(?<=\d)\.(?=\d)", ",", s)


_ORDER = None


def translate(s):
    global _ORDER
    if not s:
        return s
    if _ORDER is None:
        _ORDER = sorted(TRANSLATIONS, key=len, reverse=True)
    out = s
    for pattern, repl in PATTERNS:
        out = re.sub(pattern, repl, out)
    for en in _ORDER:
        if en in out:
            out = out.replace(en, TRANSLATIONS[en])
    return _decimal_comma(out)


class _LTFormatter(Formatter):
    """Wraps an axis' tick formatter: same ticks, Lithuanian text and decimal comma."""

    def __init__(self, base):
        self.base = base

    def set_axis(self, axis):
        super().set_axis(axis)
        self.base.set_axis(axis)

    def set_locs(self, locs):
        self.base.set_locs(locs)

    def __call__(self, x, pos=None):
        return translate(self.base(x, pos))

    def format_ticks(self, values):
        self.set_locs(values)
        return [self(v, i) for i, v in enumerate(values)]

    def get_offset(self):
        return translate(self.base.get_offset())


def _collect(fig):
    """Test mode: write every text of the figure to COLLECT_FILE."""
    fig.canvas.draw()
    texts = {t.get_text() for t in fig.findobj(Text) if t.get_text().strip()}
    with open(COLLECT_FILE, "a", encoding="utf-8") as f:
        for t in sorted(texts):
            f.write(t.replace("\n", "\\n") + "\n")


def save_lithuanian(fig, stem, dpi=300):
    """Translate the (already saved) English figure in place and save name_lt.*"""
    stem = Path(stem)
    if COLLECT_FILE:
        _collect(fig)
    for axis in fig.findobj(Axis):
        for getter, setter in ((axis.get_major_formatter, axis.set_major_formatter),
                               (axis.get_minor_formatter, axis.set_minor_formatter)):
            f = getter()
            if not isinstance(f, _LTFormatter):
                setter(_LTFormatter(f))
    for t in fig.findobj(Text):
        txt = t.get_text()
        if txt:
            t.set_text(translate(txt))
    folder = Path(__file__).resolve().parent.parent / LT_FOLDER   # MASTER/graphs_lt
    folder.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{stem.name}_lt.{ext}", dpi=dpi)
    _report_untranslated(fig, stem)
    print(f"saved {LT_FOLDER}/{stem.name}_lt.pdf and .png (Lithuanian)")


# words that may stay as they are in a Lithuanian figure
_KEEP = {"VaR", "ES", "MINVAR", "PH", "COVID", "QQ", "GARCH", "AR", "S&P", "CI",
         "D&Z", "Pareto", "Hill", "Student", "Hall", "Sheather", "Silverman",
         "Basel", "FRTB", "NOAA", "Ljung", "Box", "ARCH", "LM", "bn", "mathdefault",
         "sigma", "nu", "mu", "alpha", "tau", "delta", "x", "n", "a", "k", "t", "z",
         "p", "e", "d", "u", "r", "f", "h", "B", "R", "C", "L", "Z", "M", "S", "P",
         "times", "dot", "com", "Debrauwer", "kt", "pvz", "mlrd", "st", "steb", "Ekstr"}


def _report_untranslated(fig, stem):
    """List texts that still contain English words, so they can be added above."""
    fig.canvas.draw()
    left = set()
    for t in fig.findobj(Text):
        for w in re.findall(r"[A-Za-zĄČĘĖĮŠŲŪŽąčęėįšųūž]{2,}", t.get_text()):
            if w not in _KEEP and not _is_lithuanian(w):
                left.add(t.get_text())
                break
    if left:
        with open(Path(__file__).resolve().parent.parent / LT_FOLDER / "lt_untranslated.txt",
                  "a", encoding="utf-8") as f:
            for t in sorted(left):
                f.write(f"{stem.name}: {t!r}\n")


_LT_WORDS = None


def _is_lithuanian(word):
    global _LT_WORDS
    if _LT_WORDS is None:
        lt_texts = list(TRANSLATIONS.values()) + [repl for _, repl in PATTERNS]
        _LT_WORDS = {w.lower() for v in lt_texts
                     for w in re.findall(r"[A-Za-zĄČĘĖĮŠŲŪŽąčęėįšųūž]{2,}", v)}
    return word.lower() in _LT_WORDS
