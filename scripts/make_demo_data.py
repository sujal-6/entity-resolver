"""Generate a synthetic pair of company registers (+ ground truth + a 2,500-row key) for demos and tests.

    python3 scripts/make_demo_data.py 50000 demo_data

Noise modelled on a real benchmark: case/period/suffix variants, abbreviations, typos, truncations,
empty names, city codes, mixed date formats, near-duplicate decoys, renamed companies, duplicate rows.
"""
import random, csv, datetime, sys
R = random.Random(11)
SYL = "pel tej ula kri wen bha ori far dha yor gau mah ith nir lor var sol zal hal qui dra ald shan vik ume jag erz kal ras tor ful bra cor nor pra".split()
END = "ika wan ell esh orn uri ara avi una yer ith oda ust ind ura zon raj ale oss ane ond arn".split()
stems = list({R.choice(SYL).capitalize() + R.choice(END) for _ in range(5000)})[:760]
stems += "Summit Kiln Newel Oakmont Stonebridge Maplecroft Whitecliff Fairmont Mistral Nimbus Obsidian Crescent Solstice Vanguard Fulcrum Tessera Oakhurst Brackish Delphi Lakeside Mortise Quoin Stonebridge".split()
stems = list(dict.fromkeys(stems))
MID = ["", "", "Group", "Allied", "Imports", "Exports", "United", "Global", "National", "International", "Overseas", "Brothers", "and Sons", "& Co"]
IND = "Packaging Motors Bearings Steel Fisheries Pigments Adhesives Granite Minerals Alloys Agro Solutions Textiles Metals Finance Ceramics Glass Shipping Systems Castings Timber Forgings Trading Logistics Resins Capital Paper Foods Holdings Power Seeds Cables Fasteners Rubber Electronics Engineering Infrastructure Pharmaceuticals Chemicals Technologies Industries Polymers Cement Marine Chemicals Cheicals".split()
IND = list(dict.fromkeys([i for i in IND if i != "Cheicals"]))
ABBR = {"International": "Intl", "Industries": "Inds", "Engineering": "Engg", "Electronics": "Elec", "Infrastructure": "Infra", "Pharmaceuticals": "Pharma", "Brothers": "Bros", "Chemicals": "Chem"}
J = {
 "JP": (["Yokohama","Tokyo","Fukuoka","Osaka","Nagoya"], [("Co Ltd",.55),("KK",.4),("Kabushiki Kaisha",.05)]),
 "DE": (["Stuttgart","Frankfurt","Hamburg","Koln","Munchen","Dusseldorf","Berlin"], [("GmbH",.5),("AG",.4),("Aktiengesellschaft",.1)]),
 "AE": (["Abu Dhabi","Sharjah","Dubai"], [("LLC",.5),("FZE",.5)]),
 "SG": (["Singapore"]*10+["Singapore"], [("Pte Ltd",.9),("Pte Limited",.1)]),
 "BR": (["Belo Horizonte","Curitiba","Sao Paulo","Rio de Janeiro"], [("Ltda",.5),("SA",.5)]),
 "GB": (["Leeds","Bristol","Birmingham","Sheffield","London","Manchester","Edinburgh","Glasgow"], [("PLC",.5),("Limited",.3),("Ltd",.2)]),
 "US": (["Chicago","Boston","Seattle","Houston","New York","Denver","Dallas","Atlanta","Phoenix"], [("LLC",.33),("Inc",.29),("Corporation",.25),("Corp",.07),("Incorporated",.06)]),
 "NL": (["Rotterdam","Eindhoven","Amsterdam","Utrecht"], [("NV",.5),("BV",.5)]),
 "IN": (["Pune","Chennai","Bengaluru","Mumbai","Hyderabad","Kolkata","Jaipur","Delhi","Surat","Indore"], [("Private Limited",.35),("Limited",.3),("Ltd",.17),("Pvt Ltd",.08),("Pvt Limited",.05),("Private Ltd",.05)]),
 "FR": (["Paris","Toulouse","Nantes","Marseille","Lyon","Lille"], [("SARL",.5),("SA",.5)]),
}
TYPES = ["Tower","Commerce House","Industrial Estate","Trade Centre","Compound","Business Park","Works","Export Promotion Zone","Phase II","Chambers"]
def pick(lst):
    r = R.random(); c = 0
    for v, w in lst:
        c += w
        if r < c: return v
    return lst[-1][0]
def make_entity():
    j = R.choice(list(J))
    cities, sufs = J[j]
    c = R.choice(cities)
    y = R.randint(1954, 2024)
    d = datetime.date(y, R.randint(1, 12), R.randint(1, 28))
    return dict(stem=R.choice(stems), mid=R.choice(MID), ind=R.choice(IND), suf=pick(sufs), j=j, city=c,
                addr=(R.randint(1, 400), R.choice(TYPES)), date=d, ref=R.randint(10**7, 10**8-1) if R.random() < .28 else None,
                has_addr=R.random() < .45)
def typo(w):
    if len(w) < 4: return w
    i = R.randrange(1, len(w) - 1); k = R.random()
    if k < .3: return w[:i] + w[i+1] + w[i] + w[i+2:] if i+2 <= len(w) else w
    if k < .55: return w[:i] + w[i+1:]
    if k < .8: return w[:i] + w[i] + w[i:]
    return w[:i] + R.choice("aeiourstnl") + w[i+1:]
SUFSTYLE = {"SA":["SA","S.A.","S.A","sa"],"LLC":["LLC","LLC.","L.L.C.","llc"],"NV":["N.V.","NV","N.V"],"BV":["B.V.","BV","B.V","bv"],"GmbH":["GmbH","GMBH","gmbh","G.m.b.H."],
 "Pte Ltd":["Pte Ltd","Pte. Ltd.","PTE LTD","PTE. LTD."],"Co Ltd":["Co Ltd","CO LTD","Co., Ltd.","Co. Ltd"],"PLC":["PLC","plc","P.L.C.","Plc"],"Ltda":["Ltda","LTDA","Ltda."],
 "FZE":["FZE","Fze","F.Z.E."],"SARL":["SARL","Sarl","S.A.R.L."],"AG":["AG","A.G."],"KK":["KK","K.K."]}
SUFALT = {"Limited":["Ltd"],"Ltd":["Limited"],"Corporation":["Corp"],"Corp":["Corporation"],"Incorporated":["Inc"],"Inc":["Incorporated"],"Kabushiki Kaisha":["KK"],"KK":["Kabushiki Kaisha"],
 "Aktiengesellschaft":["AG"],"AG":["Aktiengesellschaft"],"Pte Ltd":["Pte Limited"],"Pte Limited":["Pte Ltd"],"Private Limited":["Pvt Ltd","P Ltd","Private Ltd","Pvt Limited"],"Pvt Ltd":["Private Limited","Pvt Limited"]}
def render_name(e, side, name_override=None):
    toks = [e['stem']] + ([e['mid']] if e['mid'] else []) + [e['ind']]
    if name_override: toks = name_override
    toks = list(toks)
    if R.random() < .04:   # abbreviation
        for i, t in enumerate(toks):
            if t in ABBR: toks[i] = ABBR[t] + (R.choice(["", "."])); break
    if R.random() < .03:
        toks = [("&" if t == "and" else t) for t in " ".join(toks).replace("and Sons", "&_Sons").replace("& Co", "&_Co").split()]
    s = " ".join(toks).replace("&_", "& ")
    if R.random() < .5: s = s.replace("and Sons", "& Sons")
    if R.random() < .03: s = s.replace("Sons", "Son")
    if R.random() < .07:
        ws = s.split(); k = R.randrange(len(ws)); ws[k] = typo(ws[k]); s = " ".join(ws)
    r = R.random()
    if r < .013:
        ws = s.split(); s = " ".join(ws[:-1]) if len(ws) > 2 and R.random() < .5 else " ".join(ws[:-1] + [ws[-1][:-1]])
    suf = e['suf']
    if R.random() < .1 and suf in SUFALT: suf = R.choice(SUFALT[suf])
    if suf in SUFSTYLE: suf = R.choice(SUFSTYLE[suf])
    elif R.random() < .3: suf = suf.replace("Ltd", "Ltd.").replace("Limited", "Limited") if R.random()<.5 else suf
    if R.random() < .015: suf = ""
    elif R.random() < .006: suf = suf.replace("Ltd", "td")
    s = (s + " " + suf).strip()
    r = R.random()
    if r < .10: s = s.upper()
    elif r < .13: s = s.lower()
    elif r < .22: s = "".join(c.upper() if R.random() < .5 else c for c in s) if False else s.title().replace("And", "and")
    if R.random() < .06: s = s.replace(" ", "  ", 1)
    if R.random() < .006: s = ""
    return s
def datestr(d):
    r = R.random()
    if r < .20: return d.isoformat()
    if r < .40: return str(d.year)
    if r < .60: return f"{d.day} {d.strftime('%b')} {d.year}"
    if r < .78: return f"{d.day:02d}/{d.month:02d}/{d.year}"
    return f"{d.month:02d}/{d.day:02d}/{d.year}"
def render_row(e, side, name_override=None):
    name = render_name(e, side, name_override)
    jur = e['j'] if R.random() > .083 else ""
    city = e['city']; addr = f"{e['addr'][0]} {e['addr'][1]}, {city}" if e['has_addr'] and R.random() < .95 else ""
    r = R.random()
    if r < .222: city = ""
    elif r < .32: city = city[:3].upper()
    if R.random() < .003 and addr: city, addr = addr, e['city']
    date = "" if R.random() < .38 else datestr(e['date'])
    ref = f"{side}{e['ref']}" if e['ref'] and R.random() < .8 else ""
    return [name, jur, city, addr, date, ref]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 50000
nboth = int(N * .63 * .97); 
A, B, truth_ent = [], [], []
ents = []
def twin(e):
    t = dict(e)
    k = R.random()
    if k < .35: t['j'] = R.choice([x for x in J if x != e['j']]); t['city'] = R.choice(J[t['j']][0]); t['suf'] = pick(J[t['j']][1])
    elif k < .6: t['ind'] = R.choice(IND)
    elif k < .8: t['stem'] = R.choice([s for s in stems if s[:3] == e['stem'][:3]] or stems)
    else: t['mid'] = R.choice(MID)
    t['date'] = datetime.date(R.randint(1954, 2024), R.randint(1, 12), R.randint(1, 28)); t['ref'] = None; t['has_addr'] = R.random() < .45
    t['addr'] = (R.randint(1, 400), R.choice(TYPES))
    return t
rows_a = []; rows_b = []
eid = 0
def add(e, na, nb, rename=False):
    global eid
    for _ in range(na): rows_a.append((eid, render_row(e, 'A')))
    for _ in range(nb):
        ov = None
        if rename and _ == 0: ov = [R.choice(stems), R.choice(MID) or "Group", R.choice(IND)]
        rows_b.append((eid, render_row(e, 'B', ov)))
    eid += 1
nA = nB = 0
while len(rows_a) < N * .98 or len(rows_b) < N * .98:
    e = make_entity()
    r = R.random()
    if r < .60:
        na = 1 + (R.random() < .03); nb = 1 + (R.random() < .035)
        add(e, na, nb, rename=R.random() < .05)
    elif r < .80: add(e, 1 + (R.random() < .02), 0)
    else: add(e, 0, 1 + (R.random() < .02))
    if R.random() < .20:  # decoy twin, only on the opposite side
        t = twin(e); (add(t, 1, 0) if R.random() < .5 else add(t, 0, 1))
R.shuffle(rows_a); R.shuffle(rows_b)
rows_a = rows_a[:N]; rows_b = rows_b[:N]
hdr = ["record_id","name","jurisdiction","city","address_line","incorporated","registry_ref"]
d = sys.argv[2] if len(sys.argv) > 2 else "demo_data"
import os; os.makedirs(d, exist_ok=True)
for fn, rows, p in (("register_a.csv", rows_a, "A"), ("register_b.csv", rows_b, "B")):
    with open(f"{d}/{fn}", "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr)
        for k, (e, r) in enumerate(rows): w.writerow([f"{p}{k:06d}"] + r)
byB = {}
for k, (e, r) in enumerate(rows_b): byB.setdefault(e, []).append(f"B{k:06d}")
truth = [(f"A{k:06d}", b) for k, (e, r) in enumerate(rows_a) for b in byB.get(e, [])]
open(f"{d}/truth.csv", "w").write("\n".join(f"{a},{b}" for a, b in truth) + "\n")
sel = sorted(R.sample(range(len(rows_a)), 2500))
tmap = {}
for a, b in truth: tmap.setdefault(a, []).append(b)
with open(f"{d}/sample_key.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["a_record_id", "b_record_id"])
    for k in sel:
        a = f"A{k:06d}"
        if a in tmap:
            for b in tmap[a]: w.writerow([a, b])
        else: w.writerow([a, ""])
print(len(rows_a), len(rows_b), len(truth), "true pairs;", sum(1 for k in sel if f"A{k:06d}" not in tmap), "of 2500 key rows unmatched")
