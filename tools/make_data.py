"""
Builds the synthetic data used by the project. Everything is fictional.

    python tools/make_data.py

Writes:
  data/erp.sql            the ERP: customers, service contracts, products and units sold
  data/eval/emails.jsonl  250 labelled customer emails (English, Spanish, Basque)

The same seed always gives the same files. The 12 demo emails in data/samples
use the first 11 units, which are kept exactly as they were.
"""
from __future__ import annotations

import json
import random
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phrases as P  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261125
rng = random.Random(SEED)

CATALOG = [
    ("HPU-220", "Hydraulic Power Unit 22 kW", "Power units"),
    ("GP-45", "Gear Pump 45 cc", "Pumps"),
    ("AXP-90", "Axial Piston Pump 90 cc", "Pumps"),
    ("CVB-12", "Control Valve Block 12-station", "Valves"),
    ("HC-300", "Hydraulic Cylinder 300 mm stroke", "Cylinders"),
]
MODELS = [c[0] for c in CATALOG]

# company, city, country code, phone prefix, language of its emails, contract
ORIGINAL = [
    ("Brennan Packaging Ltd", "Leeds", "UK", "+44 113", "en", "Standard"),
    ("Ostrava Steelworks a.s.", "Ostrava", "CZ", "+420 596", "en", "None"),
    ("Marlow Plastics GmbH", "Augsburg", "DE", "+49 821", "en", "Premium"),
    ("Duro Mining Equipment", "Antofagasta", "CL", "+56 55", "en", "Standard"),
    ("Talleres Arrieta S.L.", "Vitoria-Gasteiz", "ES", "+34 945", "es", "Standard"),
    ("Northfield Agritech Inc.", "Fargo", "US", "+1 701", "en", "None"),
    ("Kaiser Marine BV", "Rotterdam", "NL", "+31 10", "en", "Premium"),
    ("Halden Foods AS", "Bergen", "NO", "+47 55", "en", "Standard"),
]
ORIGINAL_UNITS = [
    ("VH-2503-01842", "HPU-220", "Brennan Packaging Ltd", "2025-03-14", 24, "Leeds, UK"),
    ("VH-2211-00417", "GP-45", "Ostrava Steelworks a.s.", "2022-11-02", 24, "Ostrava, CZ"),
    ("VH-2212-00431", "GP-45", "Ostrava Steelworks a.s.", "2022-12-05", 24, "Ostrava, CZ"),
    ("VH-2406-02210", "AXP-90", "Marlow Plastics GmbH", "2024-06-20", 24, "Augsburg, DE"),
    ("VH-2601-00095", "CVB-12", "Brennan Packaging Ltd", "2026-01-09", 24, "Leeds, UK"),
    ("VH-2508-01377", "HC-300", "Duro Mining Equipment", "2025-08-30", 12, "Antofagasta, CL"),
    ("VH-2409-01650", "HPU-220", "Talleres Arrieta S.L.", "2024-09-15", 36, "Vitoria-Gasteiz, ES"),
    ("VH-2502-00718", "AXP-90", "Northfield Agritech Inc.", "2025-02-11", 24, "Fargo, US"),
    ("VH-2604-00322", "HPU-220", "Kaiser Marine BV", "2026-04-28", 24, "Rotterdam, NL"),
    ("VH-2310-01104", "CVB-12", "Halden Foods AS", "2023-10-03", 24, "Bergen, NO"),
    ("VH-2512-00960", "HC-300", "Halden Foods AS", "2025-12-01", 24, "Bergen, NO"),
]
# Basque Country: emails in Basque or Spanish ("eu")
BASQUE = [
    ("Forjas Ibaizabal S.A.", "Durango"), ("Mecanizados Urola S.L.", "Azpeitia"),
    ("Galdaketa Packaging S.L.", "Galdakao"), ("Ondarroa Arrain Kontserbak S.L.", "Ondarroa"),
    ("Lea Artibai Plastikoak S.Coop.", "Markina-Xemein"), ("Deba Precision Tools S.L.", "Eibar"),
    ("Txorierri Composites S.L.", "Derio"), ("Aiara Paper S.A.", "Laudio"),
    ("Bidasoa Food Lines S.L.", "Irun"), ("Nerbioi Steel Coatings S.A.", "Basauri"),
    ("Oria Cables S.L.", "Andoain"), ("Zadorra Automotive S.L.", "Vitoria-Gasteiz"),
    ("Urdaibai Marine Services S.L.", "Bermeo"), ("Goierri Rail Components S.A.", "Beasain"),
    ("Arratia Wind Parts S.L.", "Igorre"),
]
SPANISH = [
    ("Plásticos del Henares S.L.", "Guadalajara", "ES", "+34 949"),
    ("Conservas Rías Baixas S.A.", "Vigo", "ES", "+34 986"),
    ("Aceros del Ebro S.A.", "Zaragoza", "ES", "+34 976"),
    ("Envases Levante S.L.", "Valencia", "ES", "+34 96"),
    ("Cerámicas Castellón Norte S.A.", "Vila-real", "ES", "+34 964"),
    ("Agroindustrias Guadalquivir S.L.", "Sevilla", "ES", "+34 954"),
    ("Prensas Vallès S.L.", "Terrassa", "ES", "+34 93"),
    ("Maderas Navarra Sur S.L.", "Tudela", "ES", "+34 948"),
    ("Papelera del Cantábrico S.A.", "Torrelavega", "ES", "+34 942"),
    ("Hormigones Meseta S.L.", "Valladolid", "ES", "+34 983"),
    ("Laminados Asturias S.A.", "Avilés", "ES", "+34 985"),
    ("Sonora Ensambles S.A. de C.V.", "Hermosillo", "MX", "+52 662"),
]
INTERNATIONAL = [
    ("Ashby Recycling Ltd", "Derby", "UK", "+44 1332"), ("Clydeside Extrusions Ltd", "Glasgow", "UK", "+44 141"),
    ("Fenmoor Agricultural Ltd", "Norwich", "UK", "+44 1603"), ("Lindqvist Sawmills AB", "Sundsvall", "SE", "+46 60"),
    ("Torvik Aquaculture AS", "Ålesund", "NO", "+47 70"), ("Rautio Mining Oy", "Kemi", "FI", "+358 16"),
    ("Brabant Food Machinery BV", "Eindhoven", "NL", "+31 40"), ("Ardennes Quarries SA", "Namur", "BE", "+32 81"),
    ("Moselle Metal Forming GmbH", "Trier", "DE", "+49 651"), ("Weser Port Cranes GmbH", "Bremen", "DE", "+49 421"),
    ("Lombardia Presse S.r.l.", "Brescia", "IT", "+39 030"), ("Porto Têxteis Lda", "Porto", "PT", "+351 22"),
    ("Vistula Packaging Sp. z o.o.", "Kraków", "PL", "+48 12"), ("Danube Hydro Services Kft.", "Győr", "HU", "+36 96"),
    ("Carpathia Agro SRL", "Cluj-Napoca", "RO", "+40 264"), ("Lakeshore Plastics Inc.", "Toledo", "US", "+1 419"),
    ("Great Plains Grain Co.", "Wichita", "US", "+1 316"), ("Kowhai Dairy Processing Ltd", "Hamilton", "NZ", "+64 7"),
    ("Rhone Valley Bottling SAS", "Lyon", "FR", "+33 4"), ("Baltic Timber Systems UAB", "Klaipėda", "LT", "+370 46"),
    ("Cork Harbour Engineering Ltd", "Cork", "IE", "+353 21"), ("Severn Valley Castings Ltd", "Worcester", "UK", "+44 1905"),
    ("Aalborg Feed Systems ApS", "Aalborg", "DK", "+45 98"), ("Atacama Copper Services SpA", "Calama", "CL", "+56 55"),
]
NAMES = {
    "en": (["Tom", "Sarah", "James", "Emma", "Lars", "Ingrid", "Piotr", "Marta", "Luca", "Sofia", "Erik",
            "Hannah", "Daniel", "Chloe", "Mark", "Anja", "Mikko", "Laura", "Ryan", "Nina"],
           ["Whitaker", "Olsen", "Novak", "Bianchi", "Schmidt", "Kowalski", "Lindgren", "Murphy", "Fischer",
            "Dubois", "Jensen", "Virtanen", "Costa", "Walsh", "Peeters", "Horvath", "Brooks", "Popescu"]),
    "es": (["Carlos", "Lucía", "Javier", "Marta", "Andrés", "Elena", "Pablo", "Raquel", "Sergio", "Isabel",
            "Diego", "Cristina", "Fernando", "Beatriz", "Rubén", "Silvia"],
           ["García", "Martínez", "López", "Sánchez", "Romero", "Navarro", "Torres", "Domínguez", "Vázquez",
            "Moreno", "Gil", "Serrano", "Castro", "Ortega", "Rubio", "Molina"]),
    "eu": (["Iñaki", "Ane", "Mikel", "Garazi", "Unai", "Leire", "Jon", "Maialen", "Aitor", "Nerea", "Asier",
            "Itziar", "Gorka", "Amaia", "Xabier", "Irati"],
           ["Etxeberria", "Agirre", "Uriarte", "Zubizarreta", "Goikoetxea", "Larrañaga", "Ibarra", "Elorza",
            "Azkue", "Mendizabal", "Urrutia", "Olabarria", "Arana", "Iturbe", "Garmendia", "Lasa"]),
}
TODAY = date(2026, 11, 20)      # reference date for warranty in the evaluation


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower().replace("ñ", "n")).strip("-")


def norm(s: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", s.upper())


def phone(prefix: str) -> str:
    return f"{prefix} {rng.randint(200, 899)} {rng.randint(1000, 9999)}"


# ------------------------------------------------------------------ ERP
def build_erp():
    customers = []   # id, company, city, country, phone_prefix, lang
    contracts = {}
    for i, (co, city, cc, pp, lang, contract) in enumerate(ORIGINAL, 1):
        customers.append((f"C{i:03d}", co, city, cc, pp, lang))
        contracts[co] = contract
    pool = [(c, city, "ES", "+34 94", "eu") for c, city in BASQUE] + \
           [(c, city, cc, pp, "es") for c, city, cc, pp in SPANISH] + \
           [(c, city, cc, pp, "en") for c, city, cc, pp in INTERNATIONAL]
    for c, city, cc, pp, lang in pool:
        customers.append((f"C{len(customers) + 1:03d}", c, city, cc, pp, lang))
        contracts[c] = rng.choices(["None", "Standard", "Premium"], [35, 45, 20])[0]

    units = list(ORIGINAL_UNITS)
    used = {u[0] for u in units}
    for _cid, co, city, cc, *_ in customers[len(ORIGINAL):]:
        for _ in range(rng.randint(4, 7)):
            d = date(2021, 1, 1) + timedelta(days=rng.randint(0, (date(2026, 10, 31) - date(2021, 1, 1)).days))
            while True:
                s = f"VH-{d:%y%m}-{rng.randint(100, 2999):05d}"
                if s not in used:
                    break
            used.add(s)
            site = rng.choice([f"{city}, {cc}", f"{city} plant, {cc}", f"Line {rng.randint(1, 6)}, {city}, {cc}"])
            units.append((s, rng.choice(MODELS), co, d.isoformat(), rng.choice([12, 24, 24, 36]), site))
    return customers, contracts, units


def q(v) -> str:
    return "NULL" if v is None else (str(v) if isinstance(v, int) else "'" + str(v).replace("'", "''") + "'")


def write_sql(customers, contracts, units, path: Path):
    ids = {c[1]: c[0] for c in customers}
    out = ["-- Vellmar Hydraulics ERP extract. Fictional data generated by tools/make_data.py.",
           "CREATE TABLE customers (customer_id TEXT PRIMARY KEY, company TEXT NOT NULL, city TEXT, country TEXT);",
           "CREATE TABLE service_contracts (customer_id TEXT PRIMARY KEY REFERENCES customers, level TEXT NOT NULL"
           " CHECK (level IN ('None','Standard','Premium')));",
           "CREATE TABLE products (product_model TEXT PRIMARY KEY, product_name TEXT NOT NULL, family TEXT NOT NULL);",
           "CREATE TABLE units (serial_number TEXT PRIMARY KEY, product_model TEXT NOT NULL REFERENCES products,"
           " customer_id TEXT NOT NULL REFERENCES customers, sale_date DATE NOT NULL,"
           " warranty_months INTEGER NOT NULL, site_location TEXT);", ""]
    out += [f"INSERT INTO customers VALUES ({q(c[0])}, {q(c[1])}, {q(c[2])}, {q(c[3])});" for c in customers]
    out += [f"INSERT INTO service_contracts VALUES ({q(ids[co])}, {q(lv)});" for co, lv in contracts.items()]
    out += [f"INSERT INTO products VALUES ({q(m)}, {q(n)}, {q(f)});" for m, n, f in CATALOG]
    out += [f"INSERT INTO units VALUES ({q(s)}, {q(m)}, {q(ids[co])}, {q(d)}, {w}, {q(site)});"
            for s, m, co, d, w, site in units]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ emails
def model_written(code: str) -> str:
    a, b = code.split("-")
    return rng.choice([code, code, f"{a} {b}", code.lower(), f"{a}{b}"])


def equipment(model: str, lang: str, code: str | None) -> dict:
    n = P.NOUNS[model]
    if lang == "en":
        eq = f"our {code} {n['en']}" if code else rng.choice([f"the {n['en']}", f"our {n['en']}"])
        return {"eq": eq, "Eq": eq[0].upper() + eq[1:], "noun": n["en"]}
    if lang == "es":
        noun, art = n["es"]
        eq = f"{art} {noun} {code}" if code else f"{art} {noun}"
        return {"eq": eq, "Eq": eq[0].upper() + eq[1:], "noun": noun}
    absl, loc = n["eu"]
    eq = f"gure {code} {absl}" if code else f"gure {absl}"
    eql = f"gure {code} {loc}" if code else f"gure {loc}"
    return {"eq": eq, "Eq": eq[0].upper() + eq[1:], "eq_loc": eql, "noun": absl}


def fill(text: str, eqd: dict) -> str:
    out = text.format(**{k: v for k, v in eqd.items()}, **({} if "eq_loc" in eqd else {"eq_loc": eqd["eq"]}))
    for a, b in ((" de el ", " del "), (" a el ", " al "), ("(de el ", "(del ")):
        out = out.replace(a, b)
    return out


def typo(serial: str, existing: set[str]) -> str:
    digits = [i for i, ch in enumerate(serial) if ch.isdigit() and i > 7]
    while True:
        s = list(serial)
        i, j = rng.sample(digits, 2)
        s[i], s[j] = s[j], s[i]
        if "".join(s) == serial:
            s[rng.choice(digits)] = str(rng.randint(0, 9))
        t = "".join(s)
        if t not in existing:
            return t


srng = random.Random(SEED + 1)     # subjects use their own stream, so the bodies do not change


def subject(cat: str, lang: str, split: str, impact: str | None, equipment: str, company: str) -> str:
    """Generic subject half of the time; train emails use variants 0-1 (0-3 generic), test the rest."""
    if srng.random() < 0.5:
        pool = P.SUBJECT_GENERIC[lang]
        pool = pool[4:] if split == "test" else pool[:4]
        return srng.choice(pool).format(company=company)
    key = "stopped" if impact == "stopped" and srng.random() < 0.5 else \
        ("technical" if cat in ("mechanical_failure", "leak", "noise_vibration", "performance") else cat)
    pool = P.SUBJECT_SPECIFIC[key][lang]
    pool = pool[2:] if split == "test" else pool[:2]
    return srng.choice(pool).format(m=equipment)


LANGS = {"en": 110, "es": 90, "eu": 50}


def build_emails(customers, units, n_by_lang=LANGS):
    by_customer: dict[str, list] = {}
    for u in units:
        by_customer.setdefault(u[2], []).append(u)
    serials = {u[0] for u in units}
    langs = [l for l, n in n_by_lang.items() for _ in range(n)]
    rng.shuffle(langs)
    cats = (["mechanical_failure"] * 45 + ["leak"] * 40 + ["noise_vibration"] * 35 + ["performance"] * 35
            + ["spare_parts"] * 30 + ["installation"] * 20 + ["documentation"] * 20 + ["other"] * 25)
    rng.shuffle(cats)
    splits = ["test"] * 100 + ["train"] * 150
    rng.shuffle(splits)
    faults_by_cat: dict[str, list] = {}
    for code, (_model, cat, _) in P.FAULTS.items():
        faults_by_cat.setdefault(cat, []).append(code)

    emails = []
    for i, (lang, cat, split) in enumerate(zip(langs, cats, splits), 1):
        variant = 2 if split == "test" else rng.randint(0, 1)
        pool = [c for c in customers if (c[5] == lang or (lang == "es" and c[5] == "eu")
                                         or (lang == "en" and c[5] == "en"))]
        cust = rng.choice(pool)
        cid, company, city, cc, pp, _ = cust
        technical = cat in ("mechanical_failure", "leak", "noise_vibration", "performance")
        fault = None
        if technical:
            fault = rng.choice(faults_by_cat[cat])
            model = P.FAULTS[fault][0]
            own = [u for u in by_customer.get(company, []) if u[1] == model]
            if not own:      # give the customer a unit of that model? no: pick another fault it can have
                options = [f for f in faults_by_cat[cat]
                           if any(u[1] == P.FAULTS[f][0] for u in by_customer.get(company, []))]
                if options:
                    fault = rng.choice(options)
                    model = P.FAULTS[fault][0]
                    own = [u for u in by_customer[company] if u[1] == model]
            unit = rng.choice(own) if own else None
        else:
            unit = rng.choice(by_customer[company]) if by_customer.get(company) else None
            model = unit[1] if unit else rng.choice(MODELS)

        # what the customer writes, and the truth
        scenario = "ok"
        vague = technical and rng.random() < 0.06
        r = rng.random()
        if cat in ("installation", "other"):
            serial_written, r = None, 1
        if unit is None or vague:
            serial_written, scenario = None, "no_serial"
        elif r < 0.60:
            serial_written = unit[0]
        elif r < 0.78:
            serial_written, scenario = None, "no_serial"
        elif r < 0.87:
            serial_written, scenario = typo(unit[0], serials), "serial_typo"
        elif r < 0.94:
            others = [u for u in units if u[1] == model and u[2] != company]
            serial_written, scenario = (rng.choice(others)[0], "serial_other_customer") if others else (unit[0], "ok")
        else:
            own_other = [u for u in by_customer[company] if u[1] != model]
            serial_written, scenario = (rng.choice(own_other)[0], "serial_model_mismatch") if own_other else (unit[0], "ok")
        if cat in ("installation", "other") or (cat == "spare_parts" and rng.random() < 0.7):
            if serial_written:
                serial_written, scenario = None, "no_serial"
            scenario = "ok" if cat != "spare_parts" else scenario

        code_written = None if vague or cat == "other" or rng.random() < 0.2 else model_written(model)
        if scenario == "serial_model_mismatch" and code_written is None:
            code_written = model
        eqd = equipment(model, lang, code_written)
        first, last = rng.choice(NAMES[lang][0]), rng.choice(NAMES[lang][1])
        if lang == "es" and cust[5] == "eu" and rng.random() < 0.5:
            first, last = rng.choice(NAMES["eu"][0]), rng.choice(NAMES["eu"][1])
        tel = phone(pp) if rng.random() < 0.7 else None
        impact = None
        if technical:
            impact = rng.choices(["stopped", "degraded", "none", None], [33, 32, 22, 13])[0]
        elif cat == "spare_parts":
            impact = "stopped" if rng.random() < 0.2 else "none"
        else:
            impact = "none"
        site = None
        if technical or cat == "installation":
            site = (unit[5] if unit and rng.random() < 0.7 else f"{city}, {cc}") if rng.random() < 0.6 else None
        order = None
        if cat in ("spare_parts", "installation") and rng.random() < 0.85:
            order = rng.choice([f"PO-{rng.randint(10000, 99999)}", f"SO-{rng.randint(40000, 49999)}",
                                f"4500{rng.randint(100000, 999999)}"])

        # ---- body
        lines = []
        if vague:
            lines = [fill(P.FAULTS[fault][2][lang][variant], eqd)]
            if tel:
                lines.append(P.PHONE[lang][variant].format(p=tel))
            lines += ["", first.lower()]
            company_truth, name_truth, impact, site = None, first.lower(), None, None
        else:
            lines.append(rng.choice(P.GREETING[lang]))
            lines.append("")
            if technical:
                lines.append(fill(P.FAULTS[fault][2][lang][variant], eqd))
                if impact and not (impact == "none" and rng.random() < 0.3):
                    lines.append(P.IMPACT[impact][lang][variant])
                elif impact == "none":
                    impact = None
            else:
                lines.append(fill(P.REQUESTS[cat][lang][variant], eqd))
                if cat == "spare_parts" and impact == "stopped":
                    lines.append(P.IMPACT["stopped"][lang][variant])
            lines.append("")
            if serial_written:
                lines.append(P.SERIAL[lang][rng.randint(0, 2)].format(s=serial_written))
            if site:
                lines.append(P.SITE[lang][rng.randint(0, 2)].format(x=site))
            if order:
                lines.append(P.ORDER[lang][rng.randint(0, 2)].format(o=order))
            if technical:
                lines.append(P.ASK_TECH[lang][rng.randint(0, 2)])
            phone_in_sig = tel and rng.random() < 0.6
            if tel and not phone_in_sig:
                lines.append(P.PHONE[lang][rng.randint(0, 2)].format(p=tel))
            lines += ["", rng.choice(P.CLOSING[lang]), f"{first} {last}", rng.choice(P.ROLES[lang]), company]
            if phone_in_sig:
                lines.append(tel)
            company_truth, name_truth = company, f"{first} {last}"
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
        sender = f"{first} {last}" if not vague else first.lower()
        address = f"{slug(first)}.{slug(last)}@{slug(company)[:24]}.example"
        if technical and not vague and rng.random() < 0.08:      # forwarded by a colleague
            f2, l2 = rng.choice(NAMES[lang][0]), rng.choice(NAMES[lang][1])
            body = (f"{P.FORWARD[lang]}\n\n{f2} {l2}\n{company}\n\n---------- Forwarded message ----------\n"
                    f"From: {first} {last} <{address}>\n\n{body}")
            sender, address = f"{f2} {l2}", f"{slug(f2)}.{slug(l2)}@{slug(company)[:24]}.example"
        if technical:
            subj = P.SUBJECT["stopped"][lang] if impact == "stopped" and rng.random() < 0.5 else \
                rng.choice(P.SUBJECT["technical"][lang]).format(m=code_written or eqd["noun"])
        else:
            subj = P.SUBJECT[cat][lang]
        subj = subject(cat, lang, split, impact, code_written or eqd["noun"], company if not vague else first)
        received = datetime(2026, 11, 2, 7, 0) + timedelta(days=rng.randint(0, 17), minutes=rng.randint(0, 600))

        emails.append({
            "id": f"E{i:03d}", "split": split, "wording": variant, "lang": lang,
            "scenario": "vague" if vague else scenario,
            "fault_code": fault, "from": f"{sender} <{address}>", "subject": subj,
            "received": received.isoformat() + "+01:00", "body": body,
            "truth": {
                "customer_company": company_truth, "contact_name": name_truth, "contact_phone": tel,
                "product_model": model if code_written and norm(code_written) in norm(body) else None, "serial_number": serial_written,
                "issue_category": cat, "production_impact": impact, "site_location": site,
                "order_reference": order, "language": lang,
            },
        })
    return emails


def main():
    customers, contracts, units = build_erp()
    write_sql(customers, contracts, units, ROOT / "data" / "erp.sql")
    emails = build_emails(customers, units)
    out = ROOT / "data" / "eval" / "emails.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in emails) + "\n", encoding="utf-8")
    print(f"{len(customers)} customers, {len(units)} units, {len(emails)} emails")


if __name__ == "__main__":
    main()
