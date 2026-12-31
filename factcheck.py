"""factcheck.py - fetch Wikipedia articles and report which of our numbers do not appear in them. MISS lines are reviewed by hand."""
import re
import time

import httpx

C = """Europa (moon)|3121,3122
Io (moon)|3643
Ganymede (moon)|5268
Titan (moon)|5149,5150
Ceres (dwarf planet)|939
Eris (dwarf planet)|2326
Makemake|1430
Pluto|2377,2376
55 Cancri e|1.8,1.9,1.95
Kepler-22b|2.1,2.4
WASP-17b|1.9,1.8
Small Magellanic Cloud|18,900
Triangulum Galaxy|61,100,60,000
Andromeda Galaxy|152,000
EBLM J0555-57|0.84,59,000
TRAPPIST-1|0.119,12%,0.1192,1.51,18.77
Proxima Centauri|0.154,4.24
Sun|256,1.39
Halley's Comet|2061,15
Comet Hale–Bopp|18 months,60
C/2014 UN271 (Bernardinelli–Bernstein)|119,120,137
Olympus Mons|21.9,22
Argentinosaurus|35,30
Spinosaurus|14
Diplodocus|26
Megalodon|24.3,16,3.6
Titan beetle|167,16.7
Ornithoptera alexandrae|25,28
Statue of Liberty|93
Great Pyramid of Giza|146.6,138.5,3,800
Empire State Building|443
Shanghai Tower|632
Burj Khalifa|828
General Sherman (tree)|83.8,84
Hyperion (tree)|115,116
Rocket Lab Electron|18
Saturn V|110.6,111,363
SpaceX Starship|123,124
Titanic|269
Icon of the Seas|364,365
Seawise Giant|458
Wright Flyer|12.3,12
Airbus A380|79.7,79.8
Scaled Composites Stratolaunch|117
Elephant bird|150,30
1958 Lituya Bay earthquake and megatsunami|524
2011 Tōhoku earthquake and tsunami|40.5
Louvre Pyramid|21.6
El Castillo, Chichen Itza|30,24
Red Pyramid|105
Emperor penguin|564,565
Leatherback sea turtle|1,280,1,344
Sperm whale|2,250,2,000
Southern elephant seal|2,388,2,133
Cuvier's beaked whale|2,992
Bar-headed goose|7,290
Rüppell's vulture|11,300
Lake Baikal|1,642
Lake Tanganyika|1,470
Crater Lake|594,592
Lake Superior|406
Soviet submarine K-278 Komsomolets|1,020
DSV Alvin|6,500
Trieste (bathyscaphe)|10,916
RMS Lusitania|93,91
HMHS Britannic|120,122
Endurance (1912 ship)|3,008
German battleship Bismarck|4,791,4,790
USS Samuel B. Roberts (DE-413)|6,895,6,865
Halicephalobus mephisto|3.6
Lockheed SR-71 Blackbird|25,929,85,069
Mikoyan-Gurevich MiG-25|37,650
North American X-15|107.8,107.96,354,200
Aérospatiale SA 315B Lama|12,442
Hot air balloon|21,027,21,290
La Rinconada, Peru|5,100
La Paz|3,640,3,650
Everest base camps|5,364
Marathon world record progression|2:00:35,1:59
Greenland shark|392
Jonathan (tortoise)|1832
Mount Kilimanjaro|5,895
Aconcagua|6,961
Mont Blanc|4,805,4,806,4,807,4,808
Gallium|29.76
Tungsten|3422
Quetzalcoatlus|10,11
Brachiosaurus|12,13
List of animals by number of neurons|257,86,33
Moons of Saturn|274,285
Moons of Jupiter|97,101,115
Moons of Uranus|28,29
Powerball|292,201,338
1883 eruption of Krakatoa|172,4,800
Pepper X|2,693,000
Carolina Reaper|1,641,183
Fujita scale|484,517,486
1999 Bridge Creek–Moore tornado|484,517,321,301
Neptune|2,100,2,000
John Stapp|46.2
1960 Valdivia earthquake|9.5
1906 San Francisco earthquake|7.9
Boomerang Nebula|1 K,-272
SS United States|10 hours
Concorde|2 hours 52
Mayflower|66
Voyager 1|16.9,17
Lightning|44
Chocolate|7
Badminton|565
Tennis serve|263
Speeds in golf|349
Long drive|241,349,226
Blue whale|8,30,150
Hummingbird|1,200,1,260
Venus|243
Jupiter|9.9,9 h 55,24.79,1,321
Saturn|764,10
Red blood cell|2.4""".splitlines()


def main():
    want = [l.split("|") for l in C]
    text, T = {}, [w[0] for w in want]
    for i in range(0, len(T), 45):                    # few bulk requests, one at a time, waiting as long as the site asks
        ask, cont = "|".join(T[i:i + 45]), {}
        alias = {}
        while True:
            r = httpx.get("https://en.wikipedia.org/w/api.php", params=dict(action="query", prop="revisions", rvprop="content", rvslots="main", titles=ask, redirects=1, format="json", formatversion=2, maxlag=5) | cont, headers={"User-Agent": "fact-check-script/1.0"}, timeout=60)
            if r.status_code == 429 or "retry-after" in r.headers:
                w = int(r.headers.get("retry-after", 30))
                print("asked to wait", w, "s", flush=True)
                if w > 120:
                    return
                time.sleep(w + 1)
                continue
            j = r.json()
            for k in ("normalized", "redirects"):
                alias |= {x["from"]: x["to"] for x in j["query"].get(k, [])}
            for p in j["query"]["pages"]:
                if p.get("revisions"):
                    text[p["title"]] = p["revisions"][0]["slots"]["main"]["content"]
            if "continue" not in j:
                break
            cont = j["continue"]
            time.sleep(1)
        for t in T[i:i + 45]:
            u = t
            for _ in range(3):
                u = alias.get(u, u)
            if u in text:
                text[t] = text[u]
        time.sleep(2)
    R = []
    for t, nums in want:
        parts = re.findall(r"\d{1,3}(?:,\d{3})+|[^,]+", nums)
        if t not in text:
            R.append(f"NOPAGE {t}")
            continue
        x = text[t].replace("&nbsp;", " ").replace("\u2212", "-")
        y = x.replace(",", "")
        hit = [p for p in parts if p in x or re.search(r"(?<![\d.])" + re.escape(p.replace(",", "")) + r"(?!\d)", y)]
        R.append(f"{'ok  ' if hit else 'MISS'} {t}: {hit} of {parts}")
    print("\n".join(r for r in R if not r.startswith("ok")))
    print(sum(r.startswith("ok") for r in R), "ok of", len(R))
    print("\n".join(r[5:] for r in R if r.startswith("ok") and any(k in r for k in ("Moons", "Bridge", "Fujita", "Leather", "Megal", "seal", "SR-71", "balloon", "Icon", "Trieste", "Kepler", "WASP"))))


main()
