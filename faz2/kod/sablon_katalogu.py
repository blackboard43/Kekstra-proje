"""Resmi Turk trafik tabelasi sablon katalogu (Wikimedia Commons SVG -> seffaf PNG).

Cikti: OUT/<kod>/0.png, OUT/catalog.csv (kod, ad, lisans, yazar, kaynak), OUT/mirror_pairs.txt
Kullanim: python sablon_katalogu.py OUT_DIR [--width 512]
Ayna ciftleri ayri siniftir; sablonlarda yatay cevirme YAPILMAZ.
"""
import csv, json, os, re, sys, time, urllib.error, urllib.parse, urllib.request

UA = {'User-Agent': 'edu-research-script/1.0 (TUBITAK 2209 student project)'}
API = 'https://commons.wikimedia.org/w/api.php?'

# kod -> (Turkce ad, Commons dosya adi). Kodlar Commons dosya adlarindan; adlar gorsel kontrolle dogrulandi.
CLASSES = {
    'TT-1': ('Yol ver', 'Turkey road sign TT-1.svg'),
    'TT-2': ('Dur', 'Turkey road sign TT-2.svg'),
    'TT-4': ('Girisi olmayan yol', 'Turkey road sign TT-4.svg'),
    'TT-5': ('Tasit trafigine kapali yol', 'Turkey road sign TT-5.svg'),
    'TT-12': ('Yayalar giremez', 'Turkey road sign TT-12.svg'),
    'TT-26a': ('Saga donulmez', 'Turkey road sign TT-26a.svg'),
    'TT-26b': ('Sola donulmez', 'Turkey road sign TT-26b.svg'),
    'TT-26c': ('U donusu yapilmaz', 'Turkey road sign TT-26c.svg'),
    'TT-29-30': ('Azami hiz 30', 'Turkey road sign TT-29-30.svg'),
    'TT-29-50': ('Azami hiz 50', 'Turkey road sign TT-29-50.svg'),
    'TT-35a': ('Saga mecburi yon', 'TR road sign TT-35a.svg'),
    'TT-35b': ('Sola mecburi yon', 'TR road sign TT-35b.svg'),
    'TT-35c': ('Ileri mecburi yon', 'TR road sign TT-35c.svg'),
    'TT-35d': ('Ileri ve saga mecburi yon', 'Turkey road sign TT-35d.svg'),
    'TT-35e': ('Ileri ve sola mecburi yon', 'Turkey road sign TT-35e.svg'),
    'TT-35g': ('Ileriden saga mecburi yon', 'Turkey road sign TT-35g.svg'),
    'TT-35h': ('Ileriden sola mecburi yon', 'Turkey road sign TT-35h.svg'),
    'TT-36a': ('Sagdan gidiniz', 'Turkey road sign TT-36a.svg'),
    'TT-36b': ('Soldan gidiniz', 'Turkey road sign TT-36b.svg'),
    'TT-37': ('Ada etrafinda donunuz', 'Turkey road sign TT-37.svg'),
    'P-1': ('Park etmek yasaktir', 'Turkey road sign P-1.svg'),
    'P-2': ('Duraklamak ve park etmek yasaktir', 'Turkey road sign P-2.svg'),
    'P-3a': ('Park yeri', 'Turkey road sign P-3a.svg'),
}
MIRROR_PAIRS = [('TT-26a', 'TT-26b'), ('TT-35a', 'TT-35b'), ('TT-35d', 'TT-35e'),
                ('TT-35g', 'TT-35h'), ('TT-36a', 'TT-36b')]


def fetch(url, binary=False):
    for k in range(6):
        try:
            time.sleep(1.0)
            r = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
            return r if binary else json.loads(r)
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(15 * (k + 1))
    raise SystemExit('Commons hiz siniri (429): biraz sonra tekrar deneyin')


def main():
    out = sys.argv[1]
    width = int(sys.argv[sys.argv.index('--width') + 1]) if '--width' in sys.argv else 512
    titles = ['File:' + f for _, f in CLASSES.values()]
    q = fetch(API + urllib.parse.urlencode({'action': 'query', 'titles': '|'.join(titles), 'prop': 'imageinfo',
                                             'iiprop': 'url|extmetadata', 'iiurlwidth': width, 'format': 'json'}))
    info = {}
    for p in q['query']['pages'].values():
        if 'imageinfo' not in p:
            raise SystemExit('Commons dosyasi bulunamadi: ' + p['title'])
        ii, em = p['imageinfo'][0], p['imageinfo'][0]['extmetadata']
        info[p['title']] = dict(thumb=ii['thumburl'], page=ii['descriptionurl'],
                                license=em.get('LicenseShortName', {}).get('value', ''),
                                artist=re.sub('<[^>]+>', '', em.get('Artist', {}).get('value', '')).strip())
    os.makedirs(out, exist_ok=True)
    rows = []
    for code, (name, f) in CLASSES.items():
        m = info['File:' + f]
        d = os.path.join(out, code)
        os.makedirs(d, exist_ok=True)
        png = os.path.join(d, '0.png')
        if not os.path.exists(png):
            open(png, 'wb').write(fetch(m['thumb'], binary=True))
        rows.append(dict(kod=code, ad=name, dosya=f, lisans=m['license'], yazar=m['artist'], kaynak=m['page']))
        print(f'{code:9s} {name:36s} {m["license"]}')
    with open(os.path.join(out, 'catalog.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader(); w.writerows(rows)
    open(os.path.join(out, 'mirror_pairs.txt'), 'w').write(','.join(f'{a}:{b}' for a, b in MIRROR_PAIRS) + '\n')
    print(f'{len(rows)} sinif, {len(MIRROR_PAIRS)} ayna cifti ->', out)


if __name__ == '__main__':
    main()
